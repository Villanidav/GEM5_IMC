// Cross-attention layer of the SmolVLA action expert (layer 1), on real data.
//
// Here the 50 action tokens look only at the prefix (the VLM tokens), never at each other.
// K and V of the prefix never change, so they are already in memory and only Q is computed.
//
// The layer has 15 query heads and 5 key/value heads, so 3 queries share the same K and V.
// For each K/V head we do five steps:
//
//   1. project the 50 action tokens into three Q
//   2. load K^T into the IMC
//   3. compute Q x K^T, and the softmax in the PPU
//   4. load V into the IMC
//   5. compute P x V, and divide it by the softmax sum in the PPU
//
// The data in attn_ca_data/ is made by gen_attn.py --cross, which is not in the repo.
//
// Build: riscv64-linux-gnu-gcc -static -O2 -o attn_ca attn_ca.c
// Run with configs/imc_acc_model/system_validation_mori.py

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "attn_ca_data/attn_ca_data.h"
#include "dimc_hw.h"

// ---------------------------------------------------------
// 1. WHERE THE DATA IS
// ---------------------------------------------------------

// Main memory
#define MEM_WQ     (DMA_BASE + 0x20000)
#define MEM_X      (DMA_BASE + 0x76000)
#define MEM_SCALES (DMA_BASE + 0x7F000)
#define MEM_KT     (DMA_BASE + 0x80000)
#define MEM_V      (DMA_BASE + 0x8F000)
#define MEM_OUTPUT (DMA_BASE + 0x9E000)

// Activation buffer (144 KiB), same layout as attn_sa.c
#define BUF_X      0x00000
#define BUF_Q      0x0A5A0
#define BUF_P      0x0E000
#define BUF_SUMS   0x17600
#define BUF_OUTPUT 0x17860
#define BUF_SCALES 0x233E0

// One head of Q: 50 tokens x 64 values
#define HEAD_BYTES (TOKENS * HEAD_DIM)

// The 3 queries of a K/V head run together: 150 rows
#define Q_ROWS (Q_PER_KV * TOKENS)

#define OUTPUT_BYTES (TOKENS * OUTPUT_ROW_BYTES)

// ---------------------------------------------------------
// 2. THE FIVE STEPS
// ---------------------------------------------------------

// Multiply the 50 tokens by the weights of query head q
static void project_query(int q, uint64_t dst) {
    imc_tile_t tile = {
        .src = MEM_WQ + q * TILE_STRIDE,
        .bytes = TILE_BYTES,
        .cols = HEAD_DIM,
        .bits = 4,
        .layout = LAYOUT_COLUMNS,
        .scale_bytes = SCALE_BYTES,
    };
    ppu_project_t ppu = {
        .mode = MODE_ROPE,
        .dst = dst,
        .values = HEAD_DIM,
        .token_scales = BUF_SCALES,
        .inv_out_scale = INV_Q[q],
        .first_position = FIRST_POSITION,
    };
    imc_run_t run = {
        .src = BUF_X,
        .stride = D_MODEL,
        .tokens = TOKENS,
        .bytes = D_MODEL,
        .rows = D_MODEL,
        .cols = HEAD_DIM,
        .passes = 1,
    };

    imc_load(tile);
    ppu_project(ppu);
    imc_run(run);
    ppu_wait(TOKENS);
}

// Step 1: the 3 queries of this K/V head
static void compute_queries(int h) {
    for (int i = 0; i < Q_PER_KV; i++)
        project_query(h * Q_PER_KV + i, BUF_Q + i * HEAD_BYTES);
}

// Step 2: K^T is split in 3 tiles of 64 keys, each one on a different row of macros
static void load_keys(int h) {
    imc_tile_t keys = {
        .src = MEM_KT + h * PREFIX_BYTES,
        .bytes = PREFIX_BYTES,
        .cols = IMC_COLS,
        .bits = 8,
        .layout = LAYOUT_ROWS,
        .rows_per_macro = HEAD_DIM,
    };

    imc_load(keys);
}

// Step 3: each Q row runs once per K^T tile and gets 64 scores every time.
// The PPU joins the 3 groups in one row and computes the softmax.
static void compute_softmax(int h) {
    ppu_softmax_t ppu = {
        .dst = BUF_P,
        .stride = P_STRIDE,
        .sums = BUF_SUMS,
        .values = IMC_COLS,
        .passes = KEY_TILES,
        .heads = Q_PER_KV,
        .tokens = TOKENS,
        .head_scales = &SOFTMAX_SCALE[h * Q_PER_KV],
        .prefix_keys = PREFIX_KEYS,
        .causal = 0,
    };
    imc_run_t run = {
        .src = BUF_Q,
        .stride = HEAD_DIM,
        .tokens = Q_ROWS,
        .bytes = HEAD_DIM,
        .rows = D_MODEL,
        .cols = IMC_COLS,
        .passes = KEY_TILES,
        .pass_stride = MACRO_ROWS,
    };

    ppu_softmax(ppu);
    imc_run(run);
    ppu_wait(Q_ROWS);
}

// Step 4: V has one row per key
static void load_values(int h) {
    imc_tile_t values = {
        .src = MEM_V + h * PREFIX_BYTES,
        .bytes = PREFIX_BYTES,
        .cols = HEAD_DIM,
        .bits = 8,
        .layout = LAYOUT_ROWS,
    };

    imc_load(values);
}

// Step 5: the 3 heads are written side by side, so the output has one row per token
static void compute_output(int h) {
    ppu_finish_t ppu = {
        .dst = BUF_OUTPUT + h * Q_PER_KV * HEAD_DIM,
        .token_stride = OUTPUT_ROW_BYTES,
        .head_stride = HEAD_DIM,
        .tokens = TOKENS,
        .values = HEAD_DIM,
        .sums = BUF_SUMS,
        .scale = OUTPUT_SCALE[h],
    };
    imc_run_t run = {
        .src = BUF_P,
        .stride = P_STRIDE,
        .tokens = Q_ROWS,
        .bytes = N_KEYS,
        .rows = N_KEYS,
        .cols = HEAD_DIM,
        .passes = 1,
    };

    ppu_finish(ppu);
    imc_run(run);
    ppu_wait(Q_ROWS);
}

// ---------------------------------------------------------
// 3. INPUTS AND FINAL CHECK
// ---------------------------------------------------------
static void read_file(const char *name, uint64_t address, int bytes) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", DATA_DIR, name);

    int file = open(path, O_RDONLY);
    if (file < 0 || read(file, (void *)(uintptr_t)address, bytes) != bytes) {
        printf("Cannot read %s\n", path);
        exit(1);
    }
    close(file);
}

static void read_inputs(void) {
    read_file("Wq.bin", MEM_WQ, N_Q_HEADS * TILE_STRIDE);
    read_file("X.bin", MEM_X, TOKENS * D_MODEL);
    read_file("SX.bin", MEM_SCALES, TOKENS * sizeof(int32_t));
    read_file("KT.bin", MEM_KT, N_KV_HEADS * PREFIX_BYTES);
    read_file("V.bin", MEM_V, N_KV_HEADS * PREFIX_BYTES);
}

// Compare the output with the one computed in Python, byte by byte
static int check_output(void) {
    static int8_t expected[OUTPUT_BYTES];
    volatile int8_t *output = (volatile int8_t *)(uintptr_t)MEM_OUTPUT;
    int errors[N_Q_HEADS] = {0};
    int total = 0;

    copy_to_memory(BUF_OUTPUT, MEM_OUTPUT, OUTPUT_BYTES);
    read_file("ATT_golden.bin", (uintptr_t)expected, OUTPUT_BYTES);

    for (int i = 0; i < OUTPUT_BYTES; i++) {
        if (output[i] != expected[i]) {
            int head = (i % OUTPUT_ROW_BYTES) / HEAD_DIM;
            errors[head]++;
            total++;
        }
    }

    for (int q = 0; q < N_Q_HEADS; q++)
        if (errors[q] > 0)
            printf("Head %d: %d wrong values\n", q, errors[q]);

    printf("Cross-attention: %d wrong values out of %d\n", total, OUTPUT_BYTES);
    printf("%s\n", total == 0 ? "PASS" : "FAIL");
    return total != 0;
}

// ---------------------------------------------------------
// 4. MAIN
// ---------------------------------------------------------
int main(void) {
    read_inputs();
    m5_reset_stats();

    // Every projection uses the same tokens, so we copy them only once
    copy_to_buffer(MEM_X, BUF_X, TOKENS * D_MODEL);
    copy_to_buffer(MEM_SCALES, BUF_SCALES, TOKENS * sizeof(int32_t));

    for (int h = 0; h < N_KV_HEADS; h++) {
        compute_queries(h);
        load_keys(h);
        compute_softmax(h);
        load_values(h);
        compute_output(h);

        // One block of statistics per K/V head
        m5_dump_reset_stats();
    }

    return check_output();
}
