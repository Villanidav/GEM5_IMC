/*
 * qkv_rope.c: one SmolVLA-expert self-attention layer up to QKV + RoPE, on the DIMC.
 *
 * Datapath (virtual macro 720 x 64 = 5 x 4 Mori macros in SUM-5 mode):
 *   X (50 x 720 int8, already normalized) --ACT_LOAD--> activation buffer
 *   for each projection (Q: 15 heads, K: 5 heads, V: 5 heads), for each head h:
 *       load the head's 720 x 64 int4 weight tile
 *       CMD 3: 50 tokens from the activation buffer -> 64 int32 each -> PPU directly
 *       PPU: requant (+ RoPE for Q and K) -> Q/K/V[t][h*64 ...] in the activation buffer
 *
 * Data and golden: gen_qkv_rope.py (qkv_rope_data/).
 * Config: configs/imc_acc_model/system_validation_mori.py --ppu --inputs=720 --outputs=64
 *         --act-buf-size=128KiB --ppu-rope-half=32 --ppu-tables=<qkv_rope_data>
 * Build (from this folder):
 *   riscv64-linux-gnu-gcc -static -O2 -o qkv_rope qkv_rope.c
 */
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

#include "dimc_hw.h"
#include "qkv_rope_data/qkv_rope_data.h"

/* --- memory (DMA-visible region, filled before the measured region) ------------------------- */
#define WQ_ADDR  (DMA_BASE + 0x020000)  /* 345,600 B: Wq, head h at + h * TILE_BYTES */
#define WK_ADDR  (DMA_BASE + 0x080000)  /* 115,200 B */
#define WV_ADDR  (DMA_BASE + 0x0A0000)  /* 115,200 B */
#define X_ADDR   (DMA_BASE + 0x0C0000)  /*  36,000 B */
#define OUT_ADDR (DMA_BASE + 0x0D0000)  /*  80,000 B: Q, K, V copied out for the check */

/* --- activation buffer layout (offsets, 128 KiB) ---------------------------------------------- */
#define X_OFF 0x00000                    /* 50 x 720 */
#define Q_OFF 0x09000                    /* 50 x 960 */
#define K_OFF 0x15000                    /* 50 x 320 */
#define V_OFF 0x19000                    /* 50 x 320 */

_Static_assert(WQ_ADDR + N_Q_HEADS * TILE_BYTES <= WK_ADDR, "Wq overlaps Wk");
_Static_assert(X_OFF + TOKENS * D_MODEL <= Q_OFF, "X overlaps Q");
_Static_assert(Q_OFF + TOKENS * Q_DIM <= K_OFF, "Q overlaps K");
_Static_assert(K_OFF + TOKENS * KV_DIM <= V_OFF, "K overlaps V");
_Static_assert(V_OFF + TOKENS * KV_DIM <= 0x20000, "V exceeds the 128 KiB activation buffer");

/* One projection: n_heads tiles of 720 x 64. Tile h -> output columns h*64 .. h*64+63. */
static void projection(uint64_t w_addr, int n_heads, int ppu_mode, int64_t mult,
                       uint64_t out_off, int out_stride)
{
    for (int h = 0; h < n_heads; h++) {
        imc_load_weights(w_addr + (uint64_t)h * TILE_BYTES, TILE_BYTES, HEAD_DIM);
        ppu_wait();
        ppu_chain(out_off + h * HEAD_DIM, out_stride, HEAD_DIM, ppu_mode, mult, REQ_SHIFT, POS_BASE);
        imc_run_tokens(X_OFF, D_MODEL, TOKENS, D_MODEL, HEAD_DIM);
        imc_wait();
    }
}

static void load_inputs(void);
static int check_outputs(void);

int main(void)
{
    load_inputs();                                   /* weights and X into memory (not measured) */

    m5_reset_stats();
    imc_act_load(X_ADDR, X_OFF, TOKENS * D_MODEL);   /* X into the activation buffer, once */

    projection(WQ_ADDR, N_Q_HEADS,  PPU_MODE_ROPE,    REQ_Q_MULT, Q_OFF, Q_DIM);
    m5_dump_reset_stats();                           /* stats block 1: X load + Q */
    projection(WK_ADDR, N_KV_HEADS, PPU_MODE_ROPE,    REQ_K_MULT, K_OFF, KV_DIM);
    m5_dump_reset_stats();                           /* stats block 2: K */
    projection(WV_ADDR, N_KV_HEADS, PPU_MODE_REQUANT, REQ_V_MULT, V_OFF, KV_DIM);
    ppu_wait();
    m5_dump_stats();                                 /* stats block 3: V */

    return check_outputs();
}

/* ---------------------------------------------------------------------------------------------
 * Not part of the datapath: loading the inputs and checking the outputs.
 * read() is emulated by gem5 (SE mode) and fills memory directly, outside the measured region.
 * --------------------------------------------------------------------------------------------- */
static void read_file(const char *name, uint64_t addr, long bytes)
{
    char path[512];
    snprintf(path, sizeof path, "%s/%s", QKV_DATA_DIR, name);
    int fd = open(path, O_RDONLY);
    if (fd < 0 || read(fd, (void *)(uintptr_t)addr, bytes) != bytes) {
        printf("cannot read %s\n", path);
        _exit(2);
    }
    close(fd);
}

static void load_inputs(void)
{
    read_file("Wq_packed.bin", WQ_ADDR, (long)N_Q_HEADS * TILE_BYTES);
    read_file("Wk_packed.bin", WK_ADDR, (long)N_KV_HEADS * TILE_BYTES);
    read_file("Wv_packed.bin", WV_ADDR, (long)N_KV_HEADS * TILE_BYTES);
    read_file("X.bin", X_ADDR, (long)TOKENS * D_MODEL);
}

static int compare(const char *name, uint64_t got_addr, const char *golden_file, int n)
{
    static int8_t golden[TOKENS * Q_DIM];
    read_file(golden_file, (uint64_t)(uintptr_t)golden, n);
    const volatile int8_t *got = (const volatile int8_t *)(uintptr_t)got_addr;
    int err = 0;
    for (int i = 0; i < n; i++)
        err += (got[i] != golden[i]);
    printf("%s: %d / %d mismatches\n", name, err, n);
    return err;
}

static int check_outputs(void)
{
    const uint64_t q = OUT_ADDR, k = q + TOKENS * Q_DIM, v = k + TOKENS * KV_DIM;
    imc_act_store(Q_OFF, q, TOKENS * Q_DIM);
    imc_act_store(K_OFF, k, TOKENS * KV_DIM);
    imc_act_store(V_OFF, v, TOKENS * KV_DIM);

    int err = compare("Q", q, "Q_golden.bin", TOKENS * Q_DIM)
            + compare("K", k, "K_golden.bin", TOKENS * KV_DIM)
            + compare("V", v, "V_golden.bin", TOKENS * KV_DIM);
    printf("%s\n", err ? "FAIL" : "PASS");
    return err != 0;
}
