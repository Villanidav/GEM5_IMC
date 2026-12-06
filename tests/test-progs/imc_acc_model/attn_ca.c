/*
 * attn_ca.c: one SmolVLA-expert cross-attention layer (expert layer 1, REAL data, real scales) up
 * to ATT (before o_proj), one KV group at a time; same system as attn_layer_v2.c.
 *
 * Differences from self-attention:
 *   - no K/V projections: K_ca / V_ca (the expert's k/v_proj of the cached VLM keys / values,
 *     computed once per chunk) are ready in memory (KT = K_ca^T pre-transposed, V token-major)
 *     and go memory -> CIM directly (no buffer, no transposer)
 *   - Q: q_proj + RoPE at positions 0..49 (POS_Q0 = 0)
 *   - cross mask: prefix keys 0..P_VALID-1 only (3 K^T tiles, slots P_VALID..191 = 0)
 * Scales: as attn_layer_v2.c (SX x SW / s_q for Q; C_ROW; MULT_ATT = s_v / s_att).
 *
 * Per KV group h:
 *   a. projections: Q_j, j = 3h..3h+2 (RoPE positions 0..49) -> Q region
 *   b. K^T: KT[h] from memory, ROW, stacked (64 rows per macro row), 3 tiles, clears the tile
 *   c. q @ K^T + softmax: ONE chain, 150 rows x 3 passes -> P rows (slots 0..191) + sums
 *   d. V: V[h] from memory, ROW, rows 0..191, clears
 *   e. P @ V + finish: ONE chain, 150 rows of 192 P inputs -> ATT[t][64 j .. 64 j + 63]
 * Buffer: attn_layer_v2.c's 144 KiB layout; the K_act / V_act regions are unused.
 *
 * Data and golden: gen_attn_layer.py --cross (attn_ca_data/).
 * Config: configs/imc_acc_model/system_validation_mori.py --ppu --inputs=720 --outputs=64
 *         --act-buf-size=144KiB --ppu-rope-half=32 --ppu-tables=<attn_ca_data>
 * Build (from this folder):
 *   riscv64-linux-gnu-gcc -static -O2 -o attn_ca attn_ca.c
 */
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

#include "dimc_hw.h"
#include "attn_ca_data/attn_ca_data.h"

/* --- memory (DMA-visible region, filled before the measured region) ------------------------- */
#define WQ_ADDR      (DMA_BASE + 0x020000)  /* 349,440 B: head j's tile + scales at + j * TILE_STRIDE */
#define X_ADDR       (DMA_BASE + 0x076000)  /*  36,000 B */
#define SX_ADDR      (DMA_BASE + 0x07F000)  /*     200 B: s_x[t], int32 Q24 */
#define KT_ADDR      (DMA_BASE + 0x080000)  /*  61,440 B: KV head h at + h * KV_IMG_BYTES */
#define V_ADDR       (DMA_BASE + 0x08F000)  /*  61,440 B */
#define ATT_CHK_ADDR (DMA_BASE + 0x09E000)  /*  48,000 B: the ATT region copied out for the check */

/* --- activation buffer layout (offsets, 144 KiB; = attn_layer_v2.c, K_act / V_act unused) ---- */
#define X_OFF      0x00000                      /* 50 x 720, loaded once */
#define Q_OFF      0x0A5A0                      /* 3 x 50 x 64: row r = head r / 50, token r % 50 */
#define PROW_OFF   0x0E000                      /* 150 x 256 (uint8 P rows, slots 0..191 used) */
#define SUM_OFF    0x17600                      /* 150 x int32 */
#define ATT_OFF    0x17860                      /* 50 x 960: token-major, head j at + j * 64 */
#define SX_OFF     0x233E0                      /* 50 x int32: s_x[t] (Q24) */
#define LAYOUT_END (SX_OFF + TOKENS * 4)        /* 0x234A8 */
#define ACT_BUF_BYTES 0x24000                   /* --act-buf-size=144KiB */

#define Q_BYTES    (TOKENS * HEAD_DIM)          /* 3,200 B per head */
#define GROUP_ROWS (GQA * TOKENS)               /* 150 rows per KV group */

_Static_assert(X_OFF + TOKENS * D_MODEL <= Q_OFF, "X overlaps Q");
_Static_assert(Q_OFF + GQA * Q_BYTES <= PROW_OFF, "Q overlaps the P rows");
_Static_assert(PROW_OFF + GROUP_ROWS * ROW_SLOTS <= SUM_OFF, "P rows overlap the sums");
_Static_assert(SUM_OFF + GROUP_ROWS * 4 <= ATT_OFF, "the sums overlap ATT");
_Static_assert(ATT_OFF + TOKENS * ATT_ROW_BYTES <= SX_OFF, "ATT overlaps SX");
_Static_assert(LAYOUT_END <= ACT_BUF_BYTES, "the layout exceeds the 144 KiB buffer");
_Static_assert(CA_SLOTS == CA_CHUNKS * HEAD_DIM && CA_SLOTS <= ROW_SLOTS, "score row");
_Static_assert(P_VALID <= CA_SLOTS, "keys exceed the K^T tiles");
_Static_assert(CA_CHUNKS * MACRO_ROWS <= D_MODEL, "stacked K^T tiles exceed the 720 rows");
_Static_assert(WQ_ADDR + N_Q_HEADS * TILE_STRIDE <= X_ADDR, "Wq overlaps X");
_Static_assert(X_ADDR + TOKENS * D_MODEL <= SX_ADDR, "X overlaps SX");
_Static_assert(SX_ADDR + TOKENS * 4 <= KT_ADDR, "SX overlaps KT");
_Static_assert(KT_ADDR + N_KV_HEADS * KV_IMG_BYTES <= V_ADDR, "KT overlaps V");
_Static_assert(V_ADDR + N_KV_HEADS * KV_IMG_BYTES <= ATT_CHK_ADDR, "V overlaps ATT");
_Static_assert(ATT_CHK_ADDR + TOKENS * ATT_ROW_BYTES <= DMA_BASE + 0x100000, "out of the region");

/* One query head's projection: W4 tile + 64 channel scales, 50 tokens of X -> PPU (real scales,
 * RoPE at positions POS_Q0 + t) -> 50 rows of 64 at out_off. One wait at the end. */
static void project_q_head(int j, uint64_t out_off)
{
    imc_load_weights_scaled(WQ_ADDR + (uint64_t)j * TILE_STRIDE, TILE_BYTES, HEAD_DIM);
    ppu_chain_scaled(out_off, HEAD_DIM, HEAD_DIM, PPU_MODE_ROPE, INV_Q[j], SX_OFF, POS_Q0);
    imc_run_tokens(X_OFF, D_MODEL, TOKENS, D_MODEL, HEAD_DIM);
    ppu_wait_jobs(TOKENS);
}

static void load_inputs(void);
static int check_outputs(void);

/* 1 weight bank: the serial flow (each load, wait, compute, wait), as before */
static void run_serial(void)
{
    for (int h = 0; h < N_KV_HEADS; h++) {
        /* a. Q_3h..Q_3h+2 -> Q region (no K/V projections in cross-attention) */
        for (int jj = 0; jj < GQA; jj++)
            project_q_head(GQA * h + jj, Q_OFF + (uint64_t)jj * Q_BYTES);

        /* b. K^T: KT[h] from memory, stacked ROW (64 rows per macro row, 3 tiles), clears */
        imc_load_ex(KT_ADDR + (uint64_t)h * KV_IMG_BYTES, 0, KV_IMG_BYTES, HEAD_DIM, 8,
                    IMC_WLAYOUT_ROW, HEAD_DIM, 0, 0, 0);

        /* c. 150 Q rows x 3 passes (Q at input offset 144k) -> softmax rows (cross mask) */
        ppu_softmax_heads(PROW_OFF, ROW_SLOTS, SUM_OFF, HEAD_DIM, CA_CHUNKS, P_VALID, P_VALID, 0,
                          PPU_SM_MASK_CROSS, SM_SHIFT, TOKENS, (uint64_t)GQA * h);
        imc_run_tokens_ex(Q_OFF, HEAD_DIM, GROUP_ROWS, HEAD_DIM, D_MODEL, HEAD_DIM,
                          0, CA_CHUNKS, MACRO_ROWS);
        ppu_wait_jobs(GROUP_ROWS);

        /* d. V: V[h] from memory, rows 0..191 (ROW, clears) */
        imc_load_ex(V_ADDR + (uint64_t)h * KV_IMG_BYTES, 0, KV_IMG_BYTES, HEAD_DIM, 8,
                    IMC_WLAYOUT_ROW, 0, 0, 0, 0);

        /* e. 150 P rows (192 inputs) -> P @ V -> finish (s_v / s_att) -> ATT[t][64 j ..] */
        ppu_finish_heads(ATT_OFF + (uint64_t)GQA * h * HEAD_DIM, ATT_ROW_BYTES, HEAD_DIM, TOKENS,
                         HEAD_DIM, MULT_ATT[h], REQ_SHIFT, SUM_OFF, 1);
        imc_run_tokens(PROW_OFF, ROW_SLOTS, GROUP_ROWS, CA_SLOTS, HEAD_DIM);
        ppu_wait_jobs(GROUP_ROWS);

        m5_dump_reset_stats();                       /* stats block h + 1: KV group h */
    }
}

/* ---------------------------------------------------------------------------------------------
 * 2 weight banks: the layer as a list of tiles; tile i computes on bank i % 2 while tile i + 1 is
 * loaded into the other bank on the load channel. Per KV group: Wq x3, K_ca^T, V_ca (all from
 * memory, nothing from the buffer).
 * --------------------------------------------------------------------------------------------- */
enum { T_PROJ, T_SCORES, T_PV };
#define TILES_PER_GROUP (GQA + 2)

typedef struct {
    imc_load_t ld;
    int kind;
    int j;              /* T_PROJ: query head */
    int h;              /* KV group */
} tile_t;

static tile_t tiles[N_KV_HEADS * TILES_PER_GROUP];

static int build_tiles(void)
{
    int n = 0;
    for (int h = 0; h < N_KV_HEADS; h++) {
        for (int jj = 0; jj < GQA; jj++) {
            int j = GQA * h + jj;
            imc_load_t wq = {WQ_ADDR + (uint64_t)j * TILE_STRIDE, 0, TILE_BYTES, HEAD_DIM, 0,
                             IMC_WLAYOUT_COL, 0, 0, 0, 4 * HEAD_DIM};
            tiles[n].ld = wq, tiles[n].kind = T_PROJ, tiles[n].j = j, tiles[n].h = h, n++;
        }
        imc_load_t kt = {KT_ADDR + (uint64_t)h * KV_IMG_BYTES, 0, KV_IMG_BYTES, HEAD_DIM, 8,
                         IMC_WLAYOUT_ROW, HEAD_DIM, 0, 0, 0};
        tiles[n].ld = kt, tiles[n].kind = T_SCORES, tiles[n].h = h, n++;
        imc_load_t v = {V_ADDR + (uint64_t)h * KV_IMG_BYTES, 0, KV_IMG_BYTES, HEAD_DIM, 8,
                        IMC_WLAYOUT_ROW, 0, 0, 0, 0};
        tiles[n].ld = v, tiles[n].kind = T_PV, tiles[n].h = h, n++;
    }
    return n;
}

/* Start a tile's compute on `bank` (non-blocking); returns the PPU jobs it makes */
static int tile_compute(const tile_t *t, int bank)
{
    switch (t->kind) {
    case T_PROJ:
        ppu_chain_scaled(Q_OFF + (uint64_t)(t->j % GQA) * Q_BYTES, HEAD_DIM, HEAD_DIM, PPU_MODE_ROPE,
                         INV_Q[t->j], SX_OFF, POS_Q0);
        imc_run_tokens_bank(X_OFF, D_MODEL, TOKENS, D_MODEL, D_MODEL, HEAD_DIM, 0, 1, 0, bank);
        return TOKENS;
    case T_SCORES:
        ppu_softmax_heads(PROW_OFF, ROW_SLOTS, SUM_OFF, HEAD_DIM, CA_CHUNKS, P_VALID, P_VALID, 0,
                          PPU_SM_MASK_CROSS, SM_SHIFT, TOKENS, (uint64_t)GQA * t->h);
        imc_run_tokens_bank(Q_OFF, HEAD_DIM, GROUP_ROWS, HEAD_DIM, D_MODEL, HEAD_DIM,
                            0, CA_CHUNKS, MACRO_ROWS, bank);
        return GROUP_ROWS;
    default: /* T_PV */
        ppu_finish_heads(ATT_OFF + (uint64_t)GQA * t->h * HEAD_DIM, ATT_ROW_BYTES, HEAD_DIM, TOKENS,
                         HEAD_DIM, MULT_ATT[t->h], REQ_SHIFT, SUM_OFF, 1);
        imc_run_tokens_bank(PROW_OFF, ROW_SLOTS, GROUP_ROWS, CA_SLOTS, CA_SLOTS, HEAD_DIM, 0, 1, 0, bank);
        return GROUP_ROWS;
    }
}

/* One tile ahead: compute tile i on bank i % 2 while tile i + 1 loads into the other bank */
static void run_pipelined(int n)
{
    imc_load_start(&tiles[0].ld, 0);
    imc_load_wait();
    for (int i = 0; i < n; i++) {
        int jobs = tile_compute(&tiles[i], i & 1);
        if (i + 1 < n)
            imc_load_start(&tiles[i + 1].ld, (i + 1) & 1);
        ppu_wait_jobs(jobs);          /* compute done (the PPU's last job follows the last token) */
        imc_load_wait();              /* next tile loaded */
        if (i % TILES_PER_GROUP == TILES_PER_GROUP - 1)
            m5_dump_reset_stats();    /* stats block h + 1: KV group h */
    }
}

int main(void)
{
    load_inputs();                                   /* Wq + scales, X, SX, KT, V into memory */
    const int banks = (int)reg_read(IMC_BASE, IMC_NUM_BANKS);
    const int n = build_tiles();
    printf("CA layer 1: P_VALID %d; buffer: ATT at %#x, SX at %#x, layout end %#x of %#x; "
           "%d weight bank(s): %s\n", P_VALID, ATT_OFF, SX_OFF, LAYOUT_END, ACT_BUF_BYTES, banks,
           banks >= 2 ? "load next tile || compute" : "serial");

    m5_reset_stats();
    imc_act_load(X_ADDR, X_OFF, TOKENS * D_MODEL);  /* X and its scales stay for every group */
    imc_act_load(SX_ADDR, SX_OFF, TOKENS * 4);
    ppu_set_c_rows(C_ROW, N_Q_HEADS);               /* the softmax scales, once per layer */
    if (banks >= 2)
        run_pipelined(n);
    else
        run_serial();

    return check_outputs();                          /* last stats block: the check */
}

/* ---------------------------------------------------------------------------------------------
 * Not part of the datapath: loading the inputs and checking the outputs.
 * read() is emulated by gem5 (SE mode) and fills memory directly, outside the measured region.
 * --------------------------------------------------------------------------------------------- */
static void read_file(const char *name, uint64_t addr, long bytes)
{
    char path[512];
    snprintf(path, sizeof path, "%s/%s", ATTN_DATA_DIR, name);
    int fd = open(path, O_RDONLY);
    if (fd < 0 || read(fd, (void *)(uintptr_t)addr, bytes) != bytes) {
        printf("cannot read %s\n", path);
        _exit(2);
    }
    close(fd);
}

static void load_inputs(void)
{
    read_file("Wq.bin", WQ_ADDR, (long)N_Q_HEADS * TILE_STRIDE);
    read_file("X.bin", X_ADDR, (long)TOKENS * D_MODEL);
    read_file("SX.bin", SX_ADDR, (long)TOKENS * 4);
    read_file("KT.bin", KT_ADDR, (long)N_KV_HEADS * KV_IMG_BYTES);
    read_file("V.bin", V_ADDR, (long)N_KV_HEADS * KV_IMG_BYTES);
}

static int check_outputs(void)
{
    static int8_t golden[TOKENS * ATT_ROW_BYTES];
    imc_act_store(ATT_OFF, ATT_CHK_ADDR, TOKENS * ATT_ROW_BYTES);  /* one CMD 5 */
    read_file("ATT_golden.bin", (uint64_t)(uintptr_t)golden, TOKENS * ATT_ROW_BYTES);
    const volatile int8_t *got = (const volatile int8_t *)(uintptr_t)ATT_CHK_ADDR;

    int err = 0, head_err[N_Q_HEADS] = {0};
    for (int t = 0; t < TOKENS; t++)
        for (int i = 0; i < ATT_ROW_BYTES; i++)
            if (got[t * ATT_ROW_BYTES + i] != golden[t * ATT_ROW_BYTES + i]) {
                err++;
                head_err[i / HEAD_DIM]++;
            }
    printf("CA ATT (50 x 960, real data): %d / %d mismatches\n", err, TOKENS * ATT_ROW_BYTES);
    if (err)
        for (int j = 0; j < N_Q_HEADS; j++)
            printf("  head %2d (KV group %d): %d mismatches\n", j, j / GQA, head_err[j]);
    printf("%s\n", err ? "FAIL" : "PASS");
    return err != 0;
}
