#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

#include "dimc_hw.h"
#include "attn_layer_data/attn_layer_data.h"

/* --- memory (DMA-visible region, filled before the measured region) ------------------------- */
#define WQ_ADDR      (DMA_BASE + 0x020000)  /* 349,440 B: head j's tile + scales at + j * TILE_STRIDE */
#define WK_ADDR      (DMA_BASE + 0x076000)  /* 116,480 B: KV head h at + h * TILE_STRIDE */
#define WV_ADDR      (DMA_BASE + 0x093000)  /* 116,480 B */
#define X_ADDR       (DMA_BASE + 0x0B0000)  /*  36,000 B */
#define SX_ADDR      (DMA_BASE + 0x0B9000)  /*     200 B: s_x[t], int32 Q24 */
#define KT_ADDR      (DMA_BASE + 0x0BA000)  /*  61,440 B: KV head h at + h * KV_IMG_BYTES */
#define V_ADDR       (DMA_BASE + 0x0C9000)  /*  61,440 B */
#define ATT_CHK_ADDR (DMA_BASE + 0x0D8000)  /*  48,000 B: the ATT region copied out for the check */

/* --- activation buffer layout (offsets, 144 KiB) ---------------------------------------------- */
#define X_OFF     0x00000                       /* 50 x 720, loaded once */
#define K_ACT_OFF 0x08CA0                       /* 50 x 64, token-major */
#define V_ACT_OFF 0x09920                       /* 50 x 64, token-major */
#define Q_OFF     0x0A5A0                       /* 3 x 50 x 64: row r = head r / 50, token r % 50 */
#define PROW_OFF  0x0E000                       /* 150 x 256 (uint8 P rows) */
#define SUM_OFF   0x17600                       /* 150 x int32 */
#define ATT_OFF   0x17860                       /* 50 x 960: token-major, head j at + j * 64 */
#define SX_OFF    0x233E0                       /* 50 x int32: s_x[t] (Q24) */
#define LAYOUT_END (SX_OFF + TOKENS * 4)        /* 0x234A8 */
#define ACT_BUF_BYTES 0x24000                   /* --act-buf-size=144KiB */

#define ACT_BYTES  (TOKENS * HEAD_DIM)          /* 3,200 B: K_act, V_act, one Q head */
#define GROUP_ROWS (GQA * TOKENS)               /* 150 rows per KV group */

_Static_assert(X_OFF + TOKENS * D_MODEL <= K_ACT_OFF, "X overlaps K_act");
_Static_assert(K_ACT_OFF + ACT_BYTES <= V_ACT_OFF, "K_act overlaps V_act");
_Static_assert(V_ACT_OFF + ACT_BYTES <= Q_OFF, "V_act overlaps Q");
_Static_assert(Q_OFF + GQA * ACT_BYTES <= PROW_OFF, "Q overlaps the P rows");
_Static_assert(PROW_OFF + GROUP_ROWS * ROW_SLOTS <= SUM_OFF, "P rows overlap the sums");
_Static_assert(SUM_OFF + GROUP_ROWS * 4 <= ATT_OFF, "the sums overlap ATT");
_Static_assert(ATT_OFF + TOKENS * ATT_ROW_BYTES <= SX_OFF, "ATT overlaps SX");
_Static_assert(LAYOUT_END <= ACT_BUF_BYTES, "the layout exceeds the 144 KiB buffer");
_Static_assert(P_VALID <= PRE_KEYS && ACT_BASE == PRE_KEYS, "slot mapping");
_Static_assert(PV_ROWS <= SM_CHUNKS * HEAD_DIM && SM_CHUNKS * HEAD_DIM <= ROW_SLOTS, "score row");
_Static_assert(SM_CHUNKS * MACRO_ROWS <= D_MODEL, "stacked K^T tiles exceed the 720 rows");
_Static_assert(WQ_ADDR + N_Q_HEADS * TILE_STRIDE <= WK_ADDR, "Wq overlaps Wk");
_Static_assert(WK_ADDR + N_KV_HEADS * TILE_STRIDE <= WV_ADDR, "Wk overlaps Wv");
_Static_assert(WV_ADDR + N_KV_HEADS * TILE_STRIDE <= X_ADDR, "Wv overlaps X");
_Static_assert(X_ADDR + TOKENS * D_MODEL <= SX_ADDR, "X overlaps SX");
_Static_assert(SX_ADDR + TOKENS * 4 <= KT_ADDR, "SX overlaps KT");
_Static_assert(KT_ADDR + N_KV_HEADS * KV_IMG_BYTES <= V_ADDR, "KT overlaps V");
_Static_assert(V_ADDR + N_KV_HEADS * KV_IMG_BYTES <= ATT_CHK_ADDR, "V overlaps ATT");
_Static_assert(ATT_CHK_ADDR + TOKENS * ATT_ROW_BYTES <= DMA_BASE + 0x100000, "out of the region");

/* One head's projection: its 720 x 64 W4 tile and 64 channel scales, 50 tokens of X -> PPU
 * (real scales: SX[t] x SW[c] x inv_sout; RoPE at pos0 + t for MODE 2) -> 50 rows of 64 at
 * out_off. One wait at the end (50 PPU jobs = the IMC's tokens are done too). */
static void project_head(uint64_t w_tile, uint64_t out_off, int ppu_mode, int64_t inv_sout, int pos0)
{
    imc_load_weights_scaled(w_tile, TILE_BYTES, HEAD_DIM);
    ppu_chain_scaled(out_off, HEAD_DIM, HEAD_DIM, ppu_mode, inv_sout, SX_OFF, pos0);
    imc_run_tokens(X_OFF, D_MODEL, TOKENS, D_MODEL, HEAD_DIM);
    ppu_wait_jobs(TOKENS);
}

static void load_inputs(void);
static int check_outputs(void);

/* 1 weight bank: the serial flow (each load, wait, compute, wait), as before */
static void run_serial(void)
{
    for (int h = 0; h < N_KV_HEADS; h++) {
        /* a. projections: K_act (RoPE), V_act, Q_3h..Q_3h+2 (RoPE) -> buffer */
        project_head(WK_ADDR + (uint64_t)h * TILE_STRIDE, K_ACT_OFF, PPU_MODE_ROPE, INV_K[h], POS_Q0);
        project_head(WV_ADDR + (uint64_t)h * TILE_STRIDE, V_ACT_OFF, PPU_MODE_REQUANT, INV_V[h], 0);
        for (int jj = 0; jj < GQA; jj++) {
            int j = GQA * h + jj;
            project_head(WQ_ADDR + (uint64_t)j * TILE_STRIDE, Q_OFF + (uint64_t)jj * ACT_BYTES,
                         PPU_MODE_ROPE, INV_Q[j], POS_Q0);
        }

        /* b. K^T: tiles 0..2 from memory (stacked ROW, 64 rows per macro row, clears the tile);
         *    tile 3 = K_act from the buffer via the transposer (COL, rows 432.., cols 0..49) */
        imc_load_ex(KT_ADDR + (uint64_t)h * KV_IMG_BYTES, 0, KV_IMG_BYTES, HEAD_DIM, 8,
                    IMC_WLAYOUT_ROW, HEAD_DIM, 0, 0, 0);
        imc_load_ex(K_ACT_OFF, 1, ACT_BYTES, TOKENS, 8, IMC_WLAYOUT_COL, 0,
                    (SM_CHUNKS - 1) * MACRO_ROWS, 1, 0);

        /* c. 150 Q rows x 4 passes (Q at input offset 144k) -> softmax rows -> P, sums */
        ppu_softmax_heads(PROW_OFF, ROW_SLOTS, SUM_OFF, HEAD_DIM, SM_CHUNKS, PV_ROWS, P_VALID,
                          ACT_BASE, ATT_MASK, SM_SHIFT, TOKENS, (uint64_t)GQA * h);
        imc_run_tokens_ex(Q_OFF, HEAD_DIM, GROUP_ROWS, HEAD_DIM, D_MODEL, HEAD_DIM,
                          0, SM_CHUNKS, MACRO_ROWS);
        ppu_wait_jobs(GROUP_ROWS);

        /* d. V: rows 0..191 from memory (ROW, clears), rows 192..241 = V_act from the buffer */
        imc_load_ex(V_ADDR + (uint64_t)h * KV_IMG_BYTES, 0, KV_IMG_BYTES, HEAD_DIM, 8,
                    IMC_WLAYOUT_ROW, 0, 0, 0, 0);
        imc_load_ex(V_ACT_OFF, 1, ACT_BYTES, HEAD_DIM, 8, IMC_WLAYOUT_ROW, 0, ACT_BASE, 1, 0);

        /* e. 150 P rows (242 inputs) -> P @ V -> finish (s_v / s_att) -> ATT[t][64 j ..] */
        ppu_finish_heads(ATT_OFF + (uint64_t)GQA * h * HEAD_DIM, ATT_ROW_BYTES, HEAD_DIM, TOKENS,
                         HEAD_DIM, MULT_ATT[h], REQ_SHIFT, SUM_OFF, 1);
        imc_run_tokens(PROW_OFF, ROW_SLOTS, GROUP_ROWS, PV_ROWS, HEAD_DIM);
        ppu_wait_jobs(GROUP_ROWS);

        m5_dump_reset_stats();                       /* stats block h + 1: KV group h */
    }
}

/* ---------------------------------------------------------------------------------------------
 * 2 weight banks: the layer as a list of tiles; tile i computes on bank i % 2 while tile i + 1 is
 * loaded into the other bank on the load channel. Per KV group: Wk, Wv, Wq x3, K^T (prefix from
 * memory + K_act from the buffer), V (prefix + V_act). Every buffer source of a load (K_act,
 * V_act) is written by an earlier tile of the same group, before its load starts.
 * --------------------------------------------------------------------------------------------- */
enum { T_PROJ, T_SCORES, T_PV };
#define TILES_PER_GROUP (2 + GQA + 2)

typedef struct {
    int n_loads;
    imc_load_t ld[2];
    int kind;
    uint64_t out_off;   /* T_PROJ: output, PPU mode, 2^16 / s_out, RoPE position of token 0 */
    int mode;
    int64_t inv;
    int pos0;
    int h;              /* KV group */
} tile_t;

static tile_t tiles[N_KV_HEADS * TILES_PER_GROUP];

/* A W4 tile from memory with its 64 channel scales (as imc_load_weights_scaled) */
static tile_t *proj_tile(tile_t *t, uint64_t w_tile, uint64_t out_off, int mode, int64_t inv, int pos0)
{
    imc_load_t l = {w_tile, 0, TILE_BYTES, HEAD_DIM, 0, IMC_WLAYOUT_COL, 0, 0, 0, 4 * HEAD_DIM};
    t->n_loads = 1;
    t->ld[0] = l;
    t->kind = T_PROJ;
    t->out_off = out_off;
    t->mode = mode;
    t->inv = inv;
    t->pos0 = pos0;
    return t;
}

static int build_tiles(void)
{
    int n = 0;
    for (int h = 0; h < N_KV_HEADS; h++) {
        proj_tile(&tiles[n++], WK_ADDR + (uint64_t)h * TILE_STRIDE, K_ACT_OFF, PPU_MODE_ROPE, INV_K[h], POS_Q0)->h = h;
        proj_tile(&tiles[n++], WV_ADDR + (uint64_t)h * TILE_STRIDE, V_ACT_OFF, PPU_MODE_REQUANT, INV_V[h], 0)->h = h;
        for (int jj = 0; jj < GQA; jj++) {
            int j = GQA * h + jj;
            proj_tile(&tiles[n++], WQ_ADDR + (uint64_t)j * TILE_STRIDE, Q_OFF + (uint64_t)jj * ACT_BYTES,
                      PPU_MODE_ROPE, INV_Q[j], POS_Q0)->h = h;
        }
        /* K^T: prefix tiles 0..2 from memory (stacked ROW, clears), K_act via the transposer */
        tile_t *k = &tiles[n++];
        imc_load_t kpre = {KT_ADDR + (uint64_t)h * KV_IMG_BYTES, 0, KV_IMG_BYTES, HEAD_DIM, 8,
                           IMC_WLAYOUT_ROW, HEAD_DIM, 0, 0, 0};
        imc_load_t kact = {K_ACT_OFF, 1, ACT_BYTES, TOKENS, 8, IMC_WLAYOUT_COL, 0,
                           (SM_CHUNKS - 1) * MACRO_ROWS, 1, 0};
        k->n_loads = 2, k->ld[0] = kpre, k->ld[1] = kact, k->kind = T_SCORES, k->h = h;
        /* V: prefix rows 0..191 from memory (ROW, clears), V_act rows 192..241 */
        tile_t *v = &tiles[n++];
        imc_load_t vpre = {V_ADDR + (uint64_t)h * KV_IMG_BYTES, 0, KV_IMG_BYTES, HEAD_DIM, 8,
                           IMC_WLAYOUT_ROW, 0, 0, 0, 0};
        imc_load_t vact = {V_ACT_OFF, 1, ACT_BYTES, HEAD_DIM, 8, IMC_WLAYOUT_ROW, 0, ACT_BASE, 1, 0};
        v->n_loads = 2, v->ld[0] = vpre, v->ld[1] = vact, v->kind = T_PV, v->h = h;
    }
    return n;
}

/* Load a tile into `bank` on the load channel; returns while its last load is still running */
static void tile_load(const tile_t *t, int bank)
{
    for (int k = 0; k < t->n_loads; k++) {
        if (k)
            imc_load_wait();          /* the parts of one tile go one after the other */
        imc_load_start(&t->ld[k], bank);
    }
}

/* Start a tile's compute on `bank` (non-blocking); returns the PPU jobs it makes */
static int tile_compute(const tile_t *t, int bank)
{
    switch (t->kind) {
    case T_PROJ:
        ppu_chain_scaled(t->out_off, HEAD_DIM, HEAD_DIM, t->mode, t->inv, SX_OFF, t->pos0);
        imc_run_tokens_bank(X_OFF, D_MODEL, TOKENS, D_MODEL, D_MODEL, HEAD_DIM, 0, 1, 0, bank);
        return TOKENS;
    case T_SCORES:
        ppu_softmax_heads(PROW_OFF, ROW_SLOTS, SUM_OFF, HEAD_DIM, SM_CHUNKS, PV_ROWS, P_VALID,
                          ACT_BASE, ATT_MASK, SM_SHIFT, TOKENS, (uint64_t)GQA * t->h);
        imc_run_tokens_bank(Q_OFF, HEAD_DIM, GROUP_ROWS, HEAD_DIM, D_MODEL, HEAD_DIM,
                            0, SM_CHUNKS, MACRO_ROWS, bank);
        return GROUP_ROWS;
    default: /* T_PV */
        ppu_finish_heads(ATT_OFF + (uint64_t)GQA * t->h * HEAD_DIM, ATT_ROW_BYTES, HEAD_DIM, TOKENS,
                         HEAD_DIM, MULT_ATT[t->h], REQ_SHIFT, SUM_OFF, 1);
        imc_run_tokens_bank(PROW_OFF, ROW_SLOTS, GROUP_ROWS, PV_ROWS, PV_ROWS, HEAD_DIM, 0, 1, 0, bank);
        return GROUP_ROWS;
    }
}

/* One tile ahead: compute tile i on bank i % 2 while tile i + 1 loads into the other bank */
static void run_pipelined(int n)
{
    tile_load(&tiles[0], 0);
    imc_load_wait();
    for (int i = 0; i < n; i++) {
        int jobs = tile_compute(&tiles[i], i & 1);
        if (i + 1 < n)
            tile_load(&tiles[i + 1], (i + 1) & 1);
        ppu_wait_jobs(jobs);          /* compute done (the PPU's last job follows the last token) */
        imc_load_wait();              /* next tile loaded */
        if (i % TILES_PER_GROUP == TILES_PER_GROUP - 1)
            m5_dump_reset_stats();    /* stats block h + 1: KV group h */
    }
}

int main(void)
{
    load_inputs();                                   /* weights + scales, X, SX, prefix images */
    const int banks = (int)reg_read(IMC_BASE, IMC_NUM_BANKS);
    const int n = build_tiles();
    printf("SA layer 0: P_VALID %d; buffer: ATT at %#x, SX at %#x, layout end %#x of %#x; "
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
    read_file("Wk.bin", WK_ADDR, (long)N_KV_HEADS * TILE_STRIDE);
    read_file("Wv.bin", WV_ADDR, (long)N_KV_HEADS * TILE_STRIDE);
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
    printf("SA ATT (50 x 960, real data): %d / %d mismatches\n", err, TOKENS * ATT_ROW_BYTES);
    if (err)
        for (int j = 0; j < N_Q_HEADS; j++)
            printf("  head %2d (KV group %d): %d mismatches\n", j, j / GQA, head_err[j]);
    printf("%s\n", err ? "FAIL" : "PASS");
    return err != 0;
}
