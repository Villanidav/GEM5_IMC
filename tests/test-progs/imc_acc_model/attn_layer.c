/*
 * attn_layer.c: one full SmolVLA-expert self-attention layer up to ATT (before o_proj) on the
 * DIMC, one KV group at a time (v1 data path: virtual macro 720 x 64 = 5 x 4 Mori macros in
 * sum-5 mode, no bypass, no ping-pong).
 *
 * Activation buffer (192 KiB), reused by every KV group h (except X and ATT, kept throughout):
 *   X (50 x 720) | K block | V block (227 x 64: prefix rows 0..176, action rows 177..226)
 *   | Q_3h..Q_3h+2 (3 x 50 x 64) | P rows (150 x 256) | sums (150 x int32) | ATT (50 x 960)
 * Per KV group h:
 *   a. CMD 4: prefix K_h, V_h (177 x 64 each) -> the K / V blocks
 *   b. projections (W4, from X): K_h (requant + RoPE) and V_h (requant) -> rows 177..226 of the
 *      blocks; Q_j, j = 3h..3h+2 (requant + RoPE, 1/8 folded into Q's scale) -> Q region
 *   c. stacked K^T load (WLAYOUT 2: 4 tiles of 64 keys, one per macro row, via the transposer)
 *   d. q @ K^T + softmax: ONE chain over 150 rows (3 heads x 50 tokens) x 4 passes (IN_PASSES)
 *      -> P rows and sums in the buffer (row r = token r % 50 of head r / 50)
 *   e. V load (ROW, 227 rows)
 *   f. P @ V + finish: ONE chain over 150 rows -> ATT[t][64 j .. 64 j + 63]
 * End: one CMD 5 of the ATT region (50 x 960) for the check.
 *
 * Data and golden: gen_attn_layer.py (attn_layer_data/).
 * Config: configs/imc_acc_model/system_validation_mori.py --ppu --inputs=720 --outputs=64
 *         --act-buf-size=192KiB --ppu-rope-half=32 --ppu-tables=<attn_layer_data>
 * Build (from this folder):
 *   riscv64-linux-gnu-gcc -static -O2 -o attn_layer attn_layer.c
 */
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

#include "dimc_hw.h"
#include "attn_layer_data/attn_layer_data.h"

/* --- memory (DMA-visible region, filled before the measured region) ------------------------- */
#define WQ_ADDR       (DMA_BASE + 0x020000)  /* 345,600 B: Wq, head j at + j * TILE_BYTES */
#define WK_ADDR       (DMA_BASE + 0x075000)  /* 115,200 B: Wk, KV head h at + h * TILE_BYTES */
#define WV_ADDR       (DMA_BASE + 0x092000)  /* 115,200 B */
#define X_ADDR        (DMA_BASE + 0x0AF000)  /*  36,000 B */
#define PREFIX_K_ADDR (DMA_BASE + 0x0B8000)  /*  56,640 B: [h][s][d], 5 x 177 x 64 */
#define PREFIX_V_ADDR (DMA_BASE + 0x0C6000)  /*  56,640 B */
#define ATT_CHK_ADDR  (DMA_BASE + 0x0D4000)  /*  48,000 B: the ATT region copied out for the check */

/* --- activation buffer layout (offsets, 192 KiB) ---------------------------------------------- */
#define X_OFF    0x00000                        /* 50 x 720 */
#define K_OFF    0x09000                        /* 227 x 64 */
#define V_OFF    0x0D000                        /* 227 x 64 */
#define Q_OFF    0x11000                        /* 3 x 50 x 64: row r = head r / 50, token r % 50 */
#define PROW_OFF 0x13800                        /* 150 x 256 (uint8 P rows) */
#define SUM_OFF  0x1CE00                        /* 150 x int32 */
#define ATT_OFF  0x1D400                        /* 50 x 960: token-major, head j at + j * 64 */
#define ACT_BUF_BYTES 0x30000                   /* --act-buf-size=192KiB */

#define PREFIX_BYTES (PREFIX * HEAD_DIM)        /* 11,328 B per head */
#define GROUP_ROWS   (GQA * TOKENS)             /* 150 rows per KV group */

_Static_assert(X_OFF + TOKENS * D_MODEL <= K_OFF, "X overlaps the K block");
_Static_assert(K_OFF + BLK_BYTES <= V_OFF, "K block overlaps the V block");
_Static_assert(V_OFF + BLK_BYTES <= Q_OFF, "V block overlaps Q");
_Static_assert(Q_OFF + GROUP_ROWS * HEAD_DIM <= PROW_OFF, "Q overlaps the P rows");
_Static_assert(PROW_OFF + GROUP_ROWS * ROW_SLOTS <= SUM_OFF, "P rows overlap the sums");
_Static_assert(SUM_OFF + GROUP_ROWS * 4 <= ATT_OFF, "the sums overlap ATT");
_Static_assert(ATT_OFF + TOKENS * ATT_ROW_BYTES <= ACT_BUF_BYTES, "ATT exceeds the buffer");
_Static_assert(SM_CHUNKS * HEAD_DIM >= KV_ROWS && SM_CHUNKS * HEAD_DIM <= ROW_SLOTS, "score row");
_Static_assert(SM_CHUNKS * MACRO_ROWS <= D_MODEL, "stacked K^T tiles exceed the 720 rows");
_Static_assert(WQ_ADDR + N_Q_HEADS * TILE_BYTES <= WK_ADDR, "Wq overlaps Wk");
_Static_assert(WK_ADDR + N_KV_HEADS * TILE_BYTES <= WV_ADDR, "Wk overlaps Wv");
_Static_assert(WV_ADDR + N_KV_HEADS * TILE_BYTES <= X_ADDR, "Wv overlaps X");
_Static_assert(X_ADDR + TOKENS * D_MODEL <= PREFIX_K_ADDR, "X overlaps the prefix");
_Static_assert(PREFIX_K_ADDR + N_KV_HEADS * PREFIX_BYTES <= PREFIX_V_ADDR, "prefix K overlaps V");
_Static_assert(PREFIX_V_ADDR + N_KV_HEADS * PREFIX_BYTES <= ATT_CHK_ADDR, "prefix V overlaps ATT");
_Static_assert(ATT_CHK_ADDR + TOKENS * ATT_ROW_BYTES <= DMA_BASE + 0x100000, "out of the region");

/* One head's projection: its 720 x 64 W4 tile, 50 tokens of X -> PPU -> 50 rows of 64 at out_off.
 * One wait at the end (50 PPU jobs = the IMC's tokens are done too). RoPE positions 177 + t. */
static void project_head(uint64_t w_tile, uint64_t out_off, int ppu_mode, int64_t mult)
{
    imc_load_weights(w_tile, TILE_BYTES, HEAD_DIM);
    ppu_chain(out_off, HEAD_DIM, HEAD_DIM, ppu_mode, mult, REQ_SHIFT, PREFIX);
    imc_run_tokens(X_OFF, D_MODEL, TOKENS, D_MODEL, HEAD_DIM);
    ppu_wait_jobs(TOKENS);
}

static void load_inputs(void);
static int check_outputs(void);

int main(void)
{
    load_inputs();                                   /* weights, X, prefix into memory */
    printf("ATT region: activation buffer offset %#x, %d rows x %d B (head j at + j * %d)\n",
           ATT_OFF, TOKENS, ATT_ROW_BYTES, HEAD_DIM);

    m5_reset_stats();
    imc_act_load(X_ADDR, X_OFF, TOKENS * D_MODEL);  /* X stays for every group (in group 0) */

    for (int h = 0; h < N_KV_HEADS; h++) {
        /* a. prefix K_h, V_h -> rows 0..176 of the blocks */
        imc_act_load(PREFIX_K_ADDR + (uint64_t)h * PREFIX_BYTES, K_OFF, PREFIX_BYTES);
        imc_act_load(PREFIX_V_ADDR + (uint64_t)h * PREFIX_BYTES, V_OFF, PREFIX_BYTES);

        /* b. projections: K_h, V_h -> rows 177..226; Q_3h..Q_3h+2 -> Q region */
        project_head(WK_ADDR + (uint64_t)h * TILE_BYTES, K_OFF + PREFIX_BYTES,
                     PPU_MODE_ROPE, REQ_K_MULT);
        project_head(WV_ADDR + (uint64_t)h * TILE_BYTES, V_OFF + PREFIX_BYTES,
                     PPU_MODE_REQUANT, REQ_V_MULT);
        for (int jj = 0; jj < GQA; jj++)
            project_head(WQ_ADDR + (uint64_t)(GQA * h + jj) * TILE_BYTES,
                         Q_OFF + (uint64_t)jj * TOKENS * HEAD_DIM, PPU_MODE_ROPE, REQ_Q_MULT);

        /* c. K^T stacked: tile k = keys 64k..64k+63 in macro row k, one load */
        imc_load_kt_stacked(K_OFF, BLK_BYTES, HEAD_DIM, HEAD_DIM);

        /* d. 150 Q rows x 4 passes (Q at input offset 144k) -> softmax rows -> P, sums */
        ppu_softmax_heads(PROW_OFF, ROW_SLOTS, SUM_OFF, HEAD_DIM, SM_CHUNKS, KV_ROWS, PREFIX, 0,
                          ATT_MASK, SM_SHIFT, TOKENS, (uint64_t)h * GROUP_ROWS);
        imc_run_tokens_ex(Q_OFF, HEAD_DIM, GROUP_ROWS, HEAD_DIM, D_MODEL, HEAD_DIM,
                          0, SM_CHUNKS, MACRO_ROWS);
        ppu_wait_jobs(GROUP_ROWS);

        /* e. V_h row-major (227 x 64) */
        imc_load_tile_actbuf(V_OFF, BLK_BYTES, HEAD_DIM, IMC_WLAYOUT_ROW);

        /* f. 150 P rows -> P @ V -> finish -> ATT[t][64 j ..], j = 3h + r / 50 */
        ppu_finish_heads(ATT_OFF + (uint64_t)GQA * h * HEAD_DIM, ATT_ROW_BYTES, HEAD_DIM, TOKENS,
                         HEAD_DIM, REQ_ATT_MULT, REQ_SHIFT, SUM_OFF, 1);
        imc_run_tokens(PROW_OFF, ROW_SLOTS, GROUP_ROWS, KV_ROWS, HEAD_DIM);
        ppu_wait_jobs(GROUP_ROWS);

        m5_dump_reset_stats();                       /* stats block h + 1: KV group h */
    }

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
    read_file("Wq_packed.bin", WQ_ADDR, (long)N_Q_HEADS * TILE_BYTES);
    read_file("Wk_packed.bin", WK_ADDR, (long)N_KV_HEADS * TILE_BYTES);
    read_file("Wv_packed.bin", WV_ADDR, (long)N_KV_HEADS * TILE_BYTES);
    read_file("X.bin", X_ADDR, (long)TOKENS * D_MODEL);
    read_file("prefix_K.bin", PREFIX_K_ADDR, (long)N_KV_HEADS * PREFIX_BYTES);
    read_file("prefix_V.bin", PREFIX_V_ADDR, (long)N_KV_HEADS * PREFIX_BYTES);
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
    printf("ATT (50 x 960): %d / %d mismatches\n", err, TOKENS * ATT_ROW_BYTES);
    if (err)
        for (int j = 0; j < N_Q_HEADS; j++)
            printf("  head %2d (KV group %d): %d mismatches\n", j, j / GQA, head_err[j]);
    printf("%s\n", err ? "FAIL" : "PASS");
    return err != 0;
}
