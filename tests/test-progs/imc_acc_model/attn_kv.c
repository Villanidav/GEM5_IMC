/*
 * attn_kv.c: the KV region and one attention head of a SmolVLA-expert attention layer on the
 * DIMC (v1 data path: virtual macro 720 x 64 = 5 x 4 Mori macros in sum-5 mode, no bypass,
 * no ping-pong).
 *
 * Activation buffer (256 KiB): per KV head h, two token-major blocks of 227 x 64 int8
 *     K_BLK(h), V_BLK(h): rows 0..176 = prefix (CMD 4 from memory),
 *                         rows 177..226 = the 50 action tokens (PPU, from the projections)
 * One attention head (KV head ATT_HEAD, query q from memory):
 *   scores:  K^T as 4 tiles of 64 keys stacked one per macro row (one CMD 1 through the
 *            transpose buffer); each q row runs 4 passes with q at input offset 144k, so pass k
 *            gives the 64 scores of tile k (the sum-5 tree adds zeros from the other rows)
 *   softmax: the PPU collects the 4 passes of a row (MODE 3) -> P row (uint8 0..127) + sum
 *   P @ V:   V_h row-major (227 x 64) as weights, P rows as inputs
 *   finish:  the PPU divides each row by its sum (MODE 4) -> the ATT region of the buffer
 *            (token-major rows of 15 heads x 64 = 960 B; query head j at + j * 64)
 *
 * Data and golden: gen_attn_kv.py (attn_kv_data/).
 * Config: configs/imc_acc_model/system_validation_mori.py --ppu --inputs=720 --outputs=64
 *         --act-buf-size=256KiB --ppu-rope-half=32 --ppu-tables=<attn_kv_data>
 * Build (from this folder):
 *   riscv64-linux-gnu-gcc -static -O2 -o attn_kv attn_kv.c
 */
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

#include "dimc_hw.h"
#include "attn_kv_data/attn_kv_data.h"

/* --- memory (DMA-visible region, filled before the measured region) ------------------------- */
#define WK_ADDR       (DMA_BASE + 0x020000)  /* 115,200 B: Wk, head h at + h * TILE_BYTES */
#define WV_ADDR       (DMA_BASE + 0x040000)  /* 115,200 B */
#define X_ADDR        (DMA_BASE + 0x060000)  /*  36,000 B */
#define PREFIX_K_ADDR (DMA_BASE + 0x070000)  /*  56,640 B: [h][s][d], 5 x 177 x 64 */
#define PREFIX_V_ADDR (DMA_BASE + 0x080000)  /*  56,640 B */
#define QV_ADDR       (DMA_BASE + 0x093000)  /*   3,200 B: 50 x 64 */
#define P_CHK_ADDR    (DMA_BASE + 0x098000)  /*  12,800 B: P rows copied out for the check */
#define SUM_CHK_ADDR  (DMA_BASE + 0x09C000)  /*     200 B: row sums copied out for the check */
#define KV_CHK_ADDR   (DMA_BASE + 0x0A0000)  /* 145,280 B: the 10 blocks copied out for the check */
#define ATT_CHK_ADDR  (DMA_BASE + 0x0C4000)  /*  48,000 B: the ATT region copied out for the check */

/* --- activation buffer layout (offsets, 256 KiB) ---------------------------------------------- */
#define X_OFF    0x00000                        /* 50 x 720, until the projections are done */
#define QV_OFF   0x03000                        /* then: q, 50 x 64 */
#define PROW_OFF 0x04000                        /*       P rows, 50 x 256 (uint8) */
#define SUM_OFF  0x07400                        /*       row sums, 50 x int32 */
#define K_BLK(h) (0x09000 + (h) * 0x3900)       /* 227 x 64 each */
#define V_BLK(h) (0x1B000 + (h) * 0x3900)
#define ATT_OFF  0x30000                        /* ATT region: 50 rows x 960 B (15 query heads x 64) */

#define PREFIX_BYTES  (PREFIX * HEAD_DIM)       /* 11,328 B per head */
#define N_Q_HEADS     15
#define ATT_ROW_BYTES (N_Q_HEADS * HEAD_DIM)    /* 960 B */
#define ATT_QHEAD     0                         /* query head of this test (uses KV head ATT_HEAD) */
#define ACT_BUF_BYTES 0x40000                   /* --act-buf-size=256KiB */

_Static_assert(X_OFF + TOKENS * D_MODEL <= K_BLK(0), "X overlaps the K blocks");
_Static_assert(BLK_BYTES <= 0x3900, "a K/V block overlaps the next one");
_Static_assert(K_BLK(N_KV_HEADS) <= V_BLK(0), "K blocks overlap the V blocks");
_Static_assert(V_BLK(N_KV_HEADS) <= ATT_OFF, "V blocks overlap the ATT region");
_Static_assert(ATT_OFF + TOKENS * ATT_ROW_BYTES <= ACT_BUF_BYTES, "ATT exceeds the activation buffer");
_Static_assert(ATT_QHEAD * HEAD_DIM + HEAD_DIM <= ATT_ROW_BYTES, "query head out of the ATT row");
_Static_assert(QV_OFF + TOKENS * HEAD_DIM <= PROW_OFF, "q overlaps the P rows");
_Static_assert(PROW_OFF + TOKENS * ROW_SLOTS <= SUM_OFF, "P rows overlap the sums");
_Static_assert(SUM_OFF + TOKENS * 4 <= K_BLK(0), "the sums overlap the K blocks");
_Static_assert(SM_CHUNKS * HEAD_DIM >= KV_ROWS && SM_CHUNKS * HEAD_DIM <= ROW_SLOTS, "score row");
_Static_assert(SM_CHUNKS * MACRO_ROWS <= D_MODEL, "stacked K^T tiles exceed the 720 rows");
_Static_assert(KV_CHK_ADDR + 2 * N_KV_HEADS * BLK_BYTES <= ATT_CHK_ADDR, "KV check overlaps ATT check");
_Static_assert(ATT_CHK_ADDR + TOKENS * ATT_ROW_BYTES <= DMA_BASE + 0x100000, "out of the region");

/* Projection: head h's 720 x 64 tile -> 50 tokens -> PPU -> block h, rows 177..226 */
static void projection(uint64_t w_addr, int ppu_mode, int64_t mult, int is_k)
{
    for (int h = 0; h < N_KV_HEADS; h++) {
        uint64_t rows_177 = (is_k ? K_BLK(h) : V_BLK(h)) + PREFIX * HEAD_DIM;
        imc_load_weights(w_addr + (uint64_t)h * TILE_BYTES, TILE_BYTES, HEAD_DIM);
        ppu_wait();
        ppu_chain(rows_177, HEAD_DIM, HEAD_DIM, ppu_mode, mult, REQ_SHIFT, PREFIX);
        imc_run_tokens(X_OFF, D_MODEL, TOKENS, D_MODEL, HEAD_DIM);
        imc_wait();
    }
}

static void load_inputs(void);
static int check_outputs(void);

int main(void)
{
    load_inputs();                                   /* weights, X, prefix, q into memory */
    printf("ATT region: activation buffer offset %#x, %d rows x %d B (query head %d at + %d)\n",
           ATT_OFF, TOKENS, ATT_ROW_BYTES, ATT_QHEAD, ATT_QHEAD * HEAD_DIM);

    m5_reset_stats();
    /* 1. Fill the KV region: prefix rows from memory, action rows from the projections */
    imc_act_load(X_ADDR, X_OFF, TOKENS * D_MODEL);
    for (int h = 0; h < N_KV_HEADS; h++) {
        imc_act_load(PREFIX_K_ADDR + h * PREFIX_BYTES, K_BLK(h), PREFIX_BYTES);
        imc_act_load(PREFIX_V_ADDR + h * PREFIX_BYTES, V_BLK(h), PREFIX_BYTES);
    }
    projection(WK_ADDR, PPU_MODE_ROPE,    REQ_K_MULT, 1);
    projection(WV_ADDR, PPU_MODE_REQUANT, REQ_V_MULT, 0);
    ppu_wait();
    m5_dump_reset_stats();                           /* stats block 1: KV region filled */

    /* 2. Scores + softmax: K^T stacked (tile k = keys 64k..64k+63 in macro row k), one load;
     *    q row t, pass k: q[t] at input offset 144k -> 64 scores -> PPU row buffer;
     *    after pass 3 the PPU writes P row t (256 B) and its sum into the buffer */
    imc_act_load(QV_ADDR, QV_OFF, TOKENS * HEAD_DIM);   /* X is no longer needed */
    imc_load_kt_stacked(K_BLK(ATT_HEAD), BLK_BYTES, HEAD_DIM, HEAD_DIM);
    ppu_wait();
    ppu_softmax_rows(PROW_OFF, ROW_SLOTS, SUM_OFF, HEAD_DIM, SM_CHUNKS, KV_ROWS, PREFIX, ATT_MASK,
                     SM_SHIFT);
    imc_run_tokens_ex(QV_OFF, HEAD_DIM, TOKENS, HEAD_DIM, D_MODEL, HEAD_DIM,
                      0, SM_CHUNKS, MACRO_ROWS);
    imc_wait();
    ppu_wait();
    m5_dump_reset_stats();                           /* stats block 2: q @ K^T + softmax */

    /* 3. P @ V + finish: V_h row-major (227 x 64), P rows (227 inputs each) -> PPU divides each
     *    row by its sum -> ATT region of the buffer (row t at ATT_OFF + t * 960 + j * 64).
     *    The PPU is idle (block 2 ended with ppu_wait). One wait at the end: 50 finished rows
     *    (the PPU's last row comes after the IMC's last token). */
    imc_load_tile_actbuf(V_BLK(ATT_HEAD), BLK_BYTES, HEAD_DIM, IMC_WLAYOUT_ROW);
    ppu_finish_to(ATT_OFF + ATT_QHEAD * HEAD_DIM, ATT_ROW_BYTES, HEAD_DIM, REQ_ATT_MULT, REQ_SHIFT,
                  SUM_OFF, 1);
    imc_run_tokens(PROW_OFF, ROW_SLOTS, TOKENS, KV_ROWS, HEAD_DIM);
    ppu_wait_jobs(TOKENS);
    m5_dump_reset_stats();                           /* stats block 3: P @ V + finish (4 = check) */

    return check_outputs();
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
    read_file("Wk_packed.bin", WK_ADDR, (long)N_KV_HEADS * TILE_BYTES);
    read_file("Wv_packed.bin", WV_ADDR, (long)N_KV_HEADS * TILE_BYTES);
    read_file("X.bin", X_ADDR, (long)TOKENS * D_MODEL);
    read_file("prefix_K.bin", PREFIX_K_ADDR, (long)N_KV_HEADS * PREFIX_BYTES);
    read_file("prefix_V.bin", PREFIX_V_ADDR, (long)N_KV_HEADS * PREFIX_BYTES);
    read_file("q.bin", QV_ADDR, (long)TOKENS * HEAD_DIM);
}

static int compare(const char *name, uint64_t got_addr, const char *golden_file, int n)
{
    static int8_t golden[2 * N_KV_HEADS * BLK_BYTES];
    read_file(golden_file, (uint64_t)(uintptr_t)golden, n);
    const volatile int8_t *got = (const volatile int8_t *)(uintptr_t)got_addr;
    int err = 0;
    for (int i = 0; i < n; i++)
        err += (got[i] != golden[i]);
    printf("%s: %d / %d mismatches\n", name, err, n);
    return err;
}

/* ATT: query head ATT_QHEAD's 64 values of each 960 B row, against the 50 x 64 golden */
static int compare_att(void)
{
    static int8_t golden[TOKENS * HEAD_DIM];
    read_file("ATT_golden.bin", (uint64_t)(uintptr_t)golden, TOKENS * HEAD_DIM);
    const volatile int8_t *got = (const volatile int8_t *)(uintptr_t)ATT_CHK_ADDR;
    int err = 0;
    for (int t = 0; t < TOKENS; t++)
        for (int j = 0; j < HEAD_DIM; j++)
            err += (got[t * ATT_ROW_BYTES + ATT_QHEAD * HEAD_DIM + j] != golden[t * HEAD_DIM + j]);
    printf("ATT (P @ V / sum): %d / %d mismatches\n", err, TOKENS * HEAD_DIM);
    return err;
}

static int check_outputs(void)
{
    /* the 10 blocks, K_0..K_4 then V_0..V_4, copied out contiguously; then P rows, sums, and the
     * whole ATT region in one CMD 5 */
    for (int h = 0; h < N_KV_HEADS; h++) {
        imc_act_store(K_BLK(h), KV_CHK_ADDR + (uint64_t)h * BLK_BYTES, BLK_BYTES);
        imc_act_store(V_BLK(h), KV_CHK_ADDR + (uint64_t)(N_KV_HEADS + h) * BLK_BYTES, BLK_BYTES);
    }
    imc_act_store(PROW_OFF, P_CHK_ADDR, TOKENS * ROW_SLOTS);
    imc_act_store(SUM_OFF, SUM_CHK_ADDR, TOKENS * 4);
    imc_act_store(ATT_OFF, ATT_CHK_ADDR, TOKENS * ATT_ROW_BYTES);
    int err = compare("KV blocks", KV_CHK_ADDR, "KV_golden.bin", 2 * N_KV_HEADS * BLK_BYTES)
            + compare("P rows (softmax)", P_CHK_ADDR, "P_golden.bin", TOKENS * ROW_SLOTS)
            + compare("row sums", SUM_CHK_ADDR, "SUM_golden.bin", TOKENS * 4)
            + compare_att();
    printf("%s\n", err ? "FAIL" : "PASS");
    return err != 0;
}
