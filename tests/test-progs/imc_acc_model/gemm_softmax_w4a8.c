/*
 * gemm_softmax_w4a8.c: one W4A8 GEMM on the DIMC, then softmax on the CPU.
 * Based on two_gemm_w4a8.c (GEMM2 removed).
 *
 *   GEMM:     Y = requant(X @ W1)   X 50x144 int8, W1 144x32 int4   (DIMC, CMD=2 per token)
 *             W1 is 32 columns wide, the macro 16 -> 2 tiles, no weight banks:
 *             tile 0 (outputs 0-15): load once, all 50 tokens; then tile 1 (outputs 16-31): same.
 *   softmax:  per token and per tile, over each tile's 16 outputs (CPU).
 *             Software pipeline: while the DIMC computes token t, the CPU does the softmax of
 *             the previous token (t-1); across tiles, while the next tile's weights load.
 *             z = Y / 2^GS_SM_SHIFT,   P = floor(255 * exp(z - z_max) + 0.5)   (uint8)
 *
 * P is compared with the golden result from gen_gemm_softmax.py -> PASS / FAIL.
 *
 * Hardware config 0 (configs/imc_acc_model/system_validation_w4a8.py):
 *   di=144, do_dim=16, num_macros=1, m_batches=1, bw=4, bi=8, weight_signed, input_signed
 *
 * Build (from this folder, after running gen_gemm_softmax.py):
 *   riscv64-linux-gnu-gcc -static -O2 -ffp-contract=off -o gemm_softmax_w4a8 gemm_softmax_w4a8.c -lm
 * -ffp-contract=off: keeps 255*e + 0.5 as a multiply then an add (no fused multiply-add),
 *                    so the rounding matches Python exactly.
 * -lm: exp() and floor() from the C math library.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include "gemm_softmax_data/gemm_softmax_data.h"

// ---------------------------------------------------------
// 1. HARDWARE DEFINITIONS (as in cnn_layer-o2.c)
// ---------------------------------------------------------
#define IMC_BASE 0x30000000
#define DMA_BASE 0x10000000

#define REG_SRC         0x00
#define REG_DST         0x08
#define REG_WGT         0x10
#define REG_SIZE        0x18
#define REG_CMD         0x20
#define REG_STATUS      0x28
#define REG_BANK        0x30
#define REG_ACTIVE_COLS 0x38
#define REG_ACTIVE_ROWS 0x40

#define CMD_LOAD_WEIGHTS 1
#define CMD_COMPUTE      2

#define HW_MAX_ROWS 144
#define HW_MAX_COLS 16
_Static_assert(GS_K1 <= HW_MAX_ROWS, "GEMM depth exceeds the macro rows (would need partial sums)");
_Static_assert(GS_TILE_COLS == HW_MAX_COLS, "tile width must equal the macro columns");
_Static_assert(GS_N1 == GS_NTILES * GS_TILE_COLS, "N must be a whole number of tiles");

// DMA-visible buffers, outside the L1D range (which ends at 0x10020000).
// The DMA uses physical addresses, so everything it reads or writes must be in the region
// the config maps 1:1 (virtual = physical) at DMA_BASE.
#define WGT1_ADDR   (DMA_BASE + 0x20000)  // 2304 B: W1 packed, tile t at WGT1_ADDR + t*1152
#define X_ADDR      (DMA_BASE + 0x30000)  // 7200 B: all tokens, X[t] at X_ADDR + t*144
#define HW_OUT_ADDR (DMA_BASE + 0x40200)  //   64 B: 16 int32 accumulators
_Static_assert(GS_TOKENS * GS_K1 <= 0x10000, "X does not fit before the next buffer");

static void reg_write(int offset, uint64_t val)
{
    *(volatile uint64_t *)(uintptr_t)(IMC_BASE + offset) = val;
}

static uint64_t reg_read(int offset)
{
    return *(volatile uint64_t *)(uintptr_t)(IMC_BASE + offset);
}

static void m5_reset_stats(uint64_t delay, uint64_t period)
{
    register uint64_t a0 asm("a0") = delay;
    register uint64_t a1 asm("a1") = period;
    asm volatile(".insn r 0x7B, 0x0, 0x40, x0, %0, %1" ::"r"(a0), "r"(a1));
}

static void m5_dump_stats(uint64_t delay, uint64_t period)
{
    register uint64_t a0 asm("a0") = delay;
    register uint64_t a1 asm("a1") = period;
    asm volatile(".insn r 0x7B, 0x0, 0x41, x0, %0, %1" ::"r"(a0), "r"(a1));
}

// 0x42 = M5OP_DUMP_RESET_STATS (include/gem5/asm/generic/m5ops.h): write a stats block, then zero
static void m5_dump_reset_stats(uint64_t delay, uint64_t period)
{
    register uint64_t a0 asm("a0") = delay;
    register uint64_t a1 asm("a1") = period;
    asm volatile(".insn r 0x7B, 0x0, 0x42, x0, %0, %1" ::"r"(a0), "r"(a1));
}

// ---------------------------------------------------------
// 2. POST-PROCESSING ON THE CPU
// ---------------------------------------------------------
// Requant: y = clamp((acc * mult + 2^(shift-1)) >> shift, -128, 127)
static int8_t requant(int32_t acc, int32_t mult, int shift)
{
    int64_t v = (int64_t)acc * mult + ((int64_t)1 << (shift - 1));
    v >>= shift;
    if (v > 127) v = 127;
    if (v < -128) v = -128;
    return (int8_t)v;
}

// Softmax of one token's outputs, uint8 with the row-max scale:
//   P[n] = floor(255 * exp((y[n] - y_max) / 2^sm_shift) + 0.5)
// The largest entry is 255; the row's real probabilities are P[n] / sum(P).
static void softmax_row(const int8_t *y, uint8_t *p, int n, int sm_shift)
{
    int top = y[0];
    for (int i = 1; i < n; i++)
        if (y[i] > top) top = y[i];

    for (int i = 0; i < n; i++) {
        double d = (double)(y[i] - top) / (double)(1 << sm_shift);  // <= 0, exact
        double e = exp(d);
        p[i] = (uint8_t)floor(255.0 * e + 0.5);
    }
}

// ---------------------------------------------------------
// 3. ACCELERATOR HELPERS
// ---------------------------------------------------------
static void imc_wait(void)
{
    while (reg_read(REG_STATUS) == 1)
        ;
}

// "start" versions only issue the command and return at once: the DIMC works on its own
// while the CPU does something else. imc_wait() must be called before the next command
// (the engine ignores commands while busy) and before reading HW_OUT.
static void imc_start_load_weights(uint64_t addr, int bytes, int cols)
{
    reg_write(REG_WGT, addr);
    reg_write(REG_SIZE, bytes);
    reg_write(REG_ACTIVE_COLS, cols);
    reg_write(REG_BANK, 0);
    reg_write(REG_CMD, CMD_LOAD_WEIGHTS);
}

// CMD=2 on the activations at src (rows bytes): the DMA fetches them itself.
static void imc_start_compute(uint64_t src, int rows, int cols)
{
    reg_write(REG_SRC, src);
    reg_write(REG_DST, HW_OUT_ADDR);
    reg_write(REG_SIZE, rows);
    reg_write(REG_ACTIVE_COLS, cols);
    reg_write(REG_ACTIVE_ROWS, rows);
    reg_write(REG_BANK, 0);
    reg_write(REG_CMD, CMD_COMPUTE);
}

// Blocking versions: start, then wait.
static void imc_load_weights(uint64_t addr, int bytes, int cols)
{
    imc_start_load_weights(addr, bytes, cols);
    imc_wait();
}

static void imc_compute(uint64_t src, int rows, int cols)
{
    imc_start_compute(src, rows, cols);
    imc_wait();
}

// ---------------------------------------------------------
// 4. MAIN
// ---------------------------------------------------------
static int8_t Y[GS_TOKENS * GS_N1];
static uint8_t P[GS_TOKENS * GS_N1];

int main(void)
{
    volatile uint8_t *wgt1 = (volatile uint8_t *)(uintptr_t)WGT1_ADDR;
    volatile int8_t *x_dma = (volatile int8_t *)(uintptr_t)X_ADDR;
    volatile int32_t *hw_out = (volatile int32_t *)(uintptr_t)HW_OUT_ADDR;

    // Offline (outside the measured region): put W1 and X in the DMA-visible region,
    // as if they were already in memory on a real system.
    for (int i = 0; i < GS_W1_PACKED_BYTES; i++) wgt1[i] = gs_W1_packed[i];
    for (int i = 0; i < GS_TOKENS * GS_K1; i++) x_dma[i] = gs_X[i];

    m5_reset_stats(0, 0);

    // Y[t][tile*16 + n] and P[t][tile*16 + n]: tile t's 16 outputs of token t
#define Y_AT(t, tile) (&Y[(t) * GS_N1 + (tile) * GS_TILE_COLS])
#define P_AT(t, tile) (&P[(t) * GS_N1 + (tile) * GS_TILE_COLS])
    // Software pipeline, two stages:
    //   stage A (DIMC): compute token t of the current tile
    //   stage B (CPU):  softmax of the PREVIOUS finished token (one step behind)
    // Each step: start A, do B, wait for A, requant A's result -> it becomes the next B.
    // Across a tile boundary, the last token of a tile is softmaxed while the next tile loads.
    int pend_t = -1, pend_tile = -1;   // finished token waiting for its softmax (-1 = none)

    for (int tile = 0; tile < GS_NTILES; tile++) {
        // Load this tile's weights; meanwhile softmax the previous tile's last token.
        imc_start_load_weights(WGT1_ADDR + (uint64_t)tile * GS_TILE_BYTES, GS_TILE_BYTES, GS_TILE_COLS);
        if (pend_t >= 0) {
            softmax_row(Y_AT(pend_t, pend_tile), P_AT(pend_t, pend_tile), GS_TILE_COLS, GS_SM_SHIFT);
            pend_t = -1;
        }
        imc_wait();

        for (int t = 0; t < GS_TOKENS; t++) {
            imc_start_compute(X_ADDR + (uint64_t)t * GS_K1, GS_K1, GS_TILE_COLS);  // A: DIMC on token t
            if (pend_t >= 0)                                                         // B: CPU on token t-1
                softmax_row(Y_AT(pend_t, pend_tile), P_AT(pend_t, pend_tile), GS_TILE_COLS, GS_SM_SHIFT);
            imc_wait();                                   // token t's results are in HW_OUT
            for (int n = 0; n < GS_TILE_COLS; n++)        // read HW_OUT before the next command overwrites it
                Y_AT(t, tile)[n] = requant(hw_out[n], GS_REQ_MULT, GS_REQ_SHIFT);
            pend_t = t;                                   // token t is now waiting for its softmax
            pend_tile = tile;
        }
        m5_dump_reset_stats(0, 0);                        // one stats block per tile
    }

    // Drain the pipeline: the very last token has no DIMC work left to hide behind.
    softmax_row(Y_AT(pend_t, pend_tile), P_AT(pend_t, pend_tile), GS_TILE_COLS, GS_SM_SHIFT);
    m5_dump_stats(0, 0);

    // Results of each tile: mismatches vs golden, and token 0's 16 outputs
    for (int tile = 0; tile < GS_NTILES; tile++) {
        int err = 0;
        for (int t = 0; t < GS_TOKENS; t++)
            for (int n = 0; n < GS_TILE_COLS; n++) {
                int i = t * GS_N1 + tile * GS_TILE_COLS + n;
                err += (Y[i] != gs_Y_golden[i]);
            }
        printf("tile %d (outputs %d-%d): %d / %d mismatches; token 0: [", tile,
               tile * GS_TILE_COLS, tile * GS_TILE_COLS + GS_TILE_COLS - 1, err, GS_TOKENS * GS_TILE_COLS);
        for (int n = 0; n < GS_TILE_COLS; n++)
            printf("%d%s", Y[tile * GS_TILE_COLS + n], n + 1 < GS_TILE_COLS ? " " : "]\n");
    }

    // Check Y (GEMM + requant) and P (softmax)
    int y_err = 0, p_err = 0, p_maxdiff = 0;
    for (int i = 0; i < GS_TOKENS * GS_N1; i++) {
        y_err += (Y[i] != gs_Y_golden[i]);
        int d = (int)P[i] - (int)gs_P_golden[i];
        if (d < 0) d = -d;
        if (d) {
            if (p_err < 5)
                printf("  P mismatch at [token %d][out %d]: got %d, golden %d\n",
                       i / GS_N1, i % GS_N1, P[i], gs_P_golden[i]);
            p_err++;
        }
        if (d > p_maxdiff) p_maxdiff = d;
    }
    printf("Y: %d / %d mismatches\n", y_err, GS_TOKENS * GS_N1);
    printf("P: %d / %d mismatches (max |diff| = %d)\n", p_err, GS_TOKENS * GS_N1, p_maxdiff);
    printf("token 0: Y = [");
    for (int n = 0; n < GS_N1; n++) printf("%d%s", Y[n], n + 1 < GS_N1 ? " " : "]\n");
    printf("token 0: P = [");
    for (int n = 0; n < GS_N1; n++) printf("%d%s", P[n], n + 1 < GS_N1 ? " " : "]\n");

    int fail = y_err || p_err;
    printf("%s\n", fail ? "FAIL" : "PASS");
    return fail;
}
