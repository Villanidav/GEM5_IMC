/*
 * gemm_silu_gemm_w4a8.c: GEMM1 (DIMC) -> integer SiLU (CPU) -> GEMM2 (DIMC), W4A8.
 * Based on gemm_softmax_w4a8.c: same software pipeline, softmax replaced by SiLU.
 *
 *   GEMM1:  A = requant1(X @ W1)   X 50x144 int8, W1 144x32 int4 -> 2 tiles of 16 outputs
 *   SiLU:   Y = silu_i8(A)          element-wise, in place, 256-entry int8 table
 *           pipeline: while the DIMC computes token t, the CPU applies SiLU to token t-1;
 *           across tiles, while the next tile's weights load; drain after the tile loop.
 *   GEMM2:  Z = requant2(Y @ W2)   Y 50x32 int8 (read by the DMA), W2 32x16 int4, ACTIVE_ROWS = 32
 *
 * Z is compared with the golden result from gen_gemm_silu_gemm.py -> PASS / FAIL.
 *
 * Hardware config 0 (configs/imc_acc_model/system_validation_w4a8.py):
 *   di=144, do_dim=16, num_macros=1, m_batches=1, bw=4, bi=8, weight_signed, input_signed
 *
 * Build (from this folder, after running gen_gemm_silu_gemm.py):
 *   riscv64-linux-gnu-gcc -static -O2 -o gemm_silu_gemm_w4a8 gemm_silu_gemm_w4a8.c
 */
#include <stdint.h>
#include <stdio.h>

#include "gemm_silu_gemm_data/gemm_silu_gemm_data.h"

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
_Static_assert(GG_K1 <= HW_MAX_ROWS && GG_K2 <= HW_MAX_ROWS, "GEMM depth exceeds the macro rows");
_Static_assert(GG_TILE_COLS == HW_MAX_COLS && GG_N2 == HW_MAX_COLS, "tile width must equal the macro columns");
_Static_assert(GG_N1 == GG_NTILES1 * GG_TILE_COLS, "N1 must be a whole number of tiles");

// DMA-visible buffers: in the region the config maps 1:1 (virtual = physical) at DMA_BASE,
// and above 0x10020000, i.e. outside the L1D range (no stale cache lines for the DMA).
#define WGT1_ADDR   (DMA_BASE + 0x20000)  // 2304 B: W1 packed, tile t at WGT1_ADDR + t*1152
#define WGT2_ADDR   (DMA_BASE + 0x21000)  //  256 B: W2 packed
#define X_ADDR      (DMA_BASE + 0x30000)  // 7200 B: X[t] at X_ADDR + t*144
#define Y_ADDR      (DMA_BASE + 0x32000)  // 1600 B: Y[t] at Y_ADDR + t*32 (GEMM2's input)
#define HW_OUT_ADDR (DMA_BASE + 0x40200)  //   64 B: 16 int32 accumulators
_Static_assert(GG_W1_PACKED_BYTES <= 0x1000, "W1 overlaps W2");
_Static_assert(GG_TOKENS * GG_K1 <= 0x2000, "X overlaps Y");
_Static_assert(GG_TOKENS * GG_N1 <= 0xE200, "Y overlaps HW_OUT");

static void reg_write(int offset, uint64_t val)
{
    *(volatile uint64_t *)(uintptr_t)(IMC_BASE + offset) = val;
}

static uint64_t reg_read(int offset)
{
    return *(volatile uint64_t *)(uintptr_t)(IMC_BASE + offset);
}

// gem5 m5ops (opcode 0x7B): 0x40 reset, 0x41 dump, 0x42 dump+reset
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

// Integer SiLU, element-wise and in place: y = lut[y + 128]
static void silu_inplace(volatile int8_t *y, int n)
{
    for (int i = 0; i < n; i++)
        y[i] = gg_silu_lut[y[i] + 128];
}

// ---------------------------------------------------------
// 3. ACCELERATOR HELPERS
// ---------------------------------------------------------
static void imc_wait(void)
{
    while (reg_read(REG_STATUS) == 1)
        ;
}

// "start" versions issue the command and return at once; imc_wait() before the next
// command (the engine ignores commands while busy) and before reading HW_OUT.
static void imc_start_load_weights(uint64_t addr, int bytes, int cols)
{
    reg_write(REG_WGT, addr);
    reg_write(REG_SIZE, bytes);
    reg_write(REG_ACTIVE_COLS, cols);
    reg_write(REG_BANK, 0);
    reg_write(REG_CMD, CMD_LOAD_WEIGHTS);
}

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
static int8_t Z[GG_TOKENS * GG_N2];

int main(void)
{
    volatile uint8_t *wgt1 = (volatile uint8_t *)(uintptr_t)WGT1_ADDR;
    volatile uint8_t *wgt2 = (volatile uint8_t *)(uintptr_t)WGT2_ADDR;
    volatile int8_t *x_dma = (volatile int8_t *)(uintptr_t)X_ADDR;
    volatile int8_t *y_dma = (volatile int8_t *)(uintptr_t)Y_ADDR;
    volatile int32_t *hw_out = (volatile int32_t *)(uintptr_t)HW_OUT_ADDR;

    // Offline (outside the measured region): weights and X in the DMA-visible region.
    for (int i = 0; i < GG_W1_PACKED_BYTES; i++) wgt1[i] = gg_W1_packed[i];
    for (int i = 0; i < GG_W2_PACKED_BYTES; i++) wgt2[i] = gg_W2_packed[i];
    for (int i = 0; i < GG_TOKENS * GG_K1; i++) x_dma[i] = gg_X[i];

    m5_reset_stats(0, 0);

    // Y[t][tile*16 + n]: tile `tile`'s 16 outputs of token t, in the DMA-visible region
#define Y_AT(t, tile) (&y_dma[(t) * GG_N1 + (tile) * GG_TILE_COLS])

    // --- GEMM1 + SiLU, software pipeline ---------------------------------------------------
    //   stage A (DIMC): compute token t of the current tile, requant into Y
    //   stage B (CPU):  SiLU of the previous finished token (one step behind)
    int pend_t = -1, pend_tile = -1;   // finished token waiting for its SiLU (-1 = none)

    for (int tile = 0; tile < GG_NTILES1; tile++) {
        // Load this tile's weights; meanwhile SiLU the previous tile's last token.
        imc_start_load_weights(WGT1_ADDR + (uint64_t)tile * GG_TILE1_BYTES, GG_TILE1_BYTES, GG_TILE_COLS);
        if (pend_t >= 0) {
            silu_inplace(Y_AT(pend_t, pend_tile), GG_TILE_COLS);
            pend_t = -1;
        }
        imc_wait();

        for (int t = 0; t < GG_TOKENS; t++) {
            imc_start_compute(X_ADDR + (uint64_t)t * GG_K1, GG_K1, GG_TILE_COLS);  // A: DIMC on token t
            if (pend_t >= 0)                                                         // B: CPU on token t-1
                silu_inplace(Y_AT(pend_t, pend_tile), GG_TILE_COLS);
            imc_wait();                                   // token t's results are in HW_OUT
            for (int n = 0; n < GG_TILE_COLS; n++)        // read HW_OUT before the next command overwrites it
                Y_AT(t, tile)[n] = requant(hw_out[n], GG_REQ1_MULT, GG_REQ1_SHIFT);
            pend_t = t;                                   // token t is now waiting for its SiLU
            pend_tile = tile;
        }
        m5_dump_reset_stats(0, 0);                        // one stats block per tile
    }

    // Drain the pipeline: the last token has no DIMC work left to hide behind.
    silu_inplace(Y_AT(pend_t, pend_tile), GG_TILE_COLS);
    m5_dump_reset_stats(0, 0);

    // --- GEMM2: Z = requant2(Y @ W2), the DMA reads Y[t] directly, ACTIVE_ROWS = 32 ---------
    imc_load_weights(WGT2_ADDR, GG_W2_PACKED_BYTES, GG_N2);
    for (int t = 0; t < GG_TOKENS; t++) {
        imc_compute(Y_ADDR + (uint64_t)t * GG_K2, GG_K2, GG_N2);
        for (int n = 0; n < GG_N2; n++)
            Z[t * GG_N2 + n] = requant(hw_out[n], GG_REQ2_MULT, GG_REQ2_SHIFT);
    }
    m5_dump_stats(0, 0);

    // --- Check: Y (diagnostic: GEMM1 + SiLU) and Z ------------------------------------------
    int y_err = 0, z_err = 0;
    for (int i = 0; i < GG_TOKENS * GG_N1; i++)
        y_err += (y_dma[i] != gg_Y_golden[i]);
    for (int i = 0; i < GG_TOKENS * GG_N2; i++) {
        if (Z[i] != gg_Z_golden[i]) {
            if (z_err < 5)
                printf("  Z mismatch at [token %d][out %d]: got %d, golden %d\n",
                       i / GG_N2, i % GG_N2, Z[i], gg_Z_golden[i]);
            z_err++;
        }
    }
    printf("Y: %d / %d mismatches\n", y_err, GG_TOKENS * GG_N1);
    printf("Z: %d / %d mismatches\n", z_err, GG_TOKENS * GG_N2);
    printf("%s\n", z_err ? "FAIL" : "PASS");
    return z_err != 0;
}
