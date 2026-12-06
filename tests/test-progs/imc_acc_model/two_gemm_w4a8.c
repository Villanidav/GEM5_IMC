/*
 * two_gemm_w4a8.c: two chained W4A8 GEMMs on the DIMC, based on cnn_layer-o2.c.
 *
 *   GEMM1:  Y = requant1(X @ W1)   X 50x144 int8, W1 144x16 int4   ACTIVE_ROWS = 144
 *   GEMM2:  Z = requant2(Y @ W2)   Y 50x16  int8, W2 16x16  int4   ACTIVE_ROWS = 16
 *
 * The DIMC does the MACs (one CMD=2 per token); the CPU does the requantization in C.
 * Z is compared with the golden result from gen_two_gemm.py -> PASS / FAIL.
 *
 * Hardware config 0 (the gem5 config must match):
 *   di=144, do_dim=16, num_macros=1, m_batches=1,
 *   bw=4, bi=8, weight_signed=True, input_signed=True
 *
 * Build (from this folder, after running gen_two_gemm.py):
 *   riscv64-linux-gnu-gcc -static -O2 -o two_gemm_w4a8 two_gemm_w4a8.c
 */
#include <stdint.h>
#include <stdio.h>

#include "two_gemm_data/two_gemm_data.h"

// ---------------------------------------------------------
// 1. HARDWARE DEFINITIONS (as in cnn_layer-o2.c)
// ---------------------------------------------------------
#define IMC_BASE 0x30000000
#define DMA_BASE 0x10000000  // shared region, mapped 1:1 by the config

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

#define HW_MAX_ROWS 144  // di * m_batches
#define HW_MAX_COLS 16   // do_dim * num_macros

_Static_assert(TG_K1 <= HW_MAX_ROWS && TG_K2 <= HW_MAX_ROWS, "GEMM depth exceeds the macro rows");
_Static_assert(TG_N1 <= HW_MAX_COLS && TG_N2 <= HW_MAX_COLS, "GEMM width exceeds the macro columns");
_Static_assert(TG_K2 == TG_N1, "GEMM2 must consume the outputs of GEMM1");

// DMA-visible buffers. They sit above DMA_BASE + 0x20000, i.e. outside the L1D range
// (cpu_dcache.addr_ranges ends at 0x10020000), so CPU stores reach memory directly and
// the DMA reads/writes are seen by the CPU without stale cache lines (same layout idea as
// cnn_layer-o2.c).
#define WGT1_ADDR   (DMA_BASE + 0x20000)  // 1152 B: W1 packed
#define WGT2_ADDR   (DMA_BASE + 0x21000)  //  128 B: W2 packed
#define HW_IN_ADDR  (DMA_BASE + 0x40000)  //  <=144 B: one token's activations
#define HW_OUT_ADDR (DMA_BASE + 0x40200)  //   64 B: 16 int32 accumulators

static void reg_write(int offset, uint64_t val)
{
    *(volatile uint64_t *)(uintptr_t)(IMC_BASE + offset) = val;
}

static uint64_t reg_read(int offset)
{
    return *(volatile uint64_t *)(uintptr_t)(IMC_BASE + offset);
}

// =========================================================
// GEM5 MAGIC OPS (as in cnn_layer-o2.c: opcode 0x7B, 0x40 reset, 0x41 dump)
// =========================================================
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

// ---------------------------------------------------------
// 2. REQUANTIZATION (same formula as gen_two_gemm.py)
//    y = clamp((acc * mult + 2^(shift-1)) >> shift, -128, 127)
//    64-bit product; >> on a negative int64 is an arithmetic shift with GCC.
// ---------------------------------------------------------
static int8_t requant(int32_t acc, int32_t mult, int shift)
{
    int64_t v = (int64_t)acc * mult + ((int64_t)1 << (shift - 1));
    v >>= shift;
    if (v > 127) v = 127;
    if (v < -128) v = -128;
    return (int8_t)v;
}

// ---------------------------------------------------------
// 3. ACCELERATOR HELPERS
// ---------------------------------------------------------
static void imc_wait(void)
{
    while (reg_read(REG_STATUS) == 1)
        ;
}

// CMD=1: DMA the packed weights into bank 0. size = cols * rows/2 bytes (4-bit).
static void imc_load_weights(uint64_t addr, int bytes, int cols)
{
    reg_write(REG_WGT, addr);
    reg_write(REG_SIZE, bytes);
    reg_write(REG_ACTIVE_COLS, cols);
    reg_write(REG_BANK, 0);
    reg_write(REG_CMD, CMD_LOAD_WEIGHTS);
    imc_wait();
}

// CMD=2: DMA one token's int8 activations (rows bytes) from HW_IN, compute, DMA the
// 16 int32 results to HW_OUT.
static void imc_compute(int rows, int cols)
{
    reg_write(REG_SRC, HW_IN_ADDR);
    reg_write(REG_DST, HW_OUT_ADDR);
    reg_write(REG_SIZE, rows);
    reg_write(REG_ACTIVE_COLS, cols);
    reg_write(REG_ACTIVE_ROWS, rows);
    reg_write(REG_BANK, 0);
    reg_write(REG_CMD, CMD_COMPUTE);
    imc_wait();
}

// One GEMM on the loaded weights, token by token, requantized into out[token][cols].
static void gemm_layer(const int8_t *in, int rows, int8_t *out, int cols, int32_t mult, int shift)
{
    volatile int8_t *hw_in = (volatile int8_t *)(uintptr_t)HW_IN_ADDR;
    volatile int32_t *hw_out = (volatile int32_t *)(uintptr_t)HW_OUT_ADDR;

    for (int t = 0; t < TG_TOKENS; t++) {
        for (int k = 0; k < rows; k++)
            hw_in[k] = in[t * rows + k];
        imc_compute(rows, cols);
        for (int n = 0; n < cols; n++)
            out[t * cols + n] = requant(hw_out[n], mult, shift);
    }
}

static int compare(const char *name, const int8_t *got, const int8_t *golden, int n_tok, int n_out)
{
    int errors = 0;
    for (int t = 0; t < n_tok; t++)
        for (int n = 0; n < n_out; n++) {
            int i = t * n_out + n;
            if (got[i] != golden[i]) {
                if (errors < 5)
                    printf("  %s mismatch at [token %d][out %d]: got %d, golden %d\n",
                           name, t, n, got[i], golden[i]);
                errors++;
            }
        }
    printf("%s: %d / %d mismatches\n", name, errors, n_tok * n_out);
    return errors;
}

// ---------------------------------------------------------
// 4. MAIN
// ---------------------------------------------------------
static int8_t Y[TG_TOKENS * TG_N1];
static int8_t Z[TG_TOKENS * TG_N2];

int main(void)
{
    // Offline: place the packed weights where the DMA will read them.
    volatile uint8_t *wgt1 = (volatile uint8_t *)(uintptr_t)WGT1_ADDR;
    volatile uint8_t *wgt2 = (volatile uint8_t *)(uintptr_t)WGT2_ADDR;
    for (int i = 0; i < TG_W1_PACKED_BYTES; i++) wgt1[i] = tg_W1_packed[i];
    for (int i = 0; i < TG_W2_PACKED_BYTES; i++) wgt2[i] = tg_W2_packed[i];

    m5_reset_stats(0, 0);

    // GEMM1: 144 x 16, all rows active
    imc_load_weights(WGT1_ADDR, TG_W1_PACKED_BYTES, TG_N1);
    gemm_layer(tg_X, TG_K1, Y, TG_N1, TG_REQ1_MULT, TG_REQ1_SHIFT);

    // GEMM2: 16 x 16, only 16 of the 144 rows active
    imc_load_weights(WGT2_ADDR, TG_W2_PACKED_BYTES, TG_N2);
    gemm_layer(Y, TG_K2, Z, TG_N2, TG_REQ2_MULT, TG_REQ2_SHIFT);

    m5_dump_stats(0, 0);

    // Y is checked too: it tells whether a failure starts in GEMM1 or in GEMM2.
    compare("Y", Y, tg_Y_golden, TG_TOKENS, TG_N1);
    int z_errors = compare("Z", Z, tg_Z_golden, TG_TOKENS, TG_N2);
    printf("%s\n", z_errors ? "FAIL" : "PASS");
    return z_errors != 0;
}
