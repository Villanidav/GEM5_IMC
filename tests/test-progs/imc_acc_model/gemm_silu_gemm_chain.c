/*
 * gemm_silu_gemm_chain.c: GEMM1 -> requant + SiLU -> GEMM2 -> requant, with the IMC running
 * all tokens of a tile from ONE command (CMD 3) and the PPU chained to it.
 * Same data and golden as gemm_silu_gemm_ppu.c (gemm_silu_gemm_data/).
 *
 * Per tile, the CPU writes the registers once, sends CMD 3, and polls once at the end:
 *   IMC: token t: DMA-read X[t] -> compute -> DMA-write int32 to ACC[t] -> notify PPU(t) -> t+1
 *   PPU: ACC[t] -> requant (+ SiLU) -> int8 to DST + t*OUT_STRIDE, while the IMC computes t+1
 *
 * Config: configs/imc_acc_model/system_validation_mori.py --ppu   (sets system.imc.ppu)
 * Build (from this folder):
 *   riscv64-linux-gnu-gcc -static -O2 -o gemm_silu_gemm_chain gemm_silu_gemm_chain.c
 *   riscv64-linux-gnu-gcc -static -O2 -DPPU_DIRECT=1 -o gemm_silu_gemm_direct gemm_silu_gemm_chain.c
 *   (PPU_DIRECT=1: int32 results go IMC -> PPU directly, not through SRAM)
 */
#include <stdint.h>
#include <stdio.h>

#include "gemm_silu_gemm_data/gemm_silu_gemm_data.h"

// ---------------------------------------------------------
// 1. HARDWARE DEFINITIONS
// ---------------------------------------------------------
#define IMC_BASE 0x30000000
#define PPU_BASE 0x30001000
#define DMA_BASE 0x10000000

// IMC registers (IMC_DMA_Engine)
#define REG_SRC         0x00
#define REG_DST         0x08
#define REG_WGT         0x10
#define REG_SIZE        0x18
#define REG_CMD         0x20
#define REG_STATUS      0x28
#define REG_BANK        0x30
#define REG_ACTIVE_COLS 0x38
#define REG_ACTIVE_ROWS 0x40
#define REG_N_TOKENS    0x48
#define REG_SRC_STRIDE  0x50
#define REG_DST_STRIDE  0x58
#define REG_PPU_DIRECT  0x60
#define CMD_LOAD_WEIGHTS 1
#define CMD_RUN_TOKENS   3

// -DPPU_DIRECT=1: the IMC hands each token's int32 results straight to the PPU (no ACC
// write/read in SRAM). Default 0: through memory (ACC regions), as before.
#ifndef PPU_DIRECT
#define PPU_DIRECT 0
#endif

// PPU registers (PPUStub)
#define PPU_DST        0x08
#define PPU_N          0x10
#define PPU_MODE       0x18
#define PPU_MULT       0x20
#define PPU_SHIFT      0x28
#define PPU_STATUS     0x38
#define PPU_OUT_STRIDE 0x40
#define PPU_CHAIN      0x48
#define PPU_MODE_REQUANT      0
#define PPU_MODE_REQUANT_SILU 1

#define HW_MAX_ROWS 144
#define HW_MAX_COLS 16
_Static_assert(GG_K1 <= HW_MAX_ROWS && GG_K2 <= HW_MAX_ROWS, "GEMM depth exceeds the macro rows");
_Static_assert(GG_TILE_COLS == HW_MAX_COLS && GG_N2 == HW_MAX_COLS, "tile width must equal the macro columns");
_Static_assert(GG_N1 == GG_NTILES1 * GG_TILE_COLS, "N1 must be a whole number of tiles");

// DMA-visible buffers: 1:1-mapped region, above 0x10020000 (outside the L1D range)
#define WGT1_ADDR (DMA_BASE + 0x20000)  // 2304 B: W1 packed, tile t at + t*1152
#define WGT2_ADDR (DMA_BASE + 0x21000)  //  256 B: W2 packed
#define X_ADDR    (DMA_BASE + 0x30000)  // 7200 B: X[t] at + t*144
#define Y_ADDR    (DMA_BASE + 0x32000)  // 1600 B: Y[t] at + t*32   (written by the PPU)
#define Z_ADDR    (DMA_BASE + 0x34000)  //  800 B: Z[t] at + t*16   (written by the PPU)
#define ACC1_ADDR (DMA_BASE + 0x50000)  // 6400 B: GEMM1 int32, slot (tile*50 + t), 64 B each
#define ACC2_ADDR (DMA_BASE + 0x52000)  // 3200 B: GEMM2 int32, slot t, 64 B each
#define ACC_SLOT  (HW_MAX_COLS * 4)
_Static_assert(GG_W1_PACKED_BYTES <= 0x1000, "W1 overlaps W2");
_Static_assert(GG_TOKENS * GG_K1 <= 0x2000, "X overlaps Y");
_Static_assert(GG_TOKENS * GG_N1 <= 0x2000, "Y overlaps Z");
_Static_assert(GG_NTILES1 * GG_TOKENS * ACC_SLOT <= 0x2000, "ACC1 overlaps ACC2");

static void reg_write(uint64_t base, int offset, uint64_t val)
{
    *(volatile uint64_t *)(uintptr_t)(base + offset) = val;
}

static uint64_t reg_read(uint64_t base, int offset)
{
    return *(volatile uint64_t *)(uintptr_t)(base + offset);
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
// 2. DEVICE HELPERS
// ---------------------------------------------------------
static void imc_wait(void)
{
    while (reg_read(IMC_BASE, REG_STATUS) == 1)
        ;
}

static void ppu_wait(void)
{
    while (reg_read(PPU_BASE, PPU_STATUS) & 1)
        ;
}

static void imc_load_weights(uint64_t addr, int bytes, int cols)
{
    reg_write(IMC_BASE, REG_WGT, addr);
    reg_write(IMC_BASE, REG_SIZE, bytes);
    reg_write(IMC_BASE, REG_ACTIVE_COLS, cols);
    reg_write(IMC_BASE, REG_BANK, 0);
    reg_write(IMC_BASE, REG_CMD, CMD_LOAD_WEIGHTS);
    imc_wait();
}

// PPU chained mode: process each token the IMC hands over into out + t*out_stride.
// Call only when the PPU is idle (it reads N/MODE/MULT/SHIFT while working).
static void ppu_chain(uint64_t out, uint64_t out_stride, int n, int mode, int64_t mult, int shift)
{
    reg_write(PPU_BASE, PPU_N, n);
    reg_write(PPU_BASE, PPU_MODE, mode);
    reg_write(PPU_BASE, PPU_MULT, (uint64_t)mult);
    reg_write(PPU_BASE, PPU_SHIFT, shift);
    reg_write(PPU_BASE, PPU_DST, out);
    reg_write(PPU_BASE, PPU_OUT_STRIDE, out_stride);
    reg_write(PPU_BASE, PPU_CHAIN, 1);
}

// IMC CMD 3: n_tokens tokens of `rows` bytes from src (stride src_stride), int32 results to
// dst (stride dst_stride). REG_SIZE is shared with the weight load: set after it.
static void imc_run_tokens(uint64_t src, uint64_t src_stride, uint64_t dst, uint64_t dst_stride,
                           int n_tokens, int rows, int cols)
{
    reg_write(IMC_BASE, REG_SIZE, rows);
    reg_write(IMC_BASE, REG_ACTIVE_COLS, cols);
    reg_write(IMC_BASE, REG_ACTIVE_ROWS, rows);
    reg_write(IMC_BASE, REG_BANK, 0);
    reg_write(IMC_BASE, REG_SRC, src);
    reg_write(IMC_BASE, REG_SRC_STRIDE, src_stride);
    reg_write(IMC_BASE, REG_DST, dst);
    reg_write(IMC_BASE, REG_DST_STRIDE, dst_stride);
    reg_write(IMC_BASE, REG_N_TOKENS, n_tokens);
    reg_write(IMC_BASE, REG_PPU_DIRECT, PPU_DIRECT);   // dst/dst_stride unused when 1
    reg_write(IMC_BASE, REG_CMD, CMD_RUN_TOKENS);
}

// ---------------------------------------------------------
// 3. MAIN
// ---------------------------------------------------------
int main(void)
{
    volatile uint8_t *wgt1 = (volatile uint8_t *)(uintptr_t)WGT1_ADDR;
    volatile uint8_t *wgt2 = (volatile uint8_t *)(uintptr_t)WGT2_ADDR;
    volatile int8_t *x_dma = (volatile int8_t *)(uintptr_t)X_ADDR;
    volatile int8_t *y_dma = (volatile int8_t *)(uintptr_t)Y_ADDR;
    volatile int8_t *z_dma = (volatile int8_t *)(uintptr_t)Z_ADDR;

    // Offline (outside the measured region): weights and X in the DMA-visible region.
    for (int i = 0; i < GG_W1_PACKED_BYTES; i++) wgt1[i] = gg_W1_packed[i];
    for (int i = 0; i < GG_W2_PACKED_BYTES; i++) wgt2[i] = gg_W2_packed[i];
    for (int i = 0; i < GG_TOKENS * GG_K1; i++) x_dma[i] = gg_X[i];

    m5_reset_stats(0, 0);

    // --- GEMM1 -> PPU (requant + SiLU) -> Y: one CMD 3 per tile -------------------------------
    for (int tile = 0; tile < GG_NTILES1; tile++) {
        imc_load_weights(WGT1_ADDR + (uint64_t)tile * GG_TILE1_BYTES, GG_TILE1_BYTES, GG_TILE_COLS);
        ppu_wait();                                    // previous tile's last PPU job done
        ppu_chain(Y_ADDR + tile * GG_TILE_COLS, GG_N1, // Y[t][tile*16 + n]
                  GG_TILE_COLS, PPU_MODE_REQUANT_SILU, GG_REQ1_MULT, GG_REQ1_SHIFT);
        imc_run_tokens(X_ADDR, GG_K1, ACC1_ADDR + (uint64_t)tile * GG_TOKENS * ACC_SLOT, ACC_SLOT,
                       GG_TOKENS, GG_K1, GG_TILE_COLS);
        imc_wait();                                    // all 50 tokens computed
        m5_dump_reset_stats(0, 0);                     // one stats block per tile
    }

    // Drain: GEMM2 reads Y, so the last PPU job must be finished.
    ppu_wait();
    m5_dump_reset_stats(0, 0);

    // --- GEMM2 -> PPU (requant) -> Z: one CMD 3, ACTIVE_ROWS = 32 ------------------------------
    imc_load_weights(WGT2_ADDR, GG_W2_PACKED_BYTES, GG_N2);
    ppu_chain(Z_ADDR, GG_N2, GG_N2, PPU_MODE_REQUANT, GG_REQ2_MULT, GG_REQ2_SHIFT);  // PPU idle
    imc_run_tokens(Y_ADDR, GG_K2, ACC2_ADDR, ACC_SLOT, GG_TOKENS, GG_K2, GG_N2);
    imc_wait();
    ppu_wait();
    m5_dump_stats(0, 0);

    // --- Check Y and Z bit-exact (outside the measured region) ---------------------------------
    int y_err = 0, z_err = 0;
    for (int i = 0; i < GG_TOKENS * GG_N1; i++)
        y_err += (y_dma[i] != gg_Y_golden[i]);
    for (int i = 0; i < GG_TOKENS * GG_N2; i++) {
        if (z_dma[i] != gg_Z_golden[i]) {
            if (z_err < 5)
                printf("  Z mismatch at [token %d][out %d]: got %d, golden %d\n",
                       i / GG_N2, i % GG_N2, z_dma[i], gg_Z_golden[i]);
            z_err++;
        }
    }
    printf("Y: %d / %d mismatches\n", y_err, GG_TOKENS * GG_N1);
    printf("Z: %d / %d mismatches\n", z_err, GG_TOKENS * GG_N2);
    int fail = y_err || z_err;
    printf("%s\n", fail ? "FAIL" : "PASS");
    return fail;
}
