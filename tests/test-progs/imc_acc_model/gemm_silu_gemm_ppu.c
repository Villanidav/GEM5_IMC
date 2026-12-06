/*
 * gemm_silu_gemm_ppu.c: GEMM1 (DIMC) -> requant + SiLU (PPU stub) -> GEMM2 (DIMC) -> requant (PPU).
 * Same data and golden as gemm_silu_gemm_w4a8.c (gemm_silu_gemm_data/), but the CPU only issues
 * commands and polls: it never touches the accumulators, Y or Z during the measured region.
 *
 * Per token:  DIMC compute(t) -> ACC[t] (int32, SRAM)  ->  wait DIMC  ->  wait PPU(t-1)
 *             -> start PPU(t): ACC[t] -> Y[t] (MODE 1) or Z[t] (MODE 0)
 * Each token has its own ACC slot, so the PPU on token t can overlap the DIMC on token t+1.
 *
 * Config: configs/imc_acc_model/system_validation_mori.py --ppu
 * Build (from this folder):
 *   riscv64-linux-gnu-gcc -static -O2 -o gemm_silu_gemm_ppu gemm_silu_gemm_ppu.c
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
#define CMD_LOAD_WEIGHTS 1
#define CMD_COMPUTE      2

// PPU registers (PPUStub)
#define PPU_SRC    0x00
#define PPU_DST    0x08
#define PPU_N      0x10
#define PPU_MODE   0x18
#define PPU_MULT   0x20
#define PPU_SHIFT  0x28
#define PPU_CMD    0x30
#define PPU_STATUS 0x38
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
// 2. DEVICE HELPERS (the CPU only writes registers and polls)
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

// Registers keep their value between commands, so the ones that are constant within a tile
// are written once per tile ("set") and only SRC, DST, CMD per token ("go").
//
// IMC: REG_SIZE is shared with the weight load, so call imc_set_compute_shape() AFTER
//      imc_load_weights(), once per tile.
static void imc_set_compute_shape(int rows, int cols)
{
    reg_write(IMC_BASE, REG_SIZE, rows);          // activation bytes per token
    reg_write(IMC_BASE, REG_ACTIVE_COLS, cols);
    reg_write(IMC_BASE, REG_ACTIVE_ROWS, rows);
    reg_write(IMC_BASE, REG_BANK, 0);
}

// DIMC compute on the current shape: activations at src -> int32 at dst (3 MMIO writes)
static void imc_compute(uint64_t src, uint64_t dst)
{
    reg_write(IMC_BASE, REG_SRC, src);
    reg_write(IMC_BASE, REG_DST, dst);
    reg_write(IMC_BASE, REG_CMD, CMD_COMPUTE);
    imc_wait();
}

// PPU: the stub reads N/MODE/MULT/SHIFT while a command is in flight, so call
//      ppu_set_mode() only when the PPU is idle (after ppu_wait()).
static void ppu_set_mode(int n, int mode, int64_t mult, int shift)
{
    reg_write(PPU_BASE, PPU_N, n);
    reg_write(PPU_BASE, PPU_MODE, mode);
    reg_write(PPU_BASE, PPU_MULT, (uint64_t)mult);
    reg_write(PPU_BASE, PPU_SHIFT, shift);
}

// PPU start (non-blocking) on the current mode: int32 at src -> int8 at dst (3 MMIO writes)
static void ppu_start(uint64_t src, uint64_t dst)
{
    reg_write(PPU_BASE, PPU_SRC, src);
    reg_write(PPU_BASE, PPU_DST, dst);
    reg_write(PPU_BASE, PPU_CMD, 1);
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

    // --- GEMM1 -> PPU (requant + SiLU) -> Y, tile by tile ----------------------------------
    for (int tile = 0; tile < GG_NTILES1; tile++) {
        imc_load_weights(WGT1_ADDR + (uint64_t)tile * GG_TILE1_BYTES, GG_TILE1_BYTES, GG_TILE_COLS);
        imc_set_compute_shape(GG_K1, GG_TILE_COLS);       // once per tile (after the load)
        ppu_wait();                                        // PPU idle before changing its mode
        ppu_set_mode(GG_TILE_COLS, PPU_MODE_REQUANT_SILU, GG_REQ1_MULT, GG_REQ1_SHIFT);
        for (int t = 0; t < GG_TOKENS; t++) {
            uint64_t acc = ACC1_ADDR + (uint64_t)(tile * GG_TOKENS + t) * ACC_SLOT;
            imc_compute(X_ADDR + (uint64_t)t * GG_K1, acc);
            ppu_wait();                                    // PPU free (token t-1 done)
            ppu_start(acc, Y_ADDR + (uint64_t)t * GG_N1 + tile * GG_TILE_COLS);
        }
        m5_dump_reset_stats(0, 0);                         // one stats block per tile
    }

    // Drain: GEMM2 reads Y, so the last PPU command must be finished.
    ppu_wait();
    m5_dump_reset_stats(0, 0);

    // --- GEMM2 -> PPU (requant) -> Z, ACTIVE_ROWS = 32 ---------------------------------------
    imc_load_weights(WGT2_ADDR, GG_W2_PACKED_BYTES, GG_N2);
    imc_set_compute_shape(GG_K2, GG_N2);                   // ACTIVE_ROWS = 32
    ppu_set_mode(GG_N2, PPU_MODE_REQUANT, GG_REQ2_MULT, GG_REQ2_SHIFT);  // PPU idle (drained)
    for (int t = 0; t < GG_TOKENS; t++) {
        uint64_t acc = ACC2_ADDR + (uint64_t)t * ACC_SLOT;
        imc_compute(Y_ADDR + (uint64_t)t * GG_K2, acc);
        ppu_wait();
        ppu_start(acc, Z_ADDR + (uint64_t)t * GG_N2);
    }
    ppu_wait();
    m5_dump_stats(0, 0);

    // --- Check Y and Z bit-exact (outside the measured region) ------------------------------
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
