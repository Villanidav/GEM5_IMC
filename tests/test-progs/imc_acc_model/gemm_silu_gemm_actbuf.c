/*
 * gemm_silu_gemm_actbuf.c: GEMM1 -> requant + SiLU -> GEMM2 -> requant, with an activation
 * buffer inside the IMC subsystem (IMC_DMA_Engine act_buf, 16 KiB by default).
 * Same data and golden as gemm_silu_gemm_chain.c (gemm_silu_gemm_data/).
 *
 *   X: loaded ONCE from memory into the buffer (CMD 4 ACT_LOAD, one DMA burst),
 *      then read locally by every tile (CMD 3 with SRC_IN_ACTBUF = 1)
 *   GEMM1: IMC -> PPU directly (PPU_DIRECT), PPU writes Y into the buffer (OUT_TO_ACTBUF = 1)
 *   GEMM2: IMC reads Y from the buffer, IMC -> PPU directly, PPU writes Z to memory (DMA)
 *   Check only (after the measured region): Y copied out with CMD 5 ACT_STORE.
 *
 * Config: configs/imc_acc_model/system_validation_mori.py --ppu   (sets system.imc.ppu)
 * Build (from this folder):
 *   riscv64-linux-gnu-gcc -static -O2 -o gemm_silu_gemm_actbuf gemm_silu_gemm_actbuf.c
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
#define REG_SRC           0x00
#define REG_DST           0x08
#define REG_WGT           0x10
#define REG_SIZE          0x18
#define REG_CMD           0x20
#define REG_STATUS        0x28
#define REG_BANK          0x30
#define REG_ACTIVE_COLS   0x38
#define REG_ACTIVE_ROWS   0x40
#define REG_N_TOKENS      0x48
#define REG_SRC_STRIDE    0x50
#define REG_DST_STRIDE    0x58
#define REG_PPU_DIRECT    0x60
#define REG_ACT_OFFSET    0x68
#define REG_SRC_IN_ACTBUF 0x70
#define CMD_LOAD_WEIGHTS 1
#define CMD_RUN_TOKENS   3
#define CMD_ACT_LOAD     4
#define CMD_ACT_STORE    5

// PPU registers (PPUStub)
#define PPU_DST           0x08
#define PPU_N             0x10
#define PPU_MODE          0x18
#define PPU_MULT          0x20
#define PPU_SHIFT         0x28
#define PPU_STATUS        0x38
#define PPU_OUT_STRIDE    0x40
#define PPU_CHAIN         0x48
#define PPU_OUT_TO_ACTBUF 0x50
#define PPU_MODE_REQUANT      0
#define PPU_MODE_REQUANT_SILU 1

#define HW_MAX_ROWS 144
#define HW_MAX_COLS 16
_Static_assert(GG_K1 <= HW_MAX_ROWS && GG_K2 <= HW_MAX_ROWS, "GEMM depth exceeds the macro rows");
_Static_assert(GG_TILE_COLS == HW_MAX_COLS && GG_N2 == HW_MAX_COLS, "tile width must equal the macro columns");
_Static_assert(GG_N1 == GG_NTILES1 * GG_TILE_COLS, "N1 must be a whole number of tiles");

// Memory (DMA-visible, 1:1-mapped, outside the L1D range)
#define WGT1_ADDR (DMA_BASE + 0x20000)  // 2304 B: W1 packed, tile t at + t*1152
#define WGT2_ADDR (DMA_BASE + 0x21000)  //  256 B: W2 packed
#define X_ADDR    (DMA_BASE + 0x30000)  // 7200 B: X, loaded once into the buffer
#define Y_ADDR    (DMA_BASE + 0x32000)  // 1600 B: Y copy-out for the check only (CMD 5)
#define Z_ADDR    (DMA_BASE + 0x34000)  //  800 B: Z, written by the PPU
_Static_assert(GG_W1_PACKED_BYTES <= 0x1000, "W1 overlaps W2");

// Activation buffer layout (offsets inside the IMC's 16 KiB act_buf)
#define ACT_BUF_SIZE 0x4000
#define X_OFF 0x0000                    // 7200 B: X[t] at + t*144
#define Y_OFF 0x2000                    // 1600 B: Y[t] at + t*32
_Static_assert(GG_TOKENS * GG_K1 <= Y_OFF, "X overlaps Y in the activation buffer");
_Static_assert(Y_OFF + GG_TOKENS * GG_N1 <= ACT_BUF_SIZE, "Y does not fit in the activation buffer");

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

// CMD 4: memory -> activation buffer (one DMA burst)
static void imc_act_load(uint64_t mem_src, uint64_t buf_off, int bytes)
{
    reg_write(IMC_BASE, REG_SRC, mem_src);
    reg_write(IMC_BASE, REG_ACT_OFFSET, buf_off);
    reg_write(IMC_BASE, REG_SIZE, bytes);
    reg_write(IMC_BASE, REG_CMD, CMD_ACT_LOAD);
    imc_wait();
}

// CMD 5: activation buffer -> memory (one DMA burst)
static void imc_act_store(uint64_t buf_off, uint64_t mem_dst, int bytes)
{
    reg_write(IMC_BASE, REG_ACT_OFFSET, buf_off);
    reg_write(IMC_BASE, REG_DST, mem_dst);
    reg_write(IMC_BASE, REG_SIZE, bytes);
    reg_write(IMC_BASE, REG_CMD, CMD_ACT_STORE);
    imc_wait();
}

// PPU chained mode: output of token t to out + t*out_stride, in memory (to_actbuf = 0)
// or in the IMC's activation buffer (to_actbuf = 1, out = buffer offset).
// Call only when the PPU is idle (it reads N/MODE/MULT/SHIFT while working).
static void ppu_chain(uint64_t out, uint64_t out_stride, int to_actbuf,
                      int n, int mode, int64_t mult, int shift)
{
    reg_write(PPU_BASE, PPU_N, n);
    reg_write(PPU_BASE, PPU_MODE, mode);
    reg_write(PPU_BASE, PPU_MULT, (uint64_t)mult);
    reg_write(PPU_BASE, PPU_SHIFT, shift);
    reg_write(PPU_BASE, PPU_DST, out);
    reg_write(PPU_BASE, PPU_OUT_STRIDE, out_stride);
    reg_write(PPU_BASE, PPU_OUT_TO_ACTBUF, to_actbuf);
    reg_write(PPU_BASE, PPU_CHAIN, 1);
}

// IMC CMD 3 from the activation buffer: n_tokens tokens of `rows` bytes at buffer offset
// buf_src (stride src_stride), int32 results handed directly to the PPU (PPU_DIRECT).
// REG_SIZE is shared with the other commands: set here.
static void imc_run_tokens_actbuf(uint64_t buf_src, uint64_t src_stride, int n_tokens, int rows, int cols)
{
    reg_write(IMC_BASE, REG_SIZE, rows);
    reg_write(IMC_BASE, REG_ACTIVE_COLS, cols);
    reg_write(IMC_BASE, REG_ACTIVE_ROWS, rows);
    reg_write(IMC_BASE, REG_BANK, 0);
    reg_write(IMC_BASE, REG_SRC, buf_src);
    reg_write(IMC_BASE, REG_SRC_STRIDE, src_stride);
    reg_write(IMC_BASE, REG_SRC_IN_ACTBUF, 1);
    reg_write(IMC_BASE, REG_PPU_DIRECT, 1);
    reg_write(IMC_BASE, REG_N_TOKENS, n_tokens);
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

    // Offline (outside the measured region): weights and X in memory.
    for (int i = 0; i < GG_W1_PACKED_BYTES; i++) wgt1[i] = gg_W1_packed[i];
    for (int i = 0; i < GG_W2_PACKED_BYTES; i++) wgt2[i] = gg_W2_packed[i];
    for (int i = 0; i < GG_TOKENS * GG_K1; i++) x_dma[i] = gg_X[i];

    m5_reset_stats(0, 0);

    // X into the activation buffer once (counted in the tile 0 block)
    imc_act_load(X_ADDR, X_OFF, GG_TOKENS * GG_K1);

    // --- GEMM1 -> PPU (requant + SiLU) -> Y in the activation buffer -------------------------
    for (int tile = 0; tile < GG_NTILES1; tile++) {
        imc_load_weights(WGT1_ADDR + (uint64_t)tile * GG_TILE1_BYTES, GG_TILE1_BYTES, GG_TILE_COLS);
        ppu_wait();                                    // previous tile's last PPU job done
        ppu_chain(Y_OFF + tile * GG_TILE_COLS, GG_N1, 1, // Y[t][tile*16 + n], in the buffer
                  GG_TILE_COLS, PPU_MODE_REQUANT_SILU, GG_REQ1_MULT, GG_REQ1_SHIFT);
        imc_run_tokens_actbuf(X_OFF, GG_K1, GG_TOKENS, GG_K1, GG_TILE_COLS);
        imc_wait();                                    // all 50 tokens computed
        m5_dump_reset_stats(0, 0);                     // one stats block per tile
    }

    // Drain: GEMM2 reads Y, so the last PPU job must be finished.
    ppu_wait();
    m5_dump_reset_stats(0, 0);

    // --- GEMM2: Y from the buffer -> PPU (requant) -> Z in memory, ACTIVE_ROWS = 32 ----------
    imc_load_weights(WGT2_ADDR, GG_W2_PACKED_BYTES, GG_N2);
    ppu_chain(Z_ADDR, GG_N2, 0, GG_N2, PPU_MODE_REQUANT, GG_REQ2_MULT, GG_REQ2_SHIFT);  // PPU idle
    imc_run_tokens_actbuf(Y_OFF, GG_K2, GG_TOKENS, GG_K2, GG_N2);
    imc_wait();
    ppu_wait();
    m5_dump_stats(0, 0);

    // --- Check (outside the measured region): copy Y out of the buffer, then compare ------------
    imc_act_store(Y_OFF, Y_ADDR, GG_TOKENS * GG_N1);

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
