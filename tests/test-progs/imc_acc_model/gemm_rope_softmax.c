/*
 * gemm_rope_softmax.c: GEMM1 -> PPU RoPE -> GEMM2 (8 outputs) -> PPU softmax, W4A8.
 * Based on gemm_silu_gemm_actbuf.c (same activation buffer, chaining and direct IMC -> PPU),
 * with the PPU in two modes:
 *   GEMM1 (144x32, 2 tiles of 16): PPU MODE 2 = requant + RoPE on each 16-output tile
 *        (one toy head of dim 16, position = token index), Y into the activation buffer
 *   GEMM2 (32x8, ACTIVE_COLS = 8): PPU MODE 3 = requant + softmax over the 8 outputs,
 *        P (uint8) to memory
 * Data, tables and golden: gen_gemm_rope_softmax.py (gemm_rope_softmax_data/).
 *
 * Config: configs/imc_acc_model/system_validation_mori.py --ppu
 *         --ppu-tables=tests/test-progs/imc_acc_model/gemm_rope_softmax_data
 * Build (from this folder):
 *   riscv64-linux-gnu-gcc -static -O2 -o gemm_rope_softmax gemm_rope_softmax.c
 */
#include <stdint.h>
#include <stdio.h>

#include "gemm_rope_softmax_data/gemm_rope_softmax_data.h"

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
#define PPU_POS_BASE      0x58
#define PPU_MODE_ROPE    2
#define PPU_MODE_SOFTMAX 3

#define HW_MAX_ROWS 144
#define HW_MAX_COLS 16
_Static_assert(GR_K1 <= HW_MAX_ROWS && GR_K2 <= HW_MAX_ROWS, "GEMM depth exceeds the macro rows");
_Static_assert(GR_TILE_COLS == HW_MAX_COLS, "GEMM1 tile width must equal the macro columns");
_Static_assert(GR_N1 == GR_NTILES1 * GR_TILE_COLS, "N1 must be a whole number of tiles");
_Static_assert(GR_N2 <= HW_MAX_COLS, "GEMM2 must fit one macro tile");

// Memory (DMA-visible, 1:1-mapped, outside the L1D range)
#define WGT1_ADDR (DMA_BASE + 0x20000)  // 2304 B: W1 packed, tile t at + t*1152
#define WGT2_ADDR (DMA_BASE + 0x21000)  //  128 B: W2 packed (8 columns)
#define X_ADDR    (DMA_BASE + 0x30000)  // 7200 B: X, loaded once into the buffer
#define Y_ADDR    (DMA_BASE + 0x32000)  // 1600 B: Y copy-out for the check only (CMD 5)
#define P_ADDR    (DMA_BASE + 0x34000)  //  400 B: P (uint8), written by the PPU
_Static_assert(GR_W1_PACKED_BYTES <= 0x1000, "W1 overlaps W2");

// Activation buffer layout (offsets inside the IMC's 16 KiB act_buf)
#define ACT_BUF_SIZE 0x4000
#define X_OFF 0x0000                    // 7200 B: X[t] at + t*144
#define Y_OFF 0x2000                    // 1600 B: Y[t] at + t*32
_Static_assert(GR_TOKENS * GR_K1 <= Y_OFF, "X overlaps Y in the activation buffer");
_Static_assert(Y_OFF + GR_TOKENS * GR_N1 <= ACT_BUF_SIZE, "Y does not fit in the activation buffer");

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

// PPU chained mode. Output of token t to out + t*out_stride, in memory (to_actbuf = 0)
// or in the activation buffer (to_actbuf = 1, out = buffer offset). RoPE position of
// token t = pos_base + t. Call only when the PPU is idle.
static void ppu_chain(uint64_t out, uint64_t out_stride, int to_actbuf, int n, int mode,
                      int64_t mult, int shift, uint64_t pos_base)
{
    reg_write(PPU_BASE, PPU_N, n);
    reg_write(PPU_BASE, PPU_MODE, mode);
    reg_write(PPU_BASE, PPU_MULT, (uint64_t)mult);
    reg_write(PPU_BASE, PPU_SHIFT, shift);
    reg_write(PPU_BASE, PPU_POS_BASE, pos_base);
    reg_write(PPU_BASE, PPU_DST, out);
    reg_write(PPU_BASE, PPU_OUT_STRIDE, out_stride);
    reg_write(PPU_BASE, PPU_OUT_TO_ACTBUF, to_actbuf);
    reg_write(PPU_BASE, PPU_CHAIN, 1);
}

// IMC CMD 3 from the activation buffer, results handed directly to the PPU (PPU_DIRECT).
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
    volatile uint8_t *p_dma = (volatile uint8_t *)(uintptr_t)P_ADDR;

    // Offline (outside the measured region): weights and X in memory.
    for (int i = 0; i < GR_W1_PACKED_BYTES; i++) wgt1[i] = gr_W1_packed[i];
    for (int i = 0; i < GR_W2_PACKED_BYTES; i++) wgt2[i] = gr_W2_packed[i];
    for (int i = 0; i < GR_TOKENS * GR_K1; i++) x_dma[i] = gr_X[i];

    m5_reset_stats(0, 0);

    // X into the activation buffer once (counted in the tile 0 block)
    imc_act_load(X_ADDR, X_OFF, GR_TOKENS * GR_K1);

    // --- GEMM1 -> PPU MODE 2 (requant + RoPE per 16-output tile) -> Y in the buffer -----------
    for (int tile = 0; tile < GR_NTILES1; tile++) {
        imc_load_weights(WGT1_ADDR + (uint64_t)tile * GR_TILE1_BYTES, GR_TILE1_BYTES, GR_TILE_COLS);
        ppu_wait();                                    // previous tile's last PPU job done
        ppu_chain(Y_OFF + tile * GR_TILE_COLS, GR_N1, 1, GR_TILE_COLS, PPU_MODE_ROPE,
                  GR_REQ1_MULT, GR_REQ1_SHIFT, 0);     // position of token t = t
        imc_run_tokens_actbuf(X_OFF, GR_K1, GR_TOKENS, GR_K1, GR_TILE_COLS);
        imc_wait();
        m5_dump_reset_stats(0, 0);                     // one stats block per tile
    }

    // Drain: GEMM2 reads Y, so the last PPU job must be finished.
    ppu_wait();
    m5_dump_reset_stats(0, 0);

    // --- GEMM2 (8 outputs) -> PPU MODE 3 (requant + softmax over 8) -> P in memory -------------
    imc_load_weights(WGT2_ADDR, GR_W2_PACKED_BYTES, GR_N2);
    ppu_chain(P_ADDR, GR_N2, 0, GR_N2, PPU_MODE_SOFTMAX, GR_REQ2_MULT, GR_REQ2_SHIFT, 0);  // PPU idle
    imc_run_tokens_actbuf(Y_OFF, GR_K2, GR_TOKENS, GR_K2, GR_N2);
    imc_wait();
    ppu_wait();
    m5_dump_stats(0, 0);

    // --- Check (outside the measured region): Y copied out of the buffer, P from memory ---------
    imc_act_store(Y_OFF, Y_ADDR, GR_TOKENS * GR_N1);

    int y_err = 0, p_err = 0;
    for (int i = 0; i < GR_TOKENS * GR_N1; i++)
        y_err += (y_dma[i] != gr_Y_golden[i]);
    for (int i = 0; i < GR_TOKENS * GR_N2; i++) {
        if (p_dma[i] != gr_P_golden[i]) {
            if (p_err < 5)
                printf("  P mismatch at [token %d][out %d]: got %d, golden %d\n",
                       i / GR_N2, i % GR_N2, p_dma[i], gr_P_golden[i]);
            p_err++;
        }
    }
    printf("Y (RoPE): %d / %d mismatches\n", y_err, GR_TOKENS * GR_N1);
    printf("P (softmax): %d / %d mismatches\n", p_err, GR_TOKENS * GR_N2);
    printf("token 1: P = [");
    for (int n = 0; n < GR_N2; n++)
        printf("%d%s", p_dma[GR_N2 + n], n + 1 < GR_N2 ? " " : "]\n");
    int fail = y_err || p_err;
    printf("%s\n", fail ? "FAIL" : "PASS");
    return fail;
}
