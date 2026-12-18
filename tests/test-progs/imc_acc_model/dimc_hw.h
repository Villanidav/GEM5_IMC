// Registers and helper functions for the IMC engine and the PPU.
//
// Every computation follows the same pattern:
//   1. load the weights into the IMC
//   2. tell the PPU what to do with the results
//   3. run the tokens on the IMC
//   4. wait for the PPU

#ifndef DIMC_HW_H
#define DIMC_HW_H

#include <stdint.h>

// ---------------------------------------------------------
// 1. HARDWARE DEFINITIONS
// ---------------------------------------------------------
#define IMC_BASE 0x30000000
#define PPU_BASE 0x30001000
#define DMA_BASE 0x10000000

// The IMC is 5 x 4 macros of 144 rows x 16 columns
#define MACRO_ROWS 144
#define IMC_COLS   64

// IMC registers used by every command
#define IMC_SRC         0x00
#define IMC_DST         0x08
#define IMC_WGT         0x10
#define IMC_SIZE        0x18
#define IMC_CMD         0x20
#define IMC_STATUS      0x28
#define IMC_BANK        0x30
#define IMC_ACTIVE_COLS 0x38
#define IMC_ACTIVE_ROWS 0x40
#define IMC_ACT_OFFSET  0x68

// IMC registers for running tokens
#define IMC_N_TOKENS      0x48
#define IMC_SRC_STRIDE    0x50
#define IMC_IN_PASSES     0x58
#define IMC_IN_OFF_STRIDE 0x60

// IMC registers for loading weights
#define IMC_W_SRC_SEL        0x70
#define IMC_W_BITS           0x78
#define IMC_W_LAYOUT         0x80
#define IMC_W_ROW_START      0x88
#define IMC_W_ROWS_PER_MACRO 0x90
#define IMC_W_NO_CLEAR       0x98
#define IMC_W_SCALE_BYTES    0xA0

// IMC commands
#define CMD_LOAD_WEIGHTS   1
#define CMD_RUN_TOKENS     3
#define CMD_COPY_TO_BUFFER 4
#define CMD_COPY_TO_MEMORY 5

// PPU registers used by every mode
#define PPU_MODE        0x00
#define PPU_N           0x08
#define PPU_DST         0x10
#define PPU_OUT_STRIDE  0x18
#define PPU_JOBS_DONE   0x20
#define PPU_SM_TOKENS   0x68
#define PPU_HEAD_STRIDE 0x78

// PPU registers for the projections
#define PPU_SX_SRC   0x28
#define PPU_INV_SOUT 0x30
#define PPU_POS_BASE 0x38

// PPU registers for the softmax and the final division
#define PPU_ROW_CHUNKS  0x40
#define PPU_SM_MASK     0x48
#define PPU_SM_PREFIX   0x50
#define PPU_SM_ACT_BASE 0x58
#define PPU_SUM_DST     0x60
#define PPU_MULT_ATT    0x70
#define PPU_C_ROW       0x100

// PPU modes
#define MODE_REQUANT 0
#define MODE_ROPE    1
#define MODE_SOFTMAX 2
#define MODE_FINISH  3

// ---------------------------------------------------------
// 2. REGISTER ACCESS
// ---------------------------------------------------------
static inline void imc_write(int reg, uint64_t value) {
    *(volatile uint64_t *)(uintptr_t)(IMC_BASE + reg) = value;
}

static inline uint64_t imc_read(int reg) {
    return *(volatile uint64_t *)(uintptr_t)(IMC_BASE + reg);
}

static inline void ppu_write(int reg, uint64_t value) {
    *(volatile uint64_t *)(uintptr_t)(PPU_BASE + reg) = value;
}

static inline uint64_t ppu_read(int reg) {
    return *(volatile uint64_t *)(uintptr_t)(PPU_BASE + reg);
}

static inline void imc_wait(void) {
    while (imc_read(IMC_STATUS) != 0);
}

// The PPU is always the last to finish, so this also waits for the IMC
static inline void ppu_wait(uint64_t jobs) {
    while (ppu_read(PPU_JOBS_DONE) < jobs);
}

// ---------------------------------------------------------
// 3. GEM5 STATISTICS
// ---------------------------------------------------------
static inline void m5_reset_stats(void) {
    register uint64_t a0 asm("a0") = 0;
    register uint64_t a1 asm("a1") = 0;
    asm volatile(".insn r 0x7B, 0x0, 0x40, x0, %0, %1" :: "r"(a0), "r"(a1));
}

static inline void m5_dump_reset_stats(void) {
    register uint64_t a0 asm("a0") = 0;
    register uint64_t a1 asm("a1") = 0;
    asm volatile(".insn r 0x7B, 0x0, 0x42, x0, %0, %1" :: "r"(a0), "r"(a1));
}

// ---------------------------------------------------------
// 4. IMC COMMANDS
// ---------------------------------------------------------

// How the weights are stored: one column after the other, or one row after the other
#define LAYOUT_COLUMNS 0
#define LAYOUT_ROWS    1

// A block of weights to load. Fields that are not set are 0.
//
// src is a memory address, or a buffer offset if from_buffer is 1.
// rows_per_macro puts the first N rows on the first macro, the next N on the second, and so on.
// keep_other_rows avoids erasing what a previous load wrote in the same columns.
// scale_bytes is the size of the channel scales stored right after the weights.
typedef struct {
    uint64_t src;
    int from_buffer;
    int bytes;
    int cols;
    int bits;
    int layout;
    int first_row;
    int rows_per_macro;
    int keep_other_rows;
    int scale_bytes;
} imc_tile_t;

static inline void imc_load(imc_tile_t tile) {
    imc_write(IMC_WGT, tile.src);
    imc_write(IMC_W_SRC_SEL, tile.from_buffer);
    imc_write(IMC_SIZE, tile.bytes);
    imc_write(IMC_ACTIVE_COLS, tile.cols);
    imc_write(IMC_BANK, 0);
    imc_write(IMC_W_BITS, tile.bits);
    imc_write(IMC_W_LAYOUT, tile.layout);
    imc_write(IMC_W_ROW_START, tile.first_row);
    imc_write(IMC_W_ROWS_PER_MACRO, tile.rows_per_macro);
    imc_write(IMC_W_NO_CLEAR, tile.keep_other_rows);
    imc_write(IMC_W_SCALE_BYTES, tile.scale_bytes);
    imc_write(IMC_CMD, CMD_LOAD_WEIGHTS);
    imc_wait();
}

// Tokens to multiply by the loaded weights.
//
// src is the buffer offset of the first token, stride the distance to the next one.
// Each token runs `passes` times, and each pass moves it down by pass_stride rows.
typedef struct {
    uint64_t src;
    int stride;
    int tokens;
    int bytes;
    int rows;
    int cols;
    int passes;
    int pass_stride;
} imc_run_t;

// Starts the run and returns immediately: use ppu_wait() to wait for the results
static inline void imc_run(imc_run_t run) {
    imc_write(IMC_SRC, run.src);
    imc_write(IMC_SRC_STRIDE, run.stride);
    imc_write(IMC_N_TOKENS, run.tokens);
    imc_write(IMC_SIZE, run.bytes);
    imc_write(IMC_ACTIVE_ROWS, run.rows);
    imc_write(IMC_ACTIVE_COLS, run.cols);
    imc_write(IMC_BANK, 0);
    imc_write(IMC_IN_PASSES, run.passes);
    imc_write(IMC_IN_OFF_STRIDE, run.pass_stride);
    imc_write(IMC_CMD, CMD_RUN_TOKENS);
}

static inline void copy_to_buffer(uint64_t memory, uint64_t buffer, int bytes) {
    imc_write(IMC_SRC, memory);
    imc_write(IMC_ACT_OFFSET, buffer);
    imc_write(IMC_SIZE, bytes);
    imc_write(IMC_CMD, CMD_COPY_TO_BUFFER);
    imc_wait();
}

static inline void copy_to_memory(uint64_t buffer, uint64_t memory, int bytes) {
    imc_write(IMC_ACT_OFFSET, buffer);
    imc_write(IMC_DST, memory);
    imc_write(IMC_SIZE, bytes);
    imc_write(IMC_CMD, CMD_COPY_TO_MEMORY);
    imc_wait();
}

// ---------------------------------------------------------
// 5. PPU SETUP
// ---------------------------------------------------------
// Call one of these before imc_run(). Addresses are buffer offsets, and `values` is how many
// results the IMC gives for each token. Writing JOBS_DONE restarts the count of finished jobs.

// Projections: scale the results to INT8 and, with MODE_ROPE, rotate them.
//
// token_scales points to one input scale per token.
// inv_out_scale is 1 / (output scale).
typedef struct {
    int mode;
    uint64_t dst;
    int values;
    uint64_t token_scales;
    int64_t inv_out_scale;
    int first_position;
} ppu_project_t;

static inline void ppu_project(ppu_project_t p) {
    ppu_write(PPU_MODE, p.mode);
    ppu_write(PPU_DST, p.dst);
    ppu_write(PPU_N, p.values);
    ppu_write(PPU_OUT_STRIDE, p.values);
    ppu_write(PPU_HEAD_STRIDE, 0);
    ppu_write(PPU_SX_SRC, p.token_scales);
    ppu_write(PPU_INV_SOUT, p.inv_out_scale);
    ppu_write(PPU_POS_BASE, p.first_position);
    ppu_write(PPU_JOBS_DONE, 0);
}

// Softmax: `passes` groups of scores make one row, which becomes one row of P and its sum.
//
// Every token sees the prefix keys. If causal is 1, token t also sees action keys 0 to t.
// head_scales has one scale for each of the heads.
typedef struct {
    uint64_t dst;
    int stride;
    uint64_t sums;
    int values;
    int passes;
    int heads;
    int tokens;
    const int64_t *head_scales;
    int prefix_keys;
    int causal;
    int first_action_key;
} ppu_softmax_t;

static inline void ppu_softmax(ppu_softmax_t s) {
    ppu_write(PPU_MODE, MODE_SOFTMAX);
    ppu_write(PPU_DST, s.dst);
    ppu_write(PPU_OUT_STRIDE, s.stride);
    ppu_write(PPU_HEAD_STRIDE, 0);
    ppu_write(PPU_SUM_DST, s.sums);
    ppu_write(PPU_N, s.values);
    ppu_write(PPU_ROW_CHUNKS, s.passes);
    ppu_write(PPU_SM_TOKENS, s.tokens);
    for (int h = 0; h < s.heads; h++)
        ppu_write(PPU_C_ROW + 8 * h, s.head_scales[h]);
    ppu_write(PPU_SM_PREFIX, s.prefix_keys);
    ppu_write(PPU_SM_MASK, s.causal ? 0 : 1);
    ppu_write(PPU_SM_ACT_BASE, s.first_action_key);
    ppu_write(PPU_JOBS_DONE, 0);
}

// Final division: divide each row of P x V by its softmax sum and scale it to INT8.
//
// Token t of head h is written at dst + t * token_stride + h * head_stride.
typedef struct {
    uint64_t dst;
    int token_stride;
    int head_stride;
    int tokens;
    int values;
    uint64_t sums;
    int64_t scale;
} ppu_finish_t;

static inline void ppu_finish(ppu_finish_t f) {
    ppu_write(PPU_MODE, MODE_FINISH);
    ppu_write(PPU_DST, f.dst);
    ppu_write(PPU_OUT_STRIDE, f.token_stride);
    ppu_write(PPU_HEAD_STRIDE, f.head_stride);
    ppu_write(PPU_SM_TOKENS, f.tokens);
    ppu_write(PPU_N, f.values);
    ppu_write(PPU_SUM_DST, f.sums);
    ppu_write(PPU_MULT_ATT, f.scale);
    ppu_write(PPU_JOBS_DONE, 0);
}

#endif // DIMC_HW_H
