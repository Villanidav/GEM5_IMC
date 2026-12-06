/*
 * dimc_hw.h: register map and command helpers for the DIMC system
 * (IMC_DMA_Engine + PPUStub, configs/imc_acc_model/system_validation_mori.py --ppu).
 *
 * The CPU only writes registers and polls STATUS. All data moves by DMA, through the
 * IMC's activation buffer, or directly IMC -> PPU.
 */
#ifndef DIMC_HW_H
#define DIMC_HW_H

#include <stdint.h>

#define IMC_BASE 0x30000000
#define PPU_BASE 0x30001000
#define DMA_BASE 0x10000000  /* 1 MiB region mapped 1:1 by the config, DMA-visible */

/* --- IMC_DMA_Engine registers ------------------------------------------------------------- */
#define IMC_SRC           0x00  /* memory address, or act-buffer offset if SRC_IN_ACTBUF */
#define IMC_DST           0x08
#define IMC_WGT           0x10  /* weight tile address (CMD 1) */
#define IMC_SIZE          0x18  /* bytes: weight tile (CMD 1), per-token input (CMD 3), copy (CMD 4/5) */
#define IMC_CMD           0x20
#define IMC_STATUS        0x28  /* 1 = busy */
#define IMC_BANK          0x30
#define IMC_ACTIVE_COLS   0x38
#define IMC_ACTIVE_ROWS   0x40
#define IMC_N_TOKENS      0x48
#define IMC_SRC_STRIDE    0x50
#define IMC_DST_STRIDE    0x58
#define IMC_PPU_DIRECT    0x60  /* 1 = int32 results go straight to the PPU */
#define IMC_ACT_OFFSET    0x68
#define IMC_SRC_IN_ACTBUF 0x70  /* 1 = CMD 3 reads tokens from the activation buffer */
#define IMC_WBITS         0x78  /* CMD 1: 0 = configured bw, or 4 / 8 */
#define IMC_WLAYOUT       0x80  /* CMD 1: 0 = column-major, 1 = row-major, 2 = stacked K^T */
#define IMC_SRC_SEL       0x88  /* CMD 1: 0 = WGT is a memory address, 1 = act-buffer offset */
#define IMC_IN_OFFSET     0x90  /* CMD 3: input element where the token's bytes start (rest 0) */
#define IMC_IN_PASSES     0x98  /* CMD 3: passes per source token (token i: src i/P, pass i%P) */
#define IMC_IN_OFF_STRIDE 0xA0  /* CMD 3: input offset step per pass */
#define IMC_WTILE_ROWS    0xA8  /* CMD 1: WLAYOUT 2 rows per K^T tile; WLAYOUT 1 > 0 stacks rows */
#define IMC_W_ROW_START   0xB0  /* CMD 1: first virtual row written */
#define IMC_W_NO_CLEAR    0xB8  /* CMD 1: 1 = keep the rows this load does not write */
#define IMC_W_SCALE_BYTES 0xC0  /* CMD 1 (memory): per-channel scales after the weights -> PPU */

/* LOAD channel: weight loads into any bank, at the same time as the compute channel (CMD 3) */
#define IMC_L_SRC         0x100 /* memory address, or act-buffer offset if L_SRC_SEL */
#define IMC_L_SRC_SEL     0x108 /* 0 = memory (DMA), 1 = activation buffer (incl. transposer) */
#define IMC_L_SIZE        0x110 /* weight bytes */
#define IMC_L_COLS        0x118 /* active columns */
#define IMC_L_ROW_START   0x120
#define IMC_L_LAYOUT      0x128
#define IMC_L_TILE_ROWS   0x130
#define IMC_L_SCALE_BYTES 0x138 /* channel scales after the weights (memory loads) */
#define IMC_L_NO_CLEAR    0x140
#define IMC_L_BANK        0x148
#define IMC_L_WBITS       0x150 /* 0 = configured bw, or 4 / 8 */
#define IMC_L_CMD         0x158 /* 1 = start the load */
#define IMC_C_BANK        0x160 /* the bank CMD 3 computes with */
#define IMC_NUM_BANKS     0x168 /* read-only: weight banks */

#define IMC_STATUS_COMPUTE 1    /* STATUS bit0: compute channel busy */
#define IMC_STATUS_LOAD    2    /* STATUS bit1: load channel busy */

#define IMC_WLAYOUT_COL      0
#define IMC_WLAYOUT_ROW      1
#define IMC_WLAYOUT_KT_STACK 2

#define IMC_CMD_LOAD_WEIGHTS 1
#define IMC_CMD_RUN_TOKENS   3
#define IMC_CMD_ACT_LOAD     4  /* memory -> activation buffer */
#define IMC_CMD_ACT_STORE    5  /* activation buffer -> memory */

/* --- PPUStub registers -------------------------------------------------------------------- */
#define PPU_DST           0x08  /* memory address, or act-buffer offset if OUT_TO_ACTBUF */
#define PPU_N             0x10
#define PPU_MODE          0x18
#define PPU_MULT          0x20
#define PPU_SHIFT         0x28
#define PPU_STATUS        0x38  /* bit 0 = busy */
#define PPU_OUT_STRIDE    0x40
#define PPU_CHAIN         0x48
#define PPU_OUT_TO_ACTBUF 0x50
#define PPU_POS_BASE      0x58
#define PPU_ROW_CHUNKS    0x60  /* MODE 3: IMC tokens per score row */
#define PPU_SM_MASK       0x68  /* MODE 3: 0 = self-attention (causal action keys), 1 = cross */
#define PPU_SM_PREFIX     0x70  /* MODE 3: prefix keys */
#define PPU_SM_KEYS       0x78  /* MODE 3: keys per row (slots beyond are masked) */
#define PPU_SUM_DST       0x80  /* MODE 3 / 4: act-buffer offset of the INT32 row sums */
#define PPU_JOBS_DONE     0x88  /* read-only: jobs finished since CHAIN was written */
#define PPU_SM_TOKENS     0x90  /* rows per head in a chain (row r: token r % T, head r / T) */
#define PPU_OUT_HEAD_STRIDE 0x98 /* output step per head: DST + t*OUT_STRIDE + head*this */
#define PPU_SM_HEAD_BASE  0xA0  /* MODE 3: row r uses C_ROW[base + r / SM_TOKENS] */
#define PPU_SM_ACT_BASE   0xA8  /* MODE 3: slot of action key 0 (0 = right after the prefix) */
#define PPU_SCALE_MODE    0xB0  /* 1 = MODE 0/2 use real scales: SX[t] x SW[c] x INV_SOUT */
#define PPU_SX_SRC        0xB8  /* act-buffer offset of the SX table (INT32 Q24 per token) */
#define PPU_INV_SOUT      0xC0  /* round(2^16 / s_out) */
#define PPU_C_ROW(i)      (0x100 + 8 * (i))  /* softmax scale of head i (i < 16) */

#define PPU_MODE_REQUANT 0
#define PPU_MODE_SILU    1
#define PPU_MODE_ROPE    2
#define PPU_MODE_SOFTMAX 3
#define PPU_MODE_FINISH  4

#define PPU_SM_MASK_SELF  0
#define PPU_SM_MASK_CROSS 1

/* --- low level ------------------------------------------------------------------------------ */
static inline void reg_write(uint64_t base, int offset, uint64_t val)
{
    *(volatile uint64_t *)(uintptr_t)(base + offset) = val;
}

static inline uint64_t reg_read(uint64_t base, int offset)
{
    return *(volatile uint64_t *)(uintptr_t)(base + offset);
}

/* gem5 m5ops (opcode 0x7B): 0x40 reset, 0x41 dump, 0x42 dump + reset */
#define M5OP(func)                                                                    \
    do {                                                                              \
        register uint64_t a0 asm("a0") = 0;                                           \
        register uint64_t a1 asm("a1") = 0;                                           \
        asm volatile(".insn r 0x7B, 0x0, " #func ", x0, %0, %1" ::"r"(a0), "r"(a1)); \
    } while (0)
#define m5_reset_stats()      M5OP(0x40)
#define m5_dump_stats()       M5OP(0x41)
#define m5_dump_reset_stats() M5OP(0x42)

/* Wait for the compute channel (STATUS bit0; CMD 1 .. 5) */
static inline void imc_wait(void)
{
    while (reg_read(IMC_BASE, IMC_STATUS) & IMC_STATUS_COMPUTE)
        ;
}

/* Wait for the load channel (STATUS bit1) */
static inline void imc_load_wait(void)
{
    while (reg_read(IMC_BASE, IMC_STATUS) & IMC_STATUS_LOAD)
        ;
}

/* One load on the load channel (same fields as imc_load_ex) */
typedef struct {
    uint64_t src;      /* memory address, or act-buffer offset if src_sel */
    int src_sel;       /* 0 = memory, 1 = activation buffer */
    int bytes, cols, bits, layout, tile_rows, row_start, no_clear, scale_bytes;
} imc_load_t;

/* Start a load into `bank` on the load channel (non-blocking; imc_load_wait() to wait) */
static inline void imc_load_start(const imc_load_t *l, int bank)
{
    reg_write(IMC_BASE, IMC_L_SRC, l->src);
    reg_write(IMC_BASE, IMC_L_SRC_SEL, l->src_sel);
    reg_write(IMC_BASE, IMC_L_SIZE, l->bytes);
    reg_write(IMC_BASE, IMC_L_COLS, l->cols);
    reg_write(IMC_BASE, IMC_L_WBITS, l->bits);
    reg_write(IMC_BASE, IMC_L_ROW_START, l->row_start);
    reg_write(IMC_BASE, IMC_L_LAYOUT, l->layout);
    reg_write(IMC_BASE, IMC_L_TILE_ROWS, l->tile_rows);
    reg_write(IMC_BASE, IMC_L_SCALE_BYTES, l->scale_bytes);
    reg_write(IMC_BASE, IMC_L_NO_CLEAR, l->no_clear);
    reg_write(IMC_BASE, IMC_L_BANK, bank);
    reg_write(IMC_BASE, IMC_L_CMD, 1);
}

static inline void ppu_wait(void)
{
    while (reg_read(PPU_BASE, PPU_STATUS) & 1)
        ;
}

/* One wait for a whole chained command: until the PPU has finished n jobs (rows) since CHAIN
 * was armed. The PPU's last job follows the IMC's last token, so this also covers the IMC. */
static inline void ppu_wait_jobs(uint64_t n)
{
    while (reg_read(PPU_BASE, PPU_JOBS_DONE) < n)
        ;
}

/* --- IMC commands ----------------------------------------------------------------------------- */

/* CMD 1, general form (blocking): `bytes` from src (src_sel 0: memory address, DMA; 1:
 * act-buffer offset) into bank 0, columns 0..cols-1.
 *   bits:      0 = configured bw, or 4 / 8
 *   layout:    IMC_WLAYOUT_COL / _ROW / _KT_STACK
 *   tile_rows: KT_STACK rows per tile; ROW > 0 stacks the rows (row r -> macro row r / tile_rows)
 *   row_start: first virtual row written
 *   no_clear:  0 = zero every row of the columns first; 1 = keep them (second part of a tile)
 *   scale_bytes: (memory loads) bytes of per-channel scales stored right after the weights,
 *              DMA'd with them and handed to the PPU (SCALE_MODE 1); 0 = none
 * An 8-bit COL / KT_STACK tile from the buffer goes through the transposer. */
static inline void imc_load_ex(uint64_t src, int src_sel, int bytes, int cols, int bits, int layout,
                               int tile_rows, int row_start, int no_clear, int scale_bytes)
{
    reg_write(IMC_BASE, IMC_W_SCALE_BYTES, scale_bytes);
    reg_write(IMC_BASE, IMC_WGT, src);
    reg_write(IMC_BASE, IMC_SIZE, bytes);
    reg_write(IMC_BASE, IMC_ACTIVE_COLS, cols);
    reg_write(IMC_BASE, IMC_BANK, 0);
    reg_write(IMC_BASE, IMC_SRC_SEL, src_sel);
    reg_write(IMC_BASE, IMC_WBITS, bits);
    reg_write(IMC_BASE, IMC_WTILE_ROWS, tile_rows);
    reg_write(IMC_BASE, IMC_W_ROW_START, row_start);
    reg_write(IMC_BASE, IMC_W_NO_CLEAR, no_clear);
    reg_write(IMC_BASE, IMC_WLAYOUT, layout);
    reg_write(IMC_BASE, IMC_CMD, IMC_CMD_LOAD_WEIGHTS);
    imc_wait();
}

/* CMD 1: DMA a packed weight tile (configured bw, column-major) from memory into bank 0 */
static inline void imc_load_weights(uint64_t addr, int bytes, int cols)
{
    imc_load_ex(addr, 0, bytes, cols, 0, IMC_WLAYOUT_COL, 0, 0, 0, 0);
}

/* CMD 1: a packed W4 tile from memory followed by its per-channel scales (cols x INT32 Q24) */
static inline void imc_load_weights_scaled(uint64_t addr, int bytes, int cols)
{
    imc_load_ex(addr, 0, bytes, cols, 0, IMC_WLAYOUT_COL, 0, 0, 0, 4 * cols);
}

/* CMD 1 from the activation buffer: an 8-bit tile at buf_off into bank 0.
 *   IMC_WLAYOUT_ROW: the bytes are rows of `cols` values (V: row = key s). The macro writes
 *                    one input row per cycle, so this loads directly.
 *   IMC_WLAYOUT_COL: the bytes are `cols` columns, one after the other (K^T: column = key s).
 *                    Goes through the loader's transpose buffer (+ transpose_fill_cycles). */
static inline void imc_load_tile_actbuf(uint64_t buf_off, int bytes, int cols, int layout)
{
    imc_load_ex(buf_off, 1, bytes, cols, 8, layout, 0, 0, 0, 0);
}

/* CMD 1, stacked K^T: a token-major K block (tile_rows bytes per key) at buf_off; tile k =
 * keys k*keys_per_tile .. +keys_per_tile-1 goes to macro row k (rows k*144 .. k*144+tile_rows-1),
 * every other row is zeroed. Through the loader's transpose buffer. */
static inline void imc_load_kt_stacked(uint64_t buf_off, int bytes, int keys_per_tile, int tile_rows)
{
    imc_load_ex(buf_off, 1, bytes, keys_per_tile, 8, IMC_WLAYOUT_KT_STACK, tile_rows, 0, 0, 0);
}

/* CMD 4 / CMD 5: one DMA burst between memory and the activation buffer */
static inline void imc_act_load(uint64_t mem_src, uint64_t buf_off, int bytes)
{
    reg_write(IMC_BASE, IMC_SRC, mem_src);
    reg_write(IMC_BASE, IMC_ACT_OFFSET, buf_off);
    reg_write(IMC_BASE, IMC_SIZE, bytes);
    reg_write(IMC_BASE, IMC_CMD, IMC_CMD_ACT_LOAD);
    imc_wait();
}

static inline void imc_act_store(uint64_t buf_off, uint64_t mem_dst, int bytes)
{
    reg_write(IMC_BASE, IMC_ACT_OFFSET, buf_off);
    reg_write(IMC_BASE, IMC_DST, mem_dst);
    reg_write(IMC_BASE, IMC_SIZE, bytes);
    reg_write(IMC_BASE, IMC_CMD, IMC_CMD_ACT_STORE);
    imc_wait();
}

/* CMD 3 (non-blocking), general form: n_tokens source tokens of `bytes` bytes from the activation
 * buffer at buf_src (+ t * src_stride), each run `passes` times; pass k places the bytes at input
 * element in_off + k * off_stride (zeros elsewhere) over `rows` active rows. IMC token
 * t * passes + k hands its int32 results directly to the PPU. */
static inline void imc_run_tokens_ex(uint64_t buf_src, uint64_t src_stride, int n_tokens, int bytes,
                                     int rows, int cols, int in_off, int passes, int off_stride)
{
    reg_write(IMC_BASE, IMC_SIZE, bytes);
    reg_write(IMC_BASE, IMC_ACTIVE_ROWS, rows);
    reg_write(IMC_BASE, IMC_ACTIVE_COLS, cols);
    reg_write(IMC_BASE, IMC_BANK, 0);
    reg_write(IMC_BASE, IMC_SRC, buf_src);
    reg_write(IMC_BASE, IMC_SRC_STRIDE, src_stride);
    reg_write(IMC_BASE, IMC_SRC_IN_ACTBUF, 1);
    reg_write(IMC_BASE, IMC_PPU_DIRECT, 1);
    reg_write(IMC_BASE, IMC_IN_OFFSET, in_off);
    reg_write(IMC_BASE, IMC_IN_PASSES, passes);
    reg_write(IMC_BASE, IMC_IN_OFF_STRIDE, off_stride);
    reg_write(IMC_BASE, IMC_N_TOKENS, n_tokens);
    reg_write(IMC_BASE, IMC_CMD, IMC_CMD_RUN_TOKENS);
}

/* CMD 3 (non-blocking) on weight bank `bank` (C_BANK), otherwise as imc_run_tokens_ex */
static inline void imc_run_tokens_bank(uint64_t buf_src, uint64_t src_stride, int n_tokens, int bytes,
                                       int rows, int cols, int in_off, int passes, int off_stride,
                                       int bank)
{
    reg_write(IMC_BASE, IMC_SIZE, bytes);
    reg_write(IMC_BASE, IMC_ACTIVE_ROWS, rows);
    reg_write(IMC_BASE, IMC_ACTIVE_COLS, cols);
    reg_write(IMC_BASE, IMC_C_BANK, bank);
    reg_write(IMC_BASE, IMC_SRC, buf_src);
    reg_write(IMC_BASE, IMC_SRC_STRIDE, src_stride);
    reg_write(IMC_BASE, IMC_SRC_IN_ACTBUF, 1);
    reg_write(IMC_BASE, IMC_PPU_DIRECT, 1);
    reg_write(IMC_BASE, IMC_IN_OFFSET, in_off);
    reg_write(IMC_BASE, IMC_IN_PASSES, passes);
    reg_write(IMC_BASE, IMC_IN_OFF_STRIDE, off_stride);
    reg_write(IMC_BASE, IMC_N_TOKENS, n_tokens);
    reg_write(IMC_BASE, IMC_CMD, IMC_CMD_RUN_TOKENS);
}

/* CMD 3 (non-blocking): n_tokens tokens of `rows` bytes from the activation buffer at
 * buf_src (+ t * src_stride); each token's int32 results go directly to the PPU. */
static inline void imc_run_tokens(uint64_t buf_src, uint64_t src_stride, int n_tokens, int rows, int cols)
{
    imc_run_tokens_ex(buf_src, src_stride, n_tokens, rows, rows, cols, 0, 1, 0);
}

/* --- PPU ---------------------------------------------------------------------------------------- */

/* Chained mode, general form: the PPU processes every row the IMC hands over (N values each).
 * Row r is token t = r % tokens of head r / tokens (tokens = 0: t = r, one head); its output goes
 * to dst + t * out_stride + (r / tokens) * head_stride: an activation-buffer offset if to_actbuf,
 * else a memory address (DMA). RoPE position = pos_base + t. Every register is written before
 * CHAIN arms it (CHAIN also resets JOBS_DONE).
 * Call only when the PPU is idle (it reads N/MODE/MULT/SHIFT while working). */
static inline void ppu_chain_full(uint64_t dst, uint64_t out_stride, uint64_t head_stride, int tokens,
                                  int n, int mode, int64_t mult, int shift, uint64_t pos_base,
                                  int to_actbuf)
{
    reg_write(PPU_BASE, PPU_N, n);
    reg_write(PPU_BASE, PPU_MODE, mode);
    reg_write(PPU_BASE, PPU_MULT, (uint64_t)mult);
    reg_write(PPU_BASE, PPU_SHIFT, shift);
    reg_write(PPU_BASE, PPU_POS_BASE, pos_base);
    reg_write(PPU_BASE, PPU_DST, dst);
    reg_write(PPU_BASE, PPU_OUT_STRIDE, out_stride);
    reg_write(PPU_BASE, PPU_SM_TOKENS, tokens);
    reg_write(PPU_BASE, PPU_OUT_HEAD_STRIDE, head_stride);
    reg_write(PPU_BASE, PPU_OUT_TO_ACTBUF, to_actbuf ? 1 : 0);
    reg_write(PPU_BASE, PPU_SCALE_MODE, 0);
    reg_write(PPU_BASE, PPU_CHAIN, 1);   /* last: arms the PPU */
}

/* Projection chain with real scales (MODE 0 requant or MODE 2 RoPE): token t's 64 INT32 become
 * clamp8(acc * s_x[t] * s_w[c] / s_out) (RoPE before the rounding), written to the activation
 * buffer at out_off + t * out_stride. s_x[t]: INT32 Q24 table at buffer offset sx_src; s_w[c]:
 * loaded with the weight tile (imc_load_weights_scaled); inv_sout = round(2^16 / s_out).
 * RoPE position = pos_base + t. */
static inline void ppu_chain_scaled(uint64_t out_off, uint64_t out_stride, int n, int mode,
                                    int64_t inv_sout, uint64_t sx_src, uint64_t pos_base)
{
    reg_write(PPU_BASE, PPU_N, n);
    reg_write(PPU_BASE, PPU_MODE, mode);
    reg_write(PPU_BASE, PPU_SHIFT, 20);  /* not used with real scales (fixed Q20), but checked */
    reg_write(PPU_BASE, PPU_POS_BASE, pos_base);
    reg_write(PPU_BASE, PPU_DST, out_off);
    reg_write(PPU_BASE, PPU_OUT_STRIDE, out_stride);
    reg_write(PPU_BASE, PPU_SM_TOKENS, 0);
    reg_write(PPU_BASE, PPU_OUT_HEAD_STRIDE, 0);
    reg_write(PPU_BASE, PPU_OUT_TO_ACTBUF, 1);
    reg_write(PPU_BASE, PPU_SX_SRC, sx_src);
    reg_write(PPU_BASE, PPU_INV_SOUT, (uint64_t)inv_sout);
    reg_write(PPU_BASE, PPU_SCALE_MODE, 1);
    reg_write(PPU_BASE, PPU_CHAIN, 1);   /* last: arms the PPU */
}

/* Softmax scales of n heads, C_ROW[i] = round(s_q[i] s_k / 8 * 2^SHIFT); written once per layer */
static inline void ppu_set_c_rows(const int64_t *c_row, int n)
{
    for (int i = 0; i < n; i++)
        reg_write(PPU_BASE, PPU_C_ROW(i), (uint64_t)c_row[i]);
}

/* One head: token t to dst + t * out_stride */
static inline void ppu_chain_to(uint64_t dst, uint64_t out_stride, int n, int mode,
                                int64_t mult, int shift, uint64_t pos_base, int to_actbuf)
{
    ppu_chain_full(dst, out_stride, 0, 0, n, mode, mult, shift, pos_base, to_actbuf);
}

/* Output to the activation buffer at out_off + t * out_stride */
static inline void ppu_chain(uint64_t out_off, uint64_t out_stride, int n, int mode,
                             int64_t mult, int shift, uint64_t pos_base)
{
    ppu_chain_to(out_off, out_stride, n, mode, mult, shift, pos_base, 1);
}

/* Output to memory (DMA) at mem_dst + t * out_stride */
static inline void ppu_chain_mem(uint64_t mem_dst, uint64_t out_stride, int n, int mode,
                                 int64_t mult, int shift, uint64_t pos_base)
{
    ppu_chain_to(mem_dst, out_stride, n, mode, mult, shift, pos_base, 0);
}

/* MODE 3, several heads in one chain: `chunks` IMC tokens of chunk_n scores make one row; row r
 * (token t = r % tokens, head r / tokens) writes its P (uint8 0..127) to act-buffer offset
 * p_off + r * p_stride and its INT32 sum to sum_off + 4 r; its scale is C_ROW[head_base + r / tokens]
 * (ppu_set_c_rows). Valid slots: s < keys and (s < prefix, or self-attention and act_base <= s <=
 * act_base + t; act_base 0 = prefix). shift = fixed-point shift of C_ROW. */
static inline void ppu_softmax_heads(uint64_t p_off, uint64_t p_stride, uint64_t sum_off, int chunk_n,
                                     int chunks, int keys, int prefix, int act_base, int mask,
                                     int shift, int tokens, uint64_t head_base)
{
    reg_write(PPU_BASE, PPU_ROW_CHUNKS, chunks);
    reg_write(PPU_BASE, PPU_SM_MASK, mask);
    reg_write(PPU_BASE, PPU_SM_PREFIX, prefix);
    reg_write(PPU_BASE, PPU_SM_ACT_BASE, act_base);
    reg_write(PPU_BASE, PPU_SM_KEYS, keys);
    reg_write(PPU_BASE, PPU_SUM_DST, sum_off);
    reg_write(PPU_BASE, PPU_SM_HEAD_BASE, head_base);
    ppu_chain_full(p_off, p_stride, (uint64_t)tokens * p_stride, tokens, chunk_n, PPU_MODE_SOFTMAX,
                   0, shift, 0, 1);
}

/* MODE 3, one head: row t's P to p_off + t * p_stride, sum to sum_off + 4 t, scale C_ROW[0] */
static inline void ppu_softmax_rows(uint64_t p_off, uint64_t p_stride, uint64_t sum_off, int chunk_n,
                                    int chunks, int keys, int prefix, int mask, int shift)
{
    ppu_softmax_heads(p_off, p_stride, sum_off, chunk_n, chunks, keys, prefix, 0, mask, shift, 0, 0);
}

/* MODE 4, several heads in one chain: row r (a P @ V row of n accumulators; token t = r % tokens,
 * head r / tokens) is divided by the sum at sum_off + 4 r and scaled by mult / 2^shift; n int8 to
 * dst + t * out_stride + (r / tokens) * head_stride: an act-buffer offset if to_actbuf, else a
 * memory address (DMA). */
static inline void ppu_finish_heads(uint64_t dst, uint64_t out_stride, uint64_t head_stride, int tokens,
                                    int n, int64_t mult, int shift, uint64_t sum_off, int to_actbuf)
{
    reg_write(PPU_BASE, PPU_SUM_DST, sum_off);
    ppu_chain_full(dst, out_stride, head_stride, tokens, n, PPU_MODE_FINISH, mult, shift, 0,
                   to_actbuf);
}

/* MODE 4, one head: row t to dst + t * out_stride */
static inline void ppu_finish_to(uint64_t dst, uint64_t out_stride, int n, int64_t mult, int shift,
                                 uint64_t sum_off, int to_actbuf)
{
    ppu_finish_heads(dst, out_stride, 0, 0, n, mult, shift, sum_off, to_actbuf);
}

#endif /* DIMC_HW_H */
