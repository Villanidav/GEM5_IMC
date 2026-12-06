from m5.objects.Device import DmaDevice
from m5.params import *
from m5.proxy import *


class PPUStub(DmaDevice):
    """Post-processing unit stub. MMIO registers (64-bit, offsets from pio_addr):
    0x00 SRC, 0x08 DST, 0x10 N,
    0x18 MODE (0 = requant, 1 = requant + SiLU, 2 = requant + RoPE,
               3 = softmax row, 4 = finish: P @ V row / row sum),
    0x20 MULT, 0x28 SHIFT, 0x30 CMD (1 = start), 0x38 STATUS (bit0 busy, bit1 done),
    0x40 OUT_STRIDE, 0x48 CHAIN (1 = accept results from the IMC), 0x50 OUT_TO_ACTBUF,
    0x58 POS_BASE (RoPE position of token 0; token t uses POS_BASE + t),
    0x60 ROW_CHUNKS (MODE 3: IMC tokens per row), 0x68 SM_MASK (0 self, 1 cross),
    0x70 SM_PREFIX, 0x78 SM_KEYS, 0x80 SUM_DST (buffer offset of the INT32 row sums),
    0x88 JOBS_DONE (read-only: jobs finished since CHAIN was last written),
    0x90 SM_TOKENS, 0x98 OUT_HEAD_STRIDE, 0xA0 SM_HEAD_BASE: several heads in one chain; row r is
    token t = r % SM_TOKENS of head r / SM_TOKENS (t: causal mask, RoPE position), its output goes
    to DST + t * OUT_STRIDE + (r / SM_TOKENS) * OUT_HEAD_STRIDE, its softmax scale is
    C_ROW[SM_HEAD_BASE + r / SM_TOKENS]. SM_TOKENS = 0: t = r, output DST + r * OUT_STRIDE.
    0xA8 SM_ACT_BASE: slot of action key 0 (self-attention: valid SM_ACT_BASE .. SM_ACT_BASE + t);
    0 = right after the prefix (SM_PREFIX).
    0xB0 SCALE_MODE (1 = real scales for MODE 0 / 2: per token SX[t] from the activation buffer at
    0xB8 SX_SRC, per channel SW[c] loaded with the weight tile, 0xC0 INV_SOUT = 2^16 / s_out),
    0x100 + 8 i C_ROW[i] (i < 16): softmax scale of head i, round(s_q s_k / 8 * 2^SHIFT).
    MODE 0..2: a job requants N int32 (+ SiLU / RoPE) and writes N int8 to DST (+ t * OUT_STRIDE).
    MODE 3: ROW_CHUNKS consecutive IMC tokens fill one row buffer (chunk k -> slots k*N..); then
    max, exp_lut and sum; the P row (uint8 0..127, row_buf_slots bytes) goes to DST + t *
    OUT_STRIDE and the sum to SUM_DST + 4 t, both in the activation buffer.
    MODE 4: each IMC token (a P @ V row) is multiplied by 1 / sum (seed + one Newton step) and MULT,
    shifted by SHIFT, and written as N int8."""

    type = "PPUStub"
    cxx_header = "ppu_stub/ppu_stub.hh"
    cxx_class = "gem5::PPUStub"

    pio_addr = Param.Addr("MMIO base address")
    pio_latency = Param.Latency("4ns", "register access latency")
    lanes = Param.Unsigned(16, "elements processed per PPU cycle")

    # Compute latency per mode, in PPU cycles (placeholders until real numbers are known):
    #   requant / SiLU / RoPE: ceil(N / lanes) + <mode>_extra
    #   softmax row:           sm_sweeps * ceil(ROW_CHUNKS * N / lanes) + sm_extra  (max; exp + sum)
    #   finish:                ceil(N / lanes) + recip_latency
    requant_extra = Param.Unsigned(0, "extra cycles for MODE 0 (requant)")
    silu_extra = Param.Unsigned(1, "extra cycles for MODE 1 (requant + SiLU table)")
    rope_extra = Param.Unsigned(4, "extra cycles for MODE 2 (requant + RoPE multiply-add)")
    sm_sweeps = Param.Unsigned(2, "passes over the row for MODE 3 (max, then exp + sum)")
    sm_extra = Param.Unsigned(4, "extra cycles for MODE 3 (softmax row)")
    recip_latency = Param.Unsigned(4, "MODE 4: reciprocal latency (seed ROM + one Newton step)")

    # MODE 3 row buffers: row_buf_rows x row_buf_slots INT32 (2 x 1 KB); when all are held,
    # the IMC stalls before handing over the first chunk of a new row.
    row_buf_rows = Param.Unsigned(2, "MODE 3 row buffers (2 = double buffering)")
    row_buf_slots = Param.Unsigned(256, "INT32 slots per row buffer (= P row length in bytes)")

    # MODE 0/1/2/4 input FIFO between the IMC and the PPU: entries of N INT32 (64 x 4 B = 256 B).
    # A job starts at once if the PPU is idle, else it waits in the FIFO; when the FIFO is full the
    # IMC stalls (same back-pressure as MODE 3). 0 = unlimited (stats queue_max_depth measure it).
    in_fifo_entries = Param.Unsigned(0, "MODE 0/1/2/4 input FIFO entries; 0 = unlimited")

    silu_lut = VectorParam.Int([], "256-entry int8 SiLU table, index q + 128 (needed for MODE 1)")
    # MODE 2 (requant + RoPE) and MODE 3 (softmax) tables, generated offline
    exp_lut = VectorParam.Int([], "256-entry table in 0..127, P = exp_lut[d], d in 1/16 logit (MODE 3)")
    rope_half = Param.Unsigned(0, "RoPE: half head dim; a MODE 2 job needs N = 2 * rope_half")
    rope_cos = VectorParam.Int([], "RoPE cos, int16 Q14, [pos][i] flattened (MODE 2)")
    rope_sin = VectorParam.Int([], "RoPE sin, int16 Q14, [pos][i] flattened (MODE 2)")
