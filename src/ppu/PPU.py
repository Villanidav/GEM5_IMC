from m5.objects.Device import BasicPioDevice
from m5.params import *


class PPU(BasicPioDevice):
    """Post-processing unit after the IMC. CMD 3 hands it the int32 results of each token;
    the PPU turns them into int8 and writes them into the IMC's activation buffer.

    Registers (64-bit, offsets from pio_addr):
      0x00 MODE        0 = requant, 1 = requant + RoPE, 2 = softmax, 3 = finish
      0x08 N           values per token
      0x10 DST         activation buffer offset of token 0's output
      0x18 OUT_STRIDE  token t's output goes to DST + t * OUT_STRIDE
      0x20 JOBS_DONE   tokens (MODE 2: rows) finished (read); a write resets it
      0x28 SX_SRC      activation buffer offset of the per-token scales SX[t] (INT32, Q24)
      0x30 INV_SOUT    round(2^16 / s_out)
      0x38 POS_BASE    RoPE position of token 0 (token t: POS_BASE + t)

    MODE 2: ROW_CHUNKS IMC runs make one score row of ROW_CHUNKS * N slots. The P row
    (uint8 0..127) goes to DST + r * OUT_STRIDE, its INT32 sum to SUM_DST + 4 * r.
      0x40 ROW_CHUNKS  IMC runs per row
      0x48 SM_MASK     0 = self (prefix + action keys up to the row's token), 1 = cross
      0x50 SM_PREFIX   prefix keys (slots 0 .. SM_PREFIX - 1)
      0x58 SM_ACT_BASE slot of the first action key
      0x60 SUM_DST     activation buffer offset of the row sums
      0x68 SM_TOKENS   rows per head (row r: token r % SM_TOKENS, head r / SM_TOKENS)
      0x100 C_ROW[16]  per head: s_q s_k / sqrt(d) in Q28

    MODE 3: token r is a row of P @ V; it is divided by its sum (read from SUM_DST + 4 * r)
    and written as N int8 to DST + r * OUT_STRIDE.
      0x70 MULT_ATT    s_v / s_att in Q20

    Any mode:
      0x78 HEAD_STRIDE 0 = row r at DST + r * OUT_STRIDE; else token t = r % SM_TOKENS of
                       head h = r / SM_TOKENS at DST + t * OUT_STRIDE + h * HEAD_STRIDE
    """

    type = "PPU"
    cxx_header = "ppu/ppu.hh"
    cxx_class = "gem5::PPU"

    lanes = Param.Unsigned(16, "Values processed per PPU cycle")
    requant_extra = Param.Unsigned(0, "Extra cycles of MODE 0 (requant)")
    rope_extra = Param.Unsigned(4, "Extra cycles of MODE 1 (requant + RoPE)")
    # max tree (4) + subtract, multiply, LUT (3) + sum tree (4)
    sm_extra = Param.Unsigned(11, "Extra cycles of MODE 2 (softmax row)")
    recip_latency = Param.Unsigned(4, "Extra cycles of MODE 3 (seed ROM + one Newton step)")
    # 2 x 256 INT32 = 2 KB: one row fills while the other is processed
    row_buf_rows = Param.Unsigned(2, "MODE 2 row buffers; when all are held, the IMC waits")

    # RoPE tables (generated offline): int16 Q14, one row of N / 2 values per position
    rope_cos = VectorParam.Int([], "RoPE cos table, [pos][i] flattened")
    rope_sin = VectorParam.Int([], "RoPE sin table, [pos][i] flattened")
