from m5.objects.Device import BasicPioDevice
from m5.params import *


class PPU(BasicPioDevice):
    """Post-processing unit after the IMC. CMD 3 hands it the int32 results of each token;
    the PPU turns them into int8 and writes them into the IMC's activation buffer.

    Registers (64-bit, offsets from pio_addr):
      0x00 MODE        0 = requant
      0x08 N           values per token
      0x10 DST         activation buffer offset of token 0's output
      0x18 OUT_STRIDE  token t's output goes to DST + t * OUT_STRIDE
      0x20 JOBS_DONE   tokens finished (read); a write resets it, before each CMD 3
      0x28 SX_SRC      activation buffer offset of the per-token scales SX[t] (INT32, Q24)
      0x30 INV_SOUT    round(2^16 / s_out)
    """

    type = "PPU"
    cxx_header = "ppu/ppu.hh"
    cxx_class = "gem5::PPU"

    lanes = Param.Unsigned(16, "Values processed per PPU cycle")
    requant_extra = Param.Unsigned(0, "Extra cycles of MODE 0 (requant)")
