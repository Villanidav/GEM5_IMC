from m5.params import *
from m5.proxy import *
from m5.objects.Device import DmaDevice

class IMC_DMA_Engine(DmaDevice):
    type = 'IMC_DMA_Engine'
    cxx_header = "imc_acc_model/IMC_DMA_Engine.hh"
    cxx_class = 'gem5::IMC_DMA_Engine'

    core = Param.DigitalIMCCore("The internal IMC Core model")
    ppu = Param.PPUStub(NULL, "Optional PPU notified after each token of CMD 3 (chained mode)")

    # Activation buffer: local storage for activations reused later (CMD 4/5, SRC_IN_ACTBUF,
    # and PPU output with OUT_TO_ACTBUF). Local access = access_cycles + ceil(bytes / bytes_per_cycle).
    act_buf_size = Param.MemorySize("16KiB", "Activation buffer size (at least 144x16 = 2304 B)")
    act_buf_bytes_per_cycle = Param.Unsigned(16, "Activation buffer bytes per IMC cycle")
    act_buf_access_cycles = Param.Unsigned(1, "Activation buffer fixed access cycles")
    # 1 = single port: one read OR write at a time (IMC token reads, buffer weight loads, PPU
    # writes, the PPU's SX / row-sum reads), in request order; 0 = ideal (no waiting, as before)
    act_buf_ports = Param.Unsigned(1, "Activation buffer ports: 1 = single port, 0 = ideal")

    # Weight load (CMD 1): each stacked macro has its own write port and writes one input row per
    # cycle, all in parallel, so load = max(read, min(rows, macro_rows)). A column-major
    # (WLAYOUT = 0) or stacked K^T (WLAYOUT = 2: tile k in macro row k, WTILE_ROWS rows each)
    # 8-bit tile from the activation buffer goes through the loader's transpose buffer:
    # + transpose_fill_cycles.
    macro_rows = Param.Unsigned(144, "Input rows of one physical macro (Mori: 144)")
    transpose_fill_cycles = Param.Unsigned(16, "Transpose buffer fill latency (IMC cycles)")

    pio_addr = Param.Addr("Device Address")
    pio_latency = Param.Latency("10ns", "Programmed IO latency")