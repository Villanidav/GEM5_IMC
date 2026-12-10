from m5.params import *
from m5.proxy import *
from m5.objects.Device import DmaDevice

class IMC_DMA_Engine(DmaDevice):
    type = 'IMC_DMA_Engine'
    cxx_header = "imc_acc_model/IMC_DMA_Engine.hh"
    cxx_class = 'gem5::IMC_DMA_Engine'

    core = Param.DigitalIMCCore("The internal IMC Core model")
    ppu = Param.PPU(NULL, "PPU that receives the int32 results of CMD 3")

    #  buffer to avoid saving in dram values that will be used internally (filled / emptied by CMD 4 / CMD 5)
    act_buf_size = Param.MemorySize("144KiB", "Activation buffer size")
    act_buf_bytes_per_cycle = Param.Unsigned(128, "Activation buffer bytes read per IMC cycle")

    # Rows of one physical macro: with W_ROWS_PER_MACRO, a row-major load puts one tile per macro
    macro_rows = Param.Unsigned(144, "Input rows of one physical macro (Mori: 144)")
    # tiles of K^T from the activation buffer are written row by row through a transpose buffer
    transpose_fill_cycles = Param.Unsigned(16, "Transpose buffer fill latency (IMC cycles)")

    pio_addr = Param.Addr("Device Address")
    pio_latency = Param.Latency("10ns", "Programmed IO latency")