"""system_validation_mori.py: system_validation_DSE.py with the IMC set to Mori
(= configuration 0 of configs/imc_acc_model/validate_stats.py) and an optional PPU stub.

IMC (validate_stats.py config 0): di 144, do 16, 1 macro, m 1, bi 8, bcycles 1, 1.49 GHz, 22.88 fJ/MAC.
The default IMC clock is now 0.41 GHz (--imc-clock=1.49GHz for the validated one); the energy per
MAC is not rescaled with it (still the 22.88 fJ figure).
bw: Mori is 8-bit, but --bw defaults to 4 because the test data (gen_gemm_silu_gemm.py) is W4 packed.
    The core's latency, ceil(rows/Di) x Bi/Bcycles, does not depend on bw, so the timing is Mori's.
input_signed = True: the activations are signed int8.

--ppu adds the PPU stub (src/ppu_stub) at 0x30001000, in the IMC's clock domain, with the
integer SiLU table read from --silu-lut. Without --ppu the system is the same as before.
"""
import argparse

import m5
from gem5.components.cachehierarchies.classic.caches.l1dcache import L1DCache
from gem5.components.cachehierarchies.classic.caches.l1icache import L1ICache
from m5.objects import *

parser = argparse.ArgumentParser(description="Edge SoC IMC Simulator (Mori IMC, optional PPU)")
parser.add_argument("--binary", type=str, required=True, help="Path to the binary workload")
parser.add_argument("--inputs", type=int, default=144, help="di (Mori: 144)")
parser.add_argument("--outputs", type=int, default=16, help="do_dim (Mori: 16)")
parser.add_argument("--m-factor", type=int, default=1, help="m_batches (Mori: 1)")
parser.add_argument("--num-macros", type=int, default=1, help="num macros (Mori: 1)")
parser.add_argument("--b_cycles", type=int, default=1, help="bits per cycle (Mori: 1)")
parser.add_argument("--weight-banks", type=int, default=2,
                    help="weight banks: 2 = load the next tile while computing (load channel); "
                         "1 = the old serial flow")
parser.add_argument("--bw", type=int, default=4, help="weight bits (Mori: 8; 4 for the W4 test data)")
parser.add_argument("--imc-clock", type=str, default="0.41GHz",
                    help="IMC (and PPU) clock (default 0.41 GHz; Mori's validated config: 1.49 GHz)")
parser.add_argument("--energy-per-mac", type=float, default=22.88, help="fJ per MAC (Mori: 22.88)")
parser.add_argument("--cpu-clock", type=str, default="1GHz", help="CPU frequency")
parser.add_argument("--dma-burst", type=int, default=64, help="membus width in bytes (per bus cycle)")
parser.add_argument("--membus-clock", type=str, default="2GHz",
                    help="membus clock; a layer is busy 1 + size/width cycles per packet")
parser.add_argument("--act-buf-size", type=str, default="16KiB", help="IMC activation buffer size")
parser.add_argument("--act-buf-bpc", type=int, default=128, help="activation buffer bytes per IMC cycle")
parser.add_argument("--act-buf-ports", type=int, default=1,
                    help="activation buffer: 1 = single port (one read or write at a time), 0 = ideal")
parser.add_argument("--transpose-fill", type=int, default=16,
                    help="transpose buffer fill latency (IMC cycles) for COL 8-bit act-buffer loads")
parser.add_argument("--macro-rows", type=int, default=144,
                    help="input rows per physical macro; stacked macros write their rows in parallel")
parser.add_argument("--ppu", action="store_true", help="add the PPU stub at 0x30001000")
parser.add_argument("--ppu-lanes", type=int, default=16, help="PPU elements per cycle")
parser.add_argument("--silu-lut", type=str,
                    default="tests/test-progs/imc_acc_model/gemm_silu_gemm_data/silu_lut.bin",
                    help="256-byte int8 SiLU table for the PPU (index q + 128)")
parser.add_argument("--ppu-tables", type=str, default=None,
                    help="folder with the PPU's tables only: exp_lut.bin (256 x uint8) and "
                         "rope_cos.bin / rope_sin.bin (int16 LE, [pos][i]) for PPU modes 3 and 2")
parser.add_argument("--ppu-rope-half", type=int, default=8, help="RoPE half head dim (toy head = 16)")
parser.add_argument("--ppu-row-buf-rows", type=int, default=2,
                    help="PPU softmax row buffers (2 = double buffering; full -> the IMC stalls)")
parser.add_argument("--ppu-in-fifo", type=int, default=0,
                    help="PPU input FIFO entries for MODE 0/1/2/4 (64 x INT32 each); 0 = unlimited")
parser.add_argument("--mem-bw", type=str, default="30GB/s",
                    help="memory bandwidth (gem5 reads G in B/s as binary: 30GB/s = 30 GiB/s)")
parser.add_argument("--mem-latency", type=str, default="100ns", help="memory latency")
args = parser.parse_args()

# --- 1. System & clock --------------------------------------------------------------------
system = System()
system.clk_domain = SrcClockDomain(clock=args.cpu_clock, voltage_domain=VoltageDomain())
system.mem_mode = "timing"
system.mem_ranges = [AddrRange("512MB")]

# --- 2. CPU (RISC-V) ------------------------------------------------------------------------
system.cpu = RiscvTimingSimpleCPU()

# --- 3. Buses and caches (unchanged from system_validation_DSE.py) --------------------------
# Own clock domain: on the CPU clock (0.5 GHz) and 8 B wide, a 64 B packet held a layer for
# 1 + 8 cycles = 18 ns (3.56 GB/s), below the memory's bandwidth.
system.membus_clk_domain = SrcClockDomain(clock=args.membus_clock, voltage_domain=VoltageDomain())
system.membus = SystemXBar(width=args.dma_burst, clk_domain=system.membus_clk_domain)

system.cpu_data_bus = NoncoherentXBar(width=8)
system.cpu_data_bus.frontend_latency = 1
system.cpu_data_bus.forward_latency = 1
system.cpu_data_bus.response_latency = 1
system.cpu_data_bus.header_latency = 1

system.cpu_icache = L1ICache(size="16KiB", assoc=2, tag_latency=1, data_latency=1, response_latency=1)
system.cpu.icache_port = system.cpu_icache.cpu_side
system.cpu_icache.mem_side = system.membus.cpu_side_ports

system.cpu_dcache = L1DCache(size="16KiB", assoc=2, tag_latency=1, data_latency=1, response_latency=1)
system.cpu_dcache.addr_ranges = [AddrRange("262272KiB")]
system.cpu.dcache_port = system.cpu_data_bus.cpu_side_ports
system.cpu_dcache.cpu_side = system.cpu_data_bus.mem_side_ports
system.cpu_dcache.mem_side = system.membus.cpu_side_ports
system.cpu_data_bus.default = system.membus.cpu_side_ports  # MMIO + uncached region bypass the L1D

# --- 4. IMC accelerator: Mori ----------------------------------------------------------------
system.imc = IMC_DMA_Engine()
system.imc_clk_domain = SrcClockDomain(clock=args.imc_clock, voltage_domain=VoltageDomain())
system.imc.clk_domain = system.imc_clk_domain
system.imc.pio_addr = 0x30000000
system.imc.pio_latency = "4ns"

system.imc.core = DigitalIMCCore()
system.imc.core.di = args.inputs
system.imc.core.do_dim = args.outputs
system.imc.core.m_batches = args.m_factor
system.imc.core.num_macros = args.num_macros
system.imc.core.num_weight_banks = args.weight_banks
system.imc.core.bi = 8
system.imc.core.bw = args.bw
system.imc.core.bcycles = args.b_cycles
system.imc.core.input_signed = True
system.imc.core.energy_per_mac_fj = args.energy_per_mac

system.imc.act_buf_size = args.act_buf_size
system.imc.act_buf_bytes_per_cycle = args.act_buf_bpc
system.imc.act_buf_ports = args.act_buf_ports
system.imc.transpose_fill_cycles = args.transpose_fill
system.imc.macro_rows = args.macro_rows

system.imc.pio = system.membus.mem_side_ports
system.imc.dma = system.membus.cpu_side_ports

# --- 4b. PPU stub (optional) -------------------------------------------------------------------
if args.ppu:
    with open(args.silu_lut, "rb") as f:
        lut = [b - 256 if b > 127 else b for b in f.read()]
    assert len(lut) == 256, f"{args.silu_lut}: expected 256 bytes, got {len(lut)}"
    system.ppu = PPUStub(pio_addr=0x30001000, pio_latency="4ns", lanes=args.ppu_lanes, silu_lut=lut)
    if args.ppu_tables:
        import os
        import struct

        with open(os.path.join(args.ppu_tables, "exp_lut.bin"), "rb") as f:
            system.ppu.exp_lut = list(f.read())
        for name in ("rope_cos", "rope_sin"):
            with open(os.path.join(args.ppu_tables, f"{name}.bin"), "rb") as f:
                raw = f.read()
            setattr(system.ppu, name, list(struct.unpack(f"<{len(raw) // 2}h", raw)))
        system.ppu.rope_half = args.ppu_rope_half
    system.ppu.row_buf_rows = args.ppu_row_buf_rows
    system.ppu.in_fifo_entries = args.ppu_in_fifo
    system.ppu.clk_domain = system.imc_clk_domain  # same clock as the IMC
    system.ppu.pio = system.membus.mem_side_ports
    system.ppu.dma = system.membus.cpu_side_ports
    system.imc.ppu = system.ppu  # chained mode: the IMC notifies the PPU after each CMD 3 token

# --- 5. Memory & interrupts (unchanged) ---------------------------------------------------------
system.cpu.createInterruptController()
system.sram = SimpleMemory(range=system.mem_ranges[0], latency=args.mem_latency, latency_var="0ns")
system.sram.bandwidth = args.mem_bw  # gem5 reads G in B/s as binary: 50 GiB/s = 53.7 GB/s (it warns)
system.sram.port = system.membus.mem_side_ports
system.system_port = system.membus.cpu_side_ports

# --- 6. Workload -------------------------------------------------------------------------------
process = Process()
process.cmd = [args.binary]
system.cpu.workload = process
system.workload = SEWorkload.init_compatible(args.binary)
system.cpu.createThreads()

# --- 7. Instantiate and map (after instantiate) -------------------------------------------------
root = Root(full_system=False, system=system)
m5.instantiate()
system.cpu.workload[0].map(0x30000000, 0x30000000, 0x1000, False)  # IMC registers
if args.ppu:
    system.cpu.workload[0].map(0x30001000, 0x30001000, 0x1000, False)  # PPU registers
system.cpu.workload[0].map(0x10000000, 0x10000000, 0x100000, True)  # shared data region

print(f"--- memory {args.mem_bw}, {args.mem_latency}; membus {args.membus_clock} x {args.dma_burst} B "
      f"(64 B packet = {1 + -(-64 // args.dma_burst)} bus cycles) ---")
print(f"--- Starting Baremetal Simulation with '{args.binary}' (PPU: {args.ppu}) ---")
exit_event = m5.simulate()
m5.stats.dump()
print(f"Exiting @ tick {m5.curTick()} because {exit_event.getCause()}")
