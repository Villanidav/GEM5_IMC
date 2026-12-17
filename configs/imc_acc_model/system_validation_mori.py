"""system_validation_DSE.py with the IMC set to Mori and a PPU.

IMC: Mori macros (144 x 16, 8-bit, bit-serial) as one 720 x 64 virtual array (5 x 4 macros),
with the PPU on its clock. The PPU's RoPE tables are read from --rope-tables.
"""
import argparse
import os
import struct

import m5
from gem5.components.cachehierarchies.classic.caches.l1dcache import L1DCache
from gem5.components.cachehierarchies.classic.caches.l1icache import L1ICache
from m5.objects import *

parser = argparse.ArgumentParser(description="Edge SoC IMC Simulator (Mori IMC + PPU)")
parser.add_argument("--binary", type=str, required=True, help="Path to the binary workload")
parser.add_argument("--rope-tables", type=str, default=None,
                    help="folder with rope_cos.bin / rope_sin.bin (int16 LE, [pos][i])")
parser.add_argument("--imc-clock", type=str, default="0.41GHz", help="IMC and PPU clock")
args = parser.parse_args()

# -------------------------------------------------------------------------
# 1. SYSTEM & CLOCK
# -------------------------------------------------------------------------
system = System()
system.clk_domain = SrcClockDomain(clock="1GHz", voltage_domain=VoltageDomain())
system.mem_mode = "timing"
system.mem_ranges = [AddrRange("512MB")]

# -------------------------------------------------------------------------
# 2. CPU (RISC-V)
# -------------------------------------------------------------------------
system.cpu = RiscvTimingSimpleCPU()

# -------------------------------------------------------------------------
# 3. BUSES & CACHES
# -------------------------------------------------------------------------
# The membus has its own clock: a 64 B packet holds it 1 + 1 cycles
system.membus_clk_domain = SrcClockDomain(clock="2GHz", voltage_domain=VoltageDomain())
system.membus = SystemXBar(width=64, clk_domain=system.membus_clk_domain)

system.cpu_data_bus = NoncoherentXBar(width=8)
system.cpu_data_bus.frontend_latency = 1
system.cpu_data_bus.forward_latency = 1
system.cpu_data_bus.response_latency = 1
system.cpu_data_bus.header_latency = 1

system.cpu_icache = L1ICache(size="16KiB", assoc=2, tag_latency=1, data_latency=1,
                             response_latency=1)
system.cpu.icache_port = system.cpu_icache.cpu_side
system.cpu_icache.mem_side = system.membus.cpu_side_ports

system.cpu_dcache = L1DCache(size="16KiB", assoc=2, tag_latency=1, data_latency=1,
                             response_latency=1)
system.cpu_dcache.addr_ranges = [AddrRange("262272KiB")]
system.cpu.dcache_port = system.cpu_data_bus.cpu_side_ports
system.cpu_dcache.cpu_side = system.cpu_data_bus.mem_side_ports
system.cpu_dcache.mem_side = system.membus.cpu_side_ports
# MMIO (IMC, PPU) and the shared data region bypass the L1D
system.cpu_data_bus.default = system.membus.cpu_side_ports

# -------------------------------------------------------------------------
# 4. IMC ACCELERATOR (Mori, 720 x 64 virtual array)
# -------------------------------------------------------------------------
system.imc = IMC_DMA_Engine()
system.imc_clk_domain = SrcClockDomain(clock=args.imc_clock, voltage_domain=VoltageDomain())
system.imc.clk_domain = system.imc_clk_domain
system.imc.pio_addr = 0x30000000
system.imc.pio_latency = "4ns"

system.imc.core = DigitalIMCCore()
system.imc.core.di = 720
system.imc.core.do_dim = 64
system.imc.core.bi = 8
system.imc.core.bw = 8
system.imc.core.bcycles = 1
system.imc.core.input_signed = True
system.imc.core.energy_per_mac_fj = 22.88

system.imc.pio = system.membus.mem_side_ports
system.imc.dma = system.membus.cpu_side_ports

# -------------------------------------------------------------------------
# 5. PPU (on the IMC clock, receives the results of CMD 3)
# -------------------------------------------------------------------------
system.ppu = PPU(pio_addr=0x30001000, pio_latency="4ns")
system.ppu.clk_domain = system.imc_clk_domain
if args.rope_tables:
    for name in ("rope_cos", "rope_sin"):
        with open(os.path.join(args.rope_tables, f"{name}.bin"), "rb") as f:
            raw = f.read()
        setattr(system.ppu, name, list(struct.unpack(f"<{len(raw) // 2}h", raw)))
system.ppu.pio = system.membus.mem_side_ports
system.imc.ppu = system.ppu

# -------------------------------------------------------------------------
# 6. MEMORY & INTERRUPTS
# -------------------------------------------------------------------------
system.cpu.createInterruptController()

system.sram = SimpleMemory(range=system.mem_ranges[0], latency="100ns", latency_var="0ns")
system.sram.bandwidth = "30GiB/s"
system.sram.port = system.membus.mem_side_ports
system.system_port = system.membus.cpu_side_ports

# -------------------------------------------------------------------------
# 7. WORKLOAD
# -------------------------------------------------------------------------
process = Process()
process.cmd = [args.binary]
system.cpu.workload = process
system.workload = SEWorkload.init_compatible(args.binary)
system.cpu.createThreads()

# -------------------------------------------------------------------------
# 8. INSTANTIATE & MAP (the page table is mapped after instantiate)
# -------------------------------------------------------------------------
root = Root(full_system=False, system=system)
m5.instantiate()
system.cpu.workload[0].map(0x30000000, 0x30000000, 0x1000, False)  # IMC registers
system.cpu.workload[0].map(0x30001000, 0x30001000, 0x1000, False)  # PPU registers
system.cpu.workload[0].map(0x10000000, 0x10000000, 0x100000, True)  # shared data region

# -------------------------------------------------------------------------
# 9. RUN
# -------------------------------------------------------------------------
print(f"--- Starting Baremetal Simulation with '{args.binary}' ---")
exit_event = m5.simulate()
m5.stats.dump()
print(f"Exiting @ tick {m5.curTick()} because {exit_event.getCause()}")
