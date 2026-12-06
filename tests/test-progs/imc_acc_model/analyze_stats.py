#!/usr/bin/env python3
"""analyze_stats.py: readable bottleneck report + two small charts from a gem5 stats.txt
with one dump per test block (m5_dump_reset_stats), e.g. attn_kv's run.

    python3 analyze_stats.py m5out_attn_head/stats.txt [--labels A B C D] [--include-last]
                             [--mem-bw-gib 50]

For every block it prints the time, how busy each unit was (% of the block), the likely
limiter, and the work/energy done. Charts (PNG, next to stats.txt; needs matplotlib):
    blocks_time.png   block time in microseconds, limiter named on each bar
    blocks_busy.png   one panel per block: % of the block each unit was busy

Busy times overlap (units run in parallel), so they do not add up to 100 %. Time that no unit
explains ("control / loads") is weight loads, DMA latency and CPU register writes + polling.
The last dump is the result check by default (not part of the datapath) and is skipped.
"""
import argparse
import os
import re

DEFAULT_LABELS = ["KV fill", "q·Kᵀ + softmax", "P·V + finish", "check"]
BLUE, ORANGE = "#257de0", "#f47230"            # validated categorical slots 1 and 2
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def parse(path):
    """List of {stat name: value}, one per dump."""
    dumps, cur = [], None
    with open(path) as f:
        for line in f:
            if "Begin Simulation Statistics" in line:
                cur = {}
                dumps.append(cur)
            elif cur is not None and line.strip() and not line.startswith("-"):
                parts = line.split()
                try:
                    cur[parts[0]] = float(parts[1])
                except (ValueError, IndexError):
                    pass
    return dumps


def get(d, name, default=0.0):
    return d.get(name, default)


def find_sum(d, pattern):
    rx = re.compile(pattern)
    vals = [v for k, v in d.items() if rx.search(k)]
    return sum(vals) if vals else None


def block_metrics(d, peak_bw):
    freq = get(d, "simFreq", 1e12)
    t = get(d, "simTicks")
    mem = (find_sum(d, r"^system\.sram\.bytesRead::total$") or 0) + \
          (find_sum(d, r"^system\.sram\.bytesWritten::total$") or 0)
    secs = t / freq if t else 0.0
    busy = {
        "IMC compute": get(d, "system.imc.core.total_processing_latency"),
        "PPU busy": get(d, "system.ppu.busy_ticks"),
        "IMC waiting on PPU": get(d, "system.imc.ppu_stall.stall_ticks"),
        "memory bandwidth": (mem / peak_bw / secs * t) if secs else 0.0,
    }
    pct = {k: (100.0 * v / t if t else 0.0) for k, v in busy.items()}
    return {
        "us": secs * 1e6, "pct": pct, "mem_bytes": mem,
        "ppu_compute": get(d, "system.ppu.compute_ticks"),
        "ppu_output": get(d, "system.ppu.output_ticks"),
        "macs": get(d, "system.imc.core.total_ops"),
        "energy_nj": get(d, "system.imc.core.total_energy_fj") / 1e6,
        "cpu_insts": find_sum(d, r"^system\.cpu\.(commitStats0\.numInsts|committedInsts)$"),
        "mmio": find_sum(d, r"^system\.membus\.pktCount_.*::system\.(imc|ppu)\.pio$"),
        "transpose_tiles": get(d, "system.imc.transpose.tiles"),
        "transpose_bytes": get(d, "system.imc.transpose.bytes"),
        "buf_load": get(d, "system.imc.act_buf.load_bytes"),
        "buf_wgt_read": get(d, "system.imc.act_buf.weight_read_bytes"),
        "buf_high": d.get("system.imc.act_buf.high_water"),
        "load_busy": d.get("system.imc.channels.load_busy_ticks"),
        "compute_busy": d.get("system.imc.channels.compute_busy_ticks"),
        "overlap": d.get("system.imc.channels.overlap_ticks"),
        "softmax_rows": get(d, "system.ppu.softmax_rows"),
        "finish_rows": get(d, "system.ppu.finish_rows"),
        "recip_err": d.get("system.ppu.recip_max_rel_err"),
    }


def limiter(m):
    units = {k: v for k, v in m["pct"].items() if k != "IMC waiting on PPU"}
    name, top = max(units.items(), key=lambda kv: kv[1])
    return ("control / loads", 100.0 - top) if top < 50.0 else (name, top)


def report(labels, ms, prev=None):
    total = sum(m["us"] for m in ms)
    head = f"\n{'block':<18}{'time':>10}{'share':>8}"
    print(head + ("   previous     change" if prev else "") + "   limiter")
    for i, (lab, m) in enumerate(zip(labels, ms)):
        name, val = limiter(m)
        line = f"{lab:<18}{m['us']:>8.2f}us{100 * m['us'] / total:>7.0f}%"
        if prev:
            if i < len(prev):
                p = prev[i]["us"]
                line += f"   {p:>7.2f}us {100 * (m['us'] - p) / p:>+7.1f}%"
            else:
                line += " " * 21
        print(line + f"   {name} ({val:.0f}%)")
    for lab, m in zip(labels, ms):
        p = m["pct"]
        print(f"\n== {lab}: {m['us']:.2f} us")
        for k, v in p.items():
            print(f"   {k:<20}{v:6.1f} %  " + "#" * int(round(v / 4)))
        explained = max(p["IMC compute"], p["PPU busy"], p["memory bandwidth"])
        print(f"   {'control / loads':<20}{100 - explained:6.1f} %  (no unit explains this time)")
        notes = []
        if p["IMC waiting on PPU"] > 5:
            notes.append(f"the PPU back-pressures the IMC ({p['IMC waiting on PPU']:.0f}% stalled)")
        if p["PPU busy"] > p["IMC compute"] and p["PPU busy"] > 30:
            notes.append("the PPU is busier than the IMC: it sets the pace")
        if m["ppu_output"] > m["ppu_compute"] > 0:
            notes.append(f"PPU time is mostly output writes ({m['ppu_output'] / 1e3:.0f} ns vs "
                         f"{m['ppu_compute'] / 1e3:.0f} ns compute)")
        if p["memory bandwidth"] > 50:
            notes.append("memory bandwidth is the limit (DMA-bound)")
        if 100 - explained > 40:
            notes.append("most time is control or loads: register writes, polling, weight loads")
        for n in notes:
            print(f"   -> {n}")
        work = f"   work: {m['macs'] / 1e6:.2f} M MACs, {m['energy_nj']:.1f} nJ MAC energy, " \
               f"{m['mem_bytes'] / 1e3:.1f} kB memory traffic"
        if m["cpu_insts"] is not None:
            work += f", {m['cpu_insts']:.0f} CPU insts"
        if m["mmio"] is not None:
            work += f", {m['mmio']:.0f} register accesses"
        print(work)
        extra = [f"{k.replace('_', ' ')} {m[k]:.0f}"
                 for k in ("transpose_tiles", "softmax_rows", "finish_rows") if m[k]]
        if m["recip_err"]:
            extra.append(f"recip max rel err {m['recip_err']:.2e}")
        if extra:
            print("   " + ", ".join(extra))
        buf = (f"   buffer: load {m['buf_load']:.0f} B, weight read {m['buf_wgt_read']:.0f} B, "
               f"transpose {m['transpose_bytes']:.0f} B")
        if m["buf_high"] is not None:
            buf += f", high water {int(m['buf_high']):#x}"
        print(buf)
        if m["overlap"] is not None:
            print(f"   channels: compute busy {m['compute_busy'] / 1e6:.2f} us, load busy "
                  f"{m['load_busy'] / 1e6:.2f} us, overlap {m['overlap'] / 1e6:.2f} us")


def style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def charts(labels, ms, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. Block time, limiter named on each bar
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(ms) + 1.2))
    y = list(range(len(ms)))[::-1]
    ax.barh(y, [m["us"] for m in ms], height=0.5, color=BLUE)
    for yi, m in zip(y, ms):
        name, val = limiter(m)
        ax.text(m["us"], yi, f"  {m['us']:.1f} µs · {name}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlabel("block time (µs)", color=INK2, fontsize=9)
    ax.set_title("Time per block", loc="left", color=INK, fontsize=11)
    ax.set_xlim(0, max(m["us"] for m in ms) * 1.6)
    style(ax)
    fig.tight_layout()
    p1 = os.path.join(outdir, "blocks_time.png")
    fig.savefig(p1, dpi=150, facecolor="white")

    # 2. Busy % per unit, one panel per block; the limiter's bar in orange
    units = list(ms[0]["pct"].keys()) + ["control / loads"]
    fig, axes = plt.subplots(1, len(ms), figsize=(3.2 * len(ms), 2.8), sharey=True)
    axes = axes if len(ms) > 1 else [axes]
    for ax, lab, m in zip(axes, labels, ms):
        p = dict(m["pct"])
        p["control / loads"] = 100 - max(p["IMC compute"], p["PPU busy"], p["memory bandwidth"])
        lim = limiter(m)[0]
        yy = list(range(len(units)))[::-1]
        ax.barh(yy, [p[u] for u in units], height=0.55,
                color=[ORANGE if u == lim else BLUE for u in units])
        for yi, u in zip(yy, units):
            ax.text(p[u] + 2, yi, f"{p[u]:.0f}%", va="center", fontsize=8, color=INK)
        ax.set_yticks(yy, units)
        ax.set_xlim(0, 115)
        ax.set_title(f"{lab}  ({m['us']:.1f} µs)", loc="left", color=INK, fontsize=10)
        style(ax)
    axes[0].set_xlabel("% of block time busy (orange = limiter)", color=INK2, fontsize=9)
    fig.tight_layout()
    p2 = os.path.join(outdir, "blocks_busy.png")
    fig.savefig(p2, dpi=150, facecolor="white")
    return p1, p2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stats", help="stats.txt (or the m5out folder)")
    ap.add_argument("--labels", nargs="*", default=DEFAULT_LABELS, help="one name per dump")
    ap.add_argument("--include-last", action="store_true", help="keep the last dump (the check)")
    ap.add_argument("--mem-bw-gib", type=float, default=None,
                    help="override the memory peak in GiB/s (default: read from the run's config.ini)")
    ap.add_argument("--compare", default=None,
                    help="a previous run's stats.txt (or m5out folder): per-block time change")
    args = ap.parse_args()

    def mem_peak(path):
        """Memory peak in B/s: --mem-bw-gib, else the run's own config.ini ([system.sram] bandwidth
        is stored in ticks per byte, rounded to an integer: '30GB/s' -> 31 -> 32.3 GB/s)."""
        if args.mem_bw_gib is not None:
            return args.mem_bw_gib * 2 ** 30
        ini = os.path.join(os.path.dirname(os.path.abspath(path)), "config.ini")
        section, freq = None, 1e12
        try:
            with open(ini) as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("["):
                        section = line
                    elif section == "[system.sram]" and line.startswith("bandwidth="):
                        return freq / float(line.split("=", 1)[1])
        except OSError:
            pass
        raise SystemExit(f"no memory bandwidth in {ini}: pass --mem-bw-gib")

    def load(arg):
        path = os.path.join(arg, "stats.txt") if os.path.isdir(arg) else arg
        dumps = parse(path)
        if not dumps:
            raise SystemExit(f"no stats dumps in {path}")
        if not args.include_last and len(dumps) > 1:
            dumps = dumps[:-1]
        peak = mem_peak(path)
        print(f"{path}: memory peak {peak / 1e9:.1f} GB/s")
        return path, [block_metrics(d, peak) for d in dumps]

    path, ms = load(args.stats)
    prev = load(args.compare)[1] if args.compare else None
    labels = (args.labels + [f"block {i + 1}" for i in range(len(ms))])[:len(ms)]

    report(labels, ms, prev)
    try:
        p1, p2 = charts(labels, ms, os.path.dirname(os.path.abspath(path)))
        print(f"\ncharts: {p1}\n        {p2}")
    except ImportError:
        print("\n(matplotlib not installed: text report only)")


if __name__ == "__main__":
    main()
