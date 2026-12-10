#include "ppu/ppu.hh"

#include <algorithm>

#include "base/trace.hh"
#include "debug/PPU.hh"
#include "imc_acc_model/IMC_DMA_Engine.hh"
#include "mem/packet.hh"
#include "mem/packet_access.hh"

namespace gem5
{

namespace
{

int32_t
le32(const uint8_t *b)
{
    return (int32_t)((uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 |
                     (uint32_t)b[3] << 24);
}

uint8_t
clamp8(__int128 v)
{
    return (uint8_t)(int8_t)(v > 127 ? 127 : (v < -128 ? -128 : v));
}

} // anonymous namespace

PPU::PPU(const Params &p)
    : BasicPioDevice(p, 0x200),
      lanes(p.lanes),
      requantExtra(p.requant_extra),
      ropeExtra(p.rope_extra),
      ropeCos(p.rope_cos.begin(), p.rope_cos.end()),
      ropeSin(p.rope_sin.begin(), p.rope_sin.end()),
      computeEvent([this] { computeDone(); }, name()),
      writeEvent([this] { writeDone(); }, name()),
      stats(this)
{
}

PPU::PPUStats::PPUStats(statistics::Group *parent)
    : statistics::Group(parent),
      busyTicks(this, "busy_ticks", "Ticks from job start to output written, summed over jobs"),
      computeTicks(this, "compute_ticks", "Ticks from job start to compute done, summed over jobs"),
      outputTicks(this, "output_ticks", "Ticks writing the outputs into the activation buffer")
{
}

// =============================================================================
//                            PIO INTERFACE (CPU SIDE)
// =============================================================================

Tick
PPU::read(PacketPtr pkt)
{
    Addr offset = pkt->getAddr() - pioAddr;
    pkt->setLE<uint64_t>(offset == 0x20 ? jobsDone : 0);
    pkt->makeAtomicResponse();
    return pioDelay;
}

Tick
PPU::write(PacketPtr pkt)
{
    Addr offset = pkt->getAddr() - pioAddr;
    uint64_t data = pkt->getLE<uint64_t>();

    switch (offset) {
      case 0x00: mode = data; break;
      case 0x08: numElems = data; break;
      case 0x10: dst = data; break;
      case 0x18: outStride = data; break;
      case 0x20: jobsDone = 0; break; // a new CMD 3 follows
      case 0x28: sxSrc = data; break;
      case 0x30: invSout = (int64_t)data; break;
      case 0x38: posBase = data; break;
    }

    pkt->makeAtomicResponse();
    return pioDelay;
}

void
PPU::setChannelScales(const std::vector<uint8_t> &bytes)
{
    chanScale.resize(bytes.size() / 4);
    for (size_t c = 0; c < chanScale.size(); c++)
        chanScale[c] = le32(&bytes[4 * c]);
}

// =============================================================================
//                            JOBS
// =============================================================================

// called by the engine when a result is ready to be pushed to the PPU (CMD 3)
void
PPU::pushResults(const std::vector<int32_t> &results, uint64_t token)
{
    panic_if(results.size() < numElems, "%s: %d results, N = %d", name(), results.size(),
             numElems);
    Job job;
    job.token = token;
    job.pos = posBase + token;
    job.dst = dst + token * outStride; // fixed now: the CPU may set DST for the next CMD 3
    // copy the first N results into the job's accumulator
    job.acc.assign(results.begin(), results.begin() + numElems);

    if (busy)
        pending.push_back(std::move(job));
    else
        startJob(std::move(job));
}

void
PPU::startJob(Job job)
{
    panic_if(!imc, "%s: not connected to an IMC (system.imc.ppu)", name());
    busy = true;
    cur = std::move(job);
    startTick = curTick();
    DPRINTF(PPU, "start: token %d, mode %d, N %d, dst %#x\n", cur.token, mode, numElems,
            cur.dst);

    Tick inputReady;
    switch (mode) {
      case 0: inputReady = requant(); break;
      case 1: inputReady = rope(); break;
      default: panic("%s: unknown MODE %d", name(), mode);
    }
    schedule(computeEvent, std::max(clockEdge(), inputReady) + cyclesToTicks(computeCycles()));
}

// returns cycles to compute the job
Cycles
PPU::computeCycles() const
{
    uint64_t sweep = (numElems + lanes - 1) / lanes; // one pass over the N values
    switch (mode) {
      case 1: return Cycles(sweep + ropeExtra);
      default: return Cycles(sweep + requantExtra);
    }
}

/**
 * Token t's accumulators in units of s_out, with real scales (gen_attn_layer.py does the
 * same steps):
 *   SXO  = (SX[t] * INV_SOUT + 2^15) >> 16      s_x[t] / s_out, Q24
 *   MULT = (SXO * SW[c] + 2^27) >> 28           s_x[t] s_w[c] / s_out, Q20
 *   v[c] = acc[c] * MULT                        Q20, not rounded yet
 */
Tick
PPU::scale(std::vector<__int128> &v)
{
    panic_if(chanScale.size() < numElems, "%s: %d channel scales, N = %d", name(),
             chanScale.size(), numElems);

    uint8_t raw[4];
    Tick ready = imc->actRead(sxSrc + 4 * cur.token, raw, 4); // SX[t]
    __int128 sxo = ((__int128)le32(raw) * invSout + (1 << 15)) >> 16;

    v.resize(numElems);
    for (uint64_t c = 0; c < numElems; c++) {
        __int128 mult = (sxo * chanScale[c] + (1 << 27)) >> 28;
        v[c] = cur.acc[c] * mult;
    }
    return ready;
}

// MODE 0: y = clamp((v + 2^19) >> 20)
Tick
PPU::requant()
{
    std::vector<__int128> v;
    Tick ready = scale(v);

    out.resize(numElems);
    for (uint64_t c = 0; c < numElems; c++)
        out[c] = clamp8((v[c] + (1 << 19)) >> 20);
    return ready;
}

/**
 * MODE 1: requant + RoPE at the job's position. Channel i is paired with i + N/2, and the
 * scaled values are rotated before the single rounding (Q20 x Q14 = Q34):
 *   y[i]       = clamp((v[i] cos - v[i + N/2] sin + 2^33) >> 34)
 *   y[i + N/2] = clamp((v[i + N/2] cos + v[i] sin + 2^33) >> 34)
 */
Tick
PPU::rope()
{
    uint64_t half = numElems / 2;
    uint64_t row = cur.pos * half; // the position's row in the tables
    panic_if(row + half > ropeCos.size(), "%s: RoPE position %d outside the tables",
             name(), cur.pos);

    std::vector<__int128> v;
    Tick ready = scale(v);

    __int128 rnd = (__int128)1 << 33;
    out.resize(numElems);
    for (uint64_t i = 0; i < half; i++) {
        __int128 c = ropeCos[row + i], s = ropeSin[row + i];
        out[i] = clamp8((v[i] * c - v[i + half] * s + rnd) >> 34);
        out[i + half] = clamp8((v[i + half] * c + v[i] * s + rnd) >> 34);
    }
    return ready;
}

void
PPU::computeDone()
{
    outputStartTick = curTick();
    stats.computeTicks += curTick() - startTick;
    schedule(writeEvent, imc->actWrite(cur.dst, out.data(), out.size()));
}

void
PPU::writeDone()
{
    stats.busyTicks += curTick() - startTick;
    stats.outputTicks += curTick() - outputStartTick;
    jobsDone++;

    if (pending.empty()) {
        busy = false;
        return;
    }
    Job next = std::move(pending.front());
    pending.pop_front();
    startJob(std::move(next));
}

} // namespace gem5
