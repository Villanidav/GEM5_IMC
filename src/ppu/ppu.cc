#include "ppu/ppu.hh"

#include <algorithm>
#include <cmath>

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

/**
 * 1 / sum ~= y * 2^-(15 + e), y in Q15, sum > 0. sum = x * 2^e with x in [1, 2) (Q15); the
 * seed y0 = 1 / x at the middle of x's 1/64 interval (a 64-entry ROM: 128 / (129 + 2i) in
 * Q15), then one Newton step y = y0 (2 - x y0).
 */
int64_t
recip(int64_t sum, int &e)
{
    e = 63 - __builtin_clzll((unsigned long long)sum);
    int64_t x = e <= 15 ? sum << (15 - e) : sum >> (e - 15);
    int64_t i = (x >> 9) & 63;
    int64_t y0 = (((int64_t)1 << 22) + (129 + 2 * i) / 2) / (129 + 2 * i);
    int64_t xy = (x * y0) >> 15;
    return (y0 * (((int64_t)1 << 16) - xy)) >> 15;
}

} // anonymous namespace

PPU::PPU(const Params &p)
    : BasicPioDevice(p, 0x200),
      lanes(p.lanes),
      requantExtra(p.requant_extra),
      ropeExtra(p.rope_extra),
      smExtra(p.sm_extra),
      recipLatency(p.recip_latency),
      rowBufRows(p.row_buf_rows),
      ropeCos(p.rope_cos.begin(), p.rope_cos.end()),
      ropeSin(p.rope_sin.begin(), p.rope_sin.end()),
      computeEvent([this] { computeDone(); }, name()),
      writeEvent([this] { writeDone(); }, name()),
      stats(this)
{
    for (int i = 0; i < 256; i++)
        expLut[i] = (uint8_t)std::floor(127.0 * std::exp(-i / 16.0) + 0.5);
}

PPU::PPUStats::PPUStats(statistics::Group *parent)
    : statistics::Group(parent),
      busyTicks(this, "busy_ticks", "Ticks from job start to output written, summed over jobs"),
      computeTicks(this, "compute_ticks", "Ticks from job start to compute done, summed over jobs"),
      outputTicks(this, "output_ticks", "Ticks writing the outputs into the activation buffer"),
      softmaxRows(this, "softmax_rows", "MODE 2 score rows (P row + sum written)"),
      finishRows(this, "finish_rows", "MODE 3 output rows (P @ V divided by the row sum)")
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
      case 0x40: rowChunks = data; break;
      case 0x48: smMask = data; break;
      case 0x50: smPrefix = data; break;
      case 0x58: smActBase = data; break;
      case 0x60: sumDst = data; break;
      case 0x68: smTokens = data; break;
      case 0x70: multAtt = (int64_t)data; break;
      case 0x78: headStride = data; break;
      default:
        if (offset >= 0x100 && offset < 0x100 + 8 * cRow.size())
            cRow[(offset - 0x100) / 8] = (int64_t)data;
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
    if (mode == 2) {
        pushChunk(results, token);
        return;
    }
    Job job;
    job.token = token;
    job.pos = posBase + token;
    job.dst = outAddr(token);
    // copy the first N results into the job's accumulator
    job.acc.assign(results.begin(), results.begin() + numElems);
    enqueue(std::move(job));
}

// Row r's output: DST + r * OUT_STRIDE, or with HEAD_STRIDE, token r % SM_TOKENS of head
// r / SM_TOKENS at DST + token * OUT_STRIDE + head * HEAD_STRIDE
Addr
PPU::outAddr(uint64_t row) const
{
    if (headStride == 0)
        return dst + row * outStride;
    panic_if(smTokens == 0, "%s: HEAD_STRIDE needs SM_TOKENS", name());
    return dst + (row % smTokens) * outStride + (row / smTokens) * headStride;
}

/**
 * MODE 2: IMC run `run` is chunk run % ROW_CHUNKS of score row run / ROW_CHUNKS. The chunks
 * fill the row in order and the max is taken as they arrive; the full row becomes a job.
 */
void
PPU::pushChunk(const std::vector<int32_t> &results, uint64_t run)
{
    panic_if(rowChunks == 0 || smTokens == 0, "%s: MODE 2 needs ROW_CHUNKS and SM_TOKENS",
             name());
    uint64_t row = run / rowChunks, k = run % rowChunks;
    if (k == 0) {
        panic_if(rowChunks * numElems > rowBufSlots, "%s: ROW_CHUNKS x N = %d, a row buffer "
                 "holds %d", name(), rowChunks * numElems, rowBufSlots);
        panic_if(rowsHeld >= rowBufRows, "%s: row %d with no free row buffer", name(), row);
        rowsHeld++;
        filling = Job();
        filling.token = row;
        filling.dst = outAddr(row);
        filling.acc.resize(rowChunks * numElems);
    }
    for (uint64_t i = 0; i < numElems; i++) {
        uint64_t s = k * numElems + i;
        filling.acc[s] = results[i];
        if (valid(row, s))
            filling.max = std::max(filling.max, results[i]);
    }
    if (k + 1 == rowChunks)
        enqueue(std::move(filling));
}

bool
PPU::canAccept(uint64_t token) const
{
    // MODE 2: the first chunk of a row needs a free row buffer
    if (mode != 2 || rowChunks == 0)
        return true;
    return token % rowChunks != 0 || rowsHeld < rowBufRows;
}

// Keys seen by a row: the prefix, plus (self) the action keys up to its own token
bool
PPU::valid(uint64_t row, uint64_t slot) const
{
    if (slot < smPrefix)
        return true;
    uint64_t t = row % smTokens;
    return smMask == 0 && slot >= smActBase && slot <= smActBase + t;
}

void
PPU::enqueue(Job job)
{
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
      case 2: inputReady = softmax(); break;
      case 3: inputReady = finish(); break;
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
      // the max of the last chunk, then exp + sum over the whole row
      case 2: return Cycles(sweep + (rowChunks * numElems + lanes - 1) / lanes + smExtra);
      case 3: return Cycles(sweep + recipLatency);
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

/**
 * MODE 2: softmax numerators of one score row, over its valid keys (the others are 0):
 *   d = min(((max - S) * C_ROW[head] * 16) >> 28, 255)
 *   P = exp_lut[d]  (0..127),  sum = sum of P
 * The division by the sum is left to the P @ V output.
 */
Tick
PPU::softmax()
{
    uint64_t head = cur.token / smTokens;
    panic_if(head >= cRow.size(), "%s: row %d needs C_ROW[%d]", name(), cur.token, head);
    __int128 c = cRow[head];

    out.assign(cur.acc.size(), 0);
    rowSum = 0;
    for (uint64_t s = 0; s < cur.acc.size(); s++) {
        if (!valid(cur.token, s))
            continue;
        __int128 d = ((cur.max - (__int128)cur.acc[s]) * c * 16) >> 28;
        out[s] = expLut[std::min<__int128>(d, 255)];
        rowSum += out[s];
    }
    return 0; // nothing to read
}

/**
 * MODE 3: one row of P @ V divided by its softmax sum (MODE 2 wrote it to SUM_DST).
 * 1 / sum ~= y * 2^-(15 + e) (recip), MULT_ATT = s_v / s_att in Q20; P's 1/127 cancels
 * with the sum's:
 *   y[j] = clamp((acc[j] * MULT_ATT * y + 2^(sh - 1)) >> sh),  sh = 20 + 15 + e
 */
Tick
PPU::finish()
{
    uint8_t raw[4];
    Tick ready = imc->actRead(sumDst + 4 * cur.token, raw, 4);
    int64_t sum = le32(raw);
    panic_if(sum <= 0, "%s: row %d has sum %d (run MODE 2 first)", name(), cur.token, sum);

    int e = 0;
    int64_t y = recip(sum, e);
    int sh = 20 + 15 + e;
    out.resize(numElems);
    for (uint64_t j = 0; j < numElems; j++)
        out[j] = clamp8(((__int128)cur.acc[j] * multAtt * y + ((__int128)1 << (sh - 1))) >> sh);
    return ready;
}

void
PPU::computeDone()
{
    outputStartTick = curTick();
    stats.computeTicks += curTick() - startTick;
    Tick done = imc->actWrite(cur.dst, out.data(), out.size());
    if (mode == 2) {
        uint8_t raw[4] = {(uint8_t)rowSum, (uint8_t)(rowSum >> 8), (uint8_t)(rowSum >> 16),
                          (uint8_t)(rowSum >> 24)};
        done = std::max(done, imc->actWrite(sumDst + 4 * cur.token, raw, 4));
        stats.softmaxRows++;
    }
    if (mode == 3)
        stats.finishRows++;
    schedule(writeEvent, done);
}

void
PPU::writeDone()
{
    stats.busyTicks += curTick() - startTick;
    stats.outputTicks += curTick() - outputStartTick;
    jobsDone++;
    if (mode == 2) {
        rowsHeld--;
        imc->ppuReady();
    }

    if (pending.empty()) {
        busy = false;
        return;
    }
    Job next = std::move(pending.front());
    pending.pop_front();
    startJob(std::move(next));
}

} // namespace gem5
