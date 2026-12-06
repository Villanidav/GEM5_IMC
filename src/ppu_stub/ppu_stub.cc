#include "ppu_stub/ppu_stub.hh"

#include <algorithm>
#include <cmath>
#include <utility>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/PPUStub.hh"
#include "imc_acc_model/IMC_DMA_Engine.hh"
#include "mem/packet.hh"
#include "mem/packet_access.hh"

namespace gem5
{

namespace
{
// Register offsets
constexpr Addr REG_SRC = 0x00;
constexpr Addr REG_DST = 0x08;
constexpr Addr REG_N = 0x10;
constexpr Addr REG_MODE = 0x18;
constexpr Addr REG_MULT = 0x20;
constexpr Addr REG_SHIFT = 0x28;
constexpr Addr REG_CMD = 0x30;
constexpr Addr REG_STATUS = 0x38;
constexpr Addr REG_OUT_STRIDE = 0x40;
constexpr Addr REG_CHAIN = 0x48;
constexpr Addr REG_OUT_TO_ACTBUF = 0x50;
constexpr Addr REG_POS_BASE = 0x58;
constexpr Addr REG_ROW_CHUNKS = 0x60;
constexpr Addr REG_SM_MASK = 0x68;
constexpr Addr REG_SM_PREFIX = 0x70;
constexpr Addr REG_SM_KEYS = 0x78;
constexpr Addr REG_SUM_DST = 0x80;
constexpr Addr REG_JOBS_DONE = 0x88;  // read-only; reset by a CHAIN write
constexpr Addr REG_SM_TOKENS = 0x90;
constexpr Addr REG_OUT_HEAD_STRIDE = 0x98;
constexpr Addr REG_SM_HEAD_BASE = 0xA0;
constexpr Addr REG_SM_ACT_BASE = 0xA8;
constexpr Addr REG_SCALE_MODE = 0xB0;
constexpr Addr REG_SX_SRC = 0xB8;
constexpr Addr REG_INV_SOUT = 0xC0;
constexpr Addr REG_C_ROW = 0x100;    // 16 x 8 B
constexpr int SX_Q = 24;             // SX[t], SW[c]: Q24
constexpr int INV_Q = 16;            // INV_SOUT: Q16
constexpr int MULT_Q = 20;           // MULT_c: Q20 (as the MULT register)

constexpr uint64_t MODE_REQUANT = 0;
constexpr uint64_t MODE_SILU = 1;
constexpr uint64_t MODE_ROPE = 2;
constexpr uint64_t MODE_SOFTMAX = 3;
constexpr uint64_t MODE_FINISH = 4;
constexpr uint64_t SM_MASK_SELF = 0;   // prefix + action keys 0..t
constexpr uint64_t SM_MASK_CROSS = 1;  // prefix only
constexpr int ROPE_Q = 14;  // cos/sin tables in Q14
constexpr int RECIP_Q = 15; // reciprocal mantissa in Q15

constexpr uint64_t MAX_ELEMS = 16384;  // keeps the DMA buffers bounded

std::vector<int8_t>
toLut(const std::vector<int> &v)
{
    return std::vector<int8_t>(v.begin(), v.end());
}

std::vector<uint8_t>
toU8(const std::vector<int> &v)
{
    return std::vector<uint8_t>(v.begin(), v.end());
}

std::vector<int16_t>
toI16(const std::vector<int> &v)
{
    return std::vector<int16_t>(v.begin(), v.end());
}

int8_t
clamp8(int64_t v)
{
    return (int8_t)(v > 127 ? 127 : (v < -128 ? -128 : v));
}

/**
 * Integer reciprocal: 1 / sigma ~= y * 2^-(15 + e), y in Q15, sigma > 0.
 * sigma = x * 2^e with x in [1, 2) (Q15); seed y0 = 1 / x at the midpoint of x's 1/64 interval
 * (a 64-entry ROM: 128 / (129 + 2i) in Q15), then one Newton step y1 = y0 (2 - x y0).
 * gen_attn_kv.py implements the same integer steps.
 */
int64_t
recipQ15(int64_t sigma, int &e)
{
    e = 63 - __builtin_clzll((unsigned long long)sigma);
    const int64_t x = e <= RECIP_Q ? sigma << (RECIP_Q - e) : sigma >> (e - RECIP_Q);
    const int64_t i = (x >> (RECIP_Q - 6)) & 63;
    const int64_t y0 = ((int64_t(1) << 22) + (129 + 2 * i) / 2) / (129 + 2 * i);
    const int64_t xy = (x * y0) >> RECIP_Q;
    return (y0 * ((int64_t(1) << (RECIP_Q + 1)) - xy)) >> RECIP_Q;
}
} // anonymous namespace

PPUStub::PPUStub(const Params &p)
    : DmaDevice(p),
      pioAddr(p.pio_addr),
      pioDelay(p.pio_latency),
      lanes(p.lanes),
      siluLut(toLut(p.silu_lut)),
      expLut(toU8(p.exp_lut)),
      ropeCos(toI16(p.rope_cos)),
      ropeSin(toI16(p.rope_sin)),
      ropeHalf(p.rope_half),
      rowBufRows(p.row_buf_rows),
      inFifoEntries(p.in_fifo_entries),
      rowBufSlots(p.row_buf_slots),
      requantExtra(p.requant_extra),
      siluExtra(p.silu_extra),
      ropeExtra(p.rope_extra),
      smSweeps(p.sm_sweeps),
      smExtra(p.sm_extra),
      recipLatency(p.recip_latency),
      readEvent([this] { readDone(); }, name() + ".readEvent"),
      computeEvent([this] { computeDone(); }, name() + ".computeEvent"),
      writeEvent([this] { writeDone(); }, name() + ".writeEvent"),
      stats(this)
{
    fatal_if(lanes == 0, "%s: lanes must be > 0", name());
    fatal_if(smSweeps == 0, "%s: sm_sweeps must be > 0", name());
    fatal_if(rowBufRows == 0, "%s: row_buf_rows must be > 0", name());
    fatal_if(rowBufSlots == 0, "%s: row_buf_slots must be > 0", name());
    fatal_if(!siluLut.empty() && siluLut.size() != 256,
             "%s: silu_lut must have 256 entries (has %d)", name(), siluLut.size());
    fatal_if(!expLut.empty() && expLut.size() != 256,
             "%s: exp_lut must have 256 entries (has %d)", name(), expLut.size());
    fatal_if(ropeCos.size() != ropeSin.size(), "%s: rope_cos and rope_sin differ in size", name());
    fatal_if(!ropeCos.empty() && (ropeHalf == 0 || ropeCos.size() % ropeHalf != 0),
             "%s: rope tables (%d entries) must be positions x rope_half (%d)",
             name(), ropeCos.size(), ropeHalf);
}

PPUStub::PPUStats::PPUStats(statistics::Group *parent)
    : statistics::Group(parent),
      elementsProcessed(this, "elements_processed", "Output elements written"),
      commands(this, "commands", "Completed PPU jobs"),
      directJobs(this, "direct_jobs", "Jobs whose input came directly from the IMC (no DMA read)"),
      actBufJobs(this, "actbuf_jobs", "Jobs whose output went to the IMC activation buffer (no DMA write)"),
      busyTicks(this, "busy_ticks", "Ticks from job start to done, summed over jobs"),
      computeTicks(this, "compute_ticks", "Ticks from input available to compute done (mode latency)"),
      outputTicks(this, "output_ticks", "Ticks from compute done to output written (DMA or act buffer)"),
      softmaxRows(this, "softmax_rows", "MODE 3 rows (P row + sum written)"),
      softmaxMasked(this, "softmax_masked",
                    "MODE 3: masked slots among the filled ones (ROW_CHUNKS x N per row)"),
      finishRows(this, "finish_rows", "MODE 4 rows (P @ V row divided by its sum)"),
      recipMaxRelErr(this, "recip_max_rel_err",
                     "MODE 4: max relative error of the integer 1/sum vs a float 1/sum"),
      chanScaleBytes(this, "chan_scale_bytes",
                     "Per-channel weight scales (SW) received with the weight tiles"),
      sxReadBytes(this, "sx_read_bytes", "Per-token input scales (SX) read from the activation buffer"),
      queuePushes(this, "queue_pushes", "Jobs handed to the PPU, per mode"),
      queueMaxDepth(this, "queue_max_depth",
                    "Deepest input queue (jobs waiting while the PPU is busy), per mode"),
      queueDepthSum(this, "queue_depth_sum",
                    "Queue depth after each push, summed (mean depth = sum / pushes), per mode")
{
    const char *names[] = {"requant", "silu", "rope", "softmax", "finish"};
    for (statistics::Vector *v : {&queuePushes, &queueMaxDepth, &queueDepthSum}) {
        v->init(5);
        for (int i = 0; i < 5; i++)
            v->subname(i, names[i]);
    }
}

void
PPUStub::loadChannelScales(const uint8_t *data, uint64_t bytes)
{
    fatal_if(bytes % 4, "%s: channel scales must be INT32 (%d bytes)", name(), bytes);
    chanScale.resize(bytes / 4);
    for (uint64_t i = 0; i < bytes / 4; i++)
        chanScale[i] = (int32_t)((uint32_t)data[4 * i] | ((uint32_t)data[4 * i + 1] << 8) |
                                 ((uint32_t)data[4 * i + 2] << 16) | ((uint32_t)data[4 * i + 3] << 24));
    stats.chanScaleBytes += bytes;
}

Cycles
PPUStub::computeCycles(uint64_t m, uint64_t n) const
{
    uint64_t sweep = (n + lanes - 1) / lanes;  // one pass over n elements
    switch (m) {
      case MODE_REQUANT: return Cycles(sweep + requantExtra);
      case MODE_SILU: return Cycles(sweep + siluExtra);
      case MODE_ROPE: return Cycles(sweep + ropeExtra);
      case MODE_SOFTMAX: return Cycles(smSweeps * sweep + smExtra);
      case MODE_FINISH: return Cycles(sweep + recipLatency);
      default: return Cycles(sweep);
    }
}

void
PPUStub::startup()
{
    DmaDevice::startup();
    inform("%s: %d lanes, clock %d ticks (%.3f ns); compute latency per job in PPU cycles:\n"
           "    MODE 0 requant         ceil(N/%d) + %d\n"
           "    MODE 1 requant + SiLU  ceil(N/%d) + %d\n"
           "    MODE 2 requant + RoPE  ceil(N/%d) + %d   (N = 64: %d cycles)\n"
           "    MODE 3 softmax row     %d * ceil(n/%d) + %d, n = ROW_CHUNKS x N "
           "(n = 256: %d, n = 192: %d; %d row buffers)\n"
           "    MODE 4 finish          ceil(N/%d) + %d   (N = 64: %d cycles)",
           name(), lanes, clockPeriod(), clockPeriod() / 1000.0,
           lanes, requantExtra, lanes, siluExtra,
           lanes, ropeExtra, (uint64_t)computeCycles(MODE_ROPE, 64),
           smSweeps, lanes, smExtra, (uint64_t)computeCycles(MODE_SOFTMAX, 256),
           (uint64_t)computeCycles(MODE_SOFTMAX, 192), rowBufRows,
           lanes, recipLatency, (uint64_t)computeCycles(MODE_FINISH, 64));
}

AddrRangeList
PPUStub::getAddrRanges() const
{
    return {RangeSize(pioAddr, 0x200)};
}

// Same formula as requant() in the C test programs:
// clamp((acc * mult + 2^(shift-1)) >> shift, -128, 127), 64-bit, arithmetic shift
int8_t
PPUStub::requant(int32_t acc) const
{
    int64_t v = (int64_t)acc * mult + ((int64_t)1 << (shift - 1));
    v >>= shift;
    if (v > 127) v = 127;
    if (v < -128) v = -128;
    return (int8_t)v;
}

// =============================================================================
//                            PIO INTERFACE (CPU SIDE)
// =============================================================================

Tick
PPUStub::read(PacketPtr pkt)
{
    panic_if(pkt->getSize() != 8, "%s: only 64-bit register accesses", name());
    Addr offset = pkt->getAddr() - pioAddr;
    uint64_t val = 0;
    switch (offset) {
      case REG_SRC: val = srcAddr; break;
      case REG_DST: val = dstAddr; break;
      case REG_N: val = numElems; break;
      case REG_MODE: val = mode; break;
      case REG_MULT: val = (uint64_t)mult; break;
      case REG_SHIFT: val = shift; break;
      case REG_STATUS: val = (busy ? 1 : 0) | (done ? 2 : 0); break;
      case REG_OUT_STRIDE: val = outStride; break;
      case REG_CHAIN: val = chain ? 1 : 0; break;
      case REG_OUT_TO_ACTBUF: val = outToActBuf ? 1 : 0; break;
      case REG_POS_BASE: val = posBase; break;
      case REG_ROW_CHUNKS: val = rowChunks; break;
      case REG_SM_MASK: val = smMask; break;
      case REG_SM_PREFIX: val = smPrefix; break;
      case REG_SM_KEYS: val = smKeys; break;
      case REG_SUM_DST: val = sumDst; break;
      case REG_JOBS_DONE: val = jobsDone; break;
      case REG_SM_TOKENS: val = smTokens; break;
      case REG_OUT_HEAD_STRIDE: val = outHeadStride; break;
      case REG_SM_HEAD_BASE: val = smHeadBase; break;
      case REG_SM_ACT_BASE: val = smActBase; break;
      case REG_SCALE_MODE: val = scaleMode; break;
      case REG_SX_SRC: val = sxSrc; break;
      case REG_INV_SOUT: val = (uint64_t)invSout; break;
      default:
        if (offset >= REG_C_ROW && offset < REG_C_ROW + 8 * N_CROW)
            val = (uint64_t)cRow[(offset - REG_C_ROW) / 8];
        break;
    }
    pkt->setLE<uint64_t>(val);
    pkt->makeAtomicResponse();
    return pioDelay;
}

Tick
PPUStub::write(PacketPtr pkt)
{
    panic_if(pkt->getSize() != 8, "%s: only 64-bit register accesses", name());
    Addr offset = pkt->getAddr() - pioAddr;
    uint64_t data = pkt->getLE<uint64_t>();

    switch (offset) {
      case REG_SRC: srcAddr = data; break;
      case REG_DST: dstAddr = data; break;
      case REG_N: numElems = data; break;
      case REG_MODE: mode = data; break;
      case REG_MULT: mult = (int64_t)data; break;
      case REG_SHIFT: shift = data; break;
      case REG_OUT_STRIDE: outStride = data; break;
      case REG_CHAIN:
        chain = (data != 0);
        jobsDone = 0;  // the CPU waits for JOBS_DONE = rows of this chain
        break;
      case REG_OUT_TO_ACTBUF: outToActBuf = (data != 0); break;
      case REG_POS_BASE: posBase = data; break;
      case REG_ROW_CHUNKS: rowChunks = data; break;
      case REG_SM_MASK: smMask = data; break;
      case REG_SM_PREFIX: smPrefix = data; break;
      case REG_SM_KEYS: smKeys = data; break;
      case REG_SUM_DST: sumDst = data; break;
      case REG_SM_TOKENS: smTokens = data; break;
      case REG_OUT_HEAD_STRIDE: outHeadStride = data; break;
      case REG_SM_HEAD_BASE: smHeadBase = data; break;
      case REG_SM_ACT_BASE: smActBase = data; break;
      case REG_SCALE_MODE: scaleMode = data; break;
      case REG_SX_SRC: sxSrc = data; break;
      case REG_INV_SOUT: invSout = (int64_t)data; break;
      case REG_CMD:
        if (data == 1 && !busy) {
            Job job;
            job.src = srcAddr;
            job.dst = dstAddr;
            job.toActBuf = outToActBuf;
            job.pos = posBase;
            startJob(std::move(job));
        }
        break;
      default:
        if (offset >= REG_C_ROW && offset < REG_C_ROW + 8 * N_CROW)
            cRow[(offset - REG_C_ROW) / 8] = (int64_t)data;
        break;
    }

    pkt->makeAtomicResponse();
    return pioDelay;
}

// =============================================================================
//                            JOBS (CMD 1 and chained)
// =============================================================================

Addr
PPUStub::outAddr(uint64_t row) const
{
    if (!smTokens)
        return dstAddr + row * outStride;
    return dstAddr + (row % smTokens) * outStride + (row / smTokens) * outHeadStride;
}

void
PPUStub::chainNotify(Addr accAddr, uint64_t token)
{
    fatal_if(!chain, "%s: notified by the IMC but CHAIN is not enabled", name());
    Job job;
    job.src = accAddr;
    job.dst = outAddr(token);  // fixed now: later DST writes do not affect it
    job.toActBuf = outToActBuf;
    job.pos = posBase + tokenOf(token);
    job.row = token;
    enqueue(std::move(job));
}

void
PPUStub::chainPushResults(const std::vector<int32_t> &results, uint64_t token)
{
    fatal_if(!chain, "%s: results pushed by the IMC but CHAIN is not enabled", name());
    if (mode == MODE_SOFTMAX) {
        pushSoftmaxChunk(results, token);
        return;
    }
    Job job;
    job.direct = true;
    job.data = results;         // copy: the IMC reuses its output buffer
    job.dst = outAddr(token);   // fixed now: later DST writes do not affect it
    job.toActBuf = outToActBuf;
    job.pos = posBase + tokenOf(token);
    job.row = token;
    enqueue(std::move(job));
}

bool
PPUStub::chainCanAccept(uint64_t token) const
{
    // MODE 0..2, 4: a job starts at once if the PPU is idle, else it needs a free input FIFO
    // entry (in_fifo_entries; 0 = unlimited)
    if (mode != MODE_SOFTMAX)
        return inFifoEntries == 0 || !busy || pending.size() < inFifoEntries;
    const uint64_t chunks = rowChunks ? rowChunks : 1;
    return token % chunks != 0 || rowsOccupied < rowBufRows;
}

void
PPUStub::pushSoftmaxChunk(const std::vector<int32_t> &results, uint64_t token)
{
    fatal_if(rowChunks == 0, "%s: MODE 3 needs ROW_CHUNKS > 0", name());
    const uint64_t k = token % rowChunks;
    const uint64_t row = token / rowChunks;
    if (k == 0) {
        fatal_if(fillingActive, "%s: softmax row %d started before row %d was complete",
                 name(), row, filling.row);
        fatal_if(rowsOccupied >= rowBufRows,
                 "%s: softmax row %d with all %d row buffers held (the IMC must check "
                 "chainCanAccept)", name(), row, rowBufRows);
        fatal_if(rowChunks * numElems > rowBufSlots,
                 "%s: ROW_CHUNKS x N = %d exceeds the %d-slot row buffer",
                 name(), rowChunks * numElems, rowBufSlots);
        fatal_if(smKeys == 0 || smKeys > rowChunks * numElems || smPrefix > smKeys,
                 "%s: MODE 3 needs 0 < SM_PREFIX (%d) <= SM_KEYS (%d) <= ROW_CHUNKS x N (%d)",
                 name(), smPrefix, smKeys, rowChunks * numElems);
        fatal_if(smActBase && smActBase < smPrefix,
                 "%s: SM_ACT_BASE (%d) inside the prefix (%d keys)", name(), smActBase, smPrefix);
        rowsOccupied++;
        filling = Job();
        filling.direct = true;
        filling.toActBuf = outToActBuf;
        filling.row = row;
        filling.dst = outAddr(row);
        filling.data.assign(rowBufSlots, 0);
        fillingActive = true;
    } else {
        fatal_if(!fillingActive || filling.row != row,
                 "%s: softmax chunk %d of row %d out of order", name(), k, row);
    }
    fatal_if(results.size() < numElems, "%s: %d values pushed, N = %d",
             name(), results.size(), numElems);
    std::copy(results.begin(), results.begin() + numElems,
              filling.data.begin() + k * numElems);
    if (k + 1 == rowChunks) {
        fillingActive = false;
        enqueue(std::move(filling));
    }
}

void
PPUStub::enqueue(Job job)
{
    // Queue statistics per (live) MODE; the job's own mode is latched when it starts
    const uint64_t m = mode <= MODE_FINISH ? mode : 0;
    stats.queuePushes[m]++;
    if (busy) {
        pending.push_back(std::move(job));
        const double depth = pending.size();
        stats.queueDepthSum[m] += depth;
        if (depth > stats.queueMaxDepth[m].value())
            stats.queueMaxDepth[m] = depth;
    } else {
        startJob(std::move(job));
    }
}

void
PPUStub::startJob(Job job)
{
    job.mode = mode;
    fatal_if(numElems == 0 || numElems > MAX_ELEMS,
             "%s: N must be in 1..%d (is %d)", name(), MAX_ELEMS, numElems);
    fatal_if(shift < 1 || shift > 62, "%s: SHIFT must be in 1..62 (is %d)", name(), shift);
    fatal_if(mode > MODE_FINISH, "%s: MODE must be 0..4 (is %d)", name(), mode);
    fatal_if(mode == MODE_SILU && siluLut.empty(), "%s: MODE 1 needs silu_lut", name());
    fatal_if(mode == MODE_ROPE && ropeCos.empty(), "%s: MODE 2 needs rope_cos/rope_sin", name());
    fatal_if(mode == MODE_ROPE && numElems != 2 * (uint64_t)ropeHalf,
             "%s: MODE 2 needs N = 2 * rope_half = %d (is %d)", name(), 2 * ropeHalf, numElems);
    fatal_if(mode == MODE_ROPE && job.pos >= ropeCos.size() / ropeHalf,
             "%s: RoPE position %d beyond the table (%d positions)",
             name(), job.pos, ropeCos.size() / ropeHalf);
    fatal_if(job.toActBuf && !actOwner,
             "%s: OUT_TO_ACTBUF set but no IMC activation buffer (system.imc.ppu not set)", name());
    if (mode == MODE_SOFTMAX) {
        fatal_if(expLut.empty(), "%s: MODE 3 needs exp_lut", name());
        fatal_if(*std::max_element(expLut.begin(), expLut.end()) > 127,
                 "%s: MODE 3 needs exp_lut in 0..127 (P is a signed int8 CIM input); "
                 "regenerate the tables", name());
        fatal_if(!job.direct, "%s: MODE 3 runs only in chained direct mode (PPU_DIRECT)", name());
        fatal_if(!job.toActBuf, "%s: MODE 3 writes P and the sum into the activation buffer "
                 "(OUT_TO_ACTBUF = 1)", name());
        fatal_if(smHeadBase + headOf(job.row) >= N_CROW,
                 "%s: softmax row %d uses C_ROW[%d], there are %d", name(), job.row,
                 smHeadBase + headOf(job.row), N_CROW);
        fatal_if(smMask != SM_MASK_SELF && smMask != SM_MASK_CROSS,
                 "%s: SM_MASK must be 0 (self) or 1 (cross), is %d", name(), smMask);
    }
    if (mode == MODE_FINISH) {
        fatal_if(!job.direct, "%s: MODE 4 runs only in chained direct mode (PPU_DIRECT)", name());
        fatal_if(!actOwner, "%s: MODE 4 reads the row sums from the activation buffer "
                 "(system.imc.ppu not set)", name());
    }
    busy = true;
    done = false;
    cur = std::move(job);
    startTick = curTick();
    DPRINTF(PPUStub, "start: %s src=%#x dst=%#x N=%d mode=%d row=%d\n",
            cur.direct ? "direct" : "dma", cur.src, cur.dst, numElems, cur.mode, cur.row);

    if (cur.direct) {
        if (cur.mode != MODE_SOFTMAX) {
            fatal_if(cur.data.size() < numElems, "%s: %d values pushed, N = %d",
                     name(), cur.data.size(), numElems);
            inVals.assign(cur.data.begin(), cur.data.begin() + numElems);
        }
        process();
    } else {
        inBuf.resize(numElems * 4);
        dmaPort.dmaAction(MemCmd::ReadReq, cur.src, numElems * 4, &readEvent, inBuf.data(), 0);
    }
}

// =============================================================================
//                            DATA PATH
// =============================================================================

void
PPUStub::readDone()
{
    inVals.resize(numElems);
    for (uint64_t i = 0; i < numElems; i++) {
        uint32_t raw = (uint32_t)inBuf[4 * i] | ((uint32_t)inBuf[4 * i + 1] << 8) |
                       ((uint32_t)inBuf[4 * i + 2] << 16) | ((uint32_t)inBuf[4 * i + 3] << 24);
        inVals[i] = (int32_t)raw;
    }
    process();
}

void
PPUStub::process()
{
    computeStartTick = curTick();
    inputReady = curTick();  // a mode that reads the activation buffer first moves this later
    switch (cur.mode) {
      case MODE_SOFTMAX: softmaxRow(); break;
      case MODE_FINISH: finishRow(); break;
      default: elementwise(); break;
    }
    // Softmax sweeps the slots actually filled (ROW_CHUNKS x N), not the whole row buffer
    const uint64_t n = cur.mode == MODE_SOFTMAX ? rowChunks * numElems : numElems;
    schedule(computeEvent, std::max(clockEdge(), inputReady) + cyclesToTicks(computeCycles(cur.mode, n)));
}

/**
 * SCALE_MODE 1, MODE 0 / 2, one token t (cur.row) of N INT32 accumulators:
 *   SX     = SX table[t] (INT32 Q24, from the activation buffer)
 *   SXO    = (SX * INV_SOUT + 2^15) >> 16                       s_x[t] / s_out, Q24
 *   MULT_c = (SXO * SW[c] + 2^27) >> 28                         s_x[t] s_w[c] / s_out, Q20
 *   v_c    = acc_c * MULT_c                                     the output in units of s_out, Q20
 *   MODE 0: y_c = clamp8((v_c + 2^19) >> 20)
 *   MODE 2: RoPE on v (pairs i, i + half, Q14 cos/sin at position cur.pos), one rounding:
 *           y1 = clamp8((v1 c - v2 s + 2^33) >> 34),  y2 = clamp8((v2 c + v1 s + 2^33) >> 34)
 * s_w is applied before RoPE, which mixes channels d and d + half. gen_attn_layer.py mirrors this.
 */
void
PPUStub::scaledElementwise()
{
    fatal_if(cur.mode != MODE_REQUANT && cur.mode != MODE_ROPE,
             "%s: SCALE_MODE 1 supports MODE 0 and 2 (is %d)", name(), cur.mode);
    fatal_if(chanScale.size() < numElems, "%s: %d channel scales loaded, N = %d",
             name(), chanScale.size(), numElems);
    fatal_if(!actOwner, "%s: SCALE_MODE 1 reads SX from the activation buffer", name());

    uint8_t raw[4];
    actOwner->actRead(sxSrc + 4 * tokenOf(cur.row), raw, 4);
    inputReady = actOwner->actReadTimed(4);   // the compute needs SX[t] first
    stats.sxReadBytes += 4;
    const int64_t sx = (int32_t)((uint32_t)raw[0] | ((uint32_t)raw[1] << 8) |
                                 ((uint32_t)raw[2] << 16) | ((uint32_t)raw[3] << 24));
    const __int128 sxo = ((__int128)sx * invSout + ((__int128)1 << (INV_Q - 1))) >> INV_Q;
    const int sh = 2 * SX_Q - MULT_Q;  // 28

    std::vector<__int128> v(numElems);
    for (uint64_t i = 0; i < numElems; i++) {
        const __int128 m = (sxo * chanScale[i] + ((__int128)1 << (sh - 1))) >> sh;
        v[i] = (__int128)inVals[i] * m;
    }
    auto clamp = [](__int128 x) { return (uint8_t)(int8_t)(x > 127 ? 127 : (x < -128 ? -128 : x)); };

    outBuf.resize(numElems);
    if (cur.mode == MODE_REQUANT) {
        const __int128 rnd = (__int128)1 << (MULT_Q - 1);
        for (uint64_t i = 0; i < numElems; i++)
            outBuf[i] = clamp((v[i] + rnd) >> MULT_Q);
        return;
    }
    const int rs = MULT_Q + ROPE_Q;  // 34
    const __int128 rnd = (__int128)1 << (rs - 1);
    const uint64_t base = cur.pos * ropeHalf;
    for (unsigned i = 0; i < ropeHalf; i++) {
        const __int128 x1 = v[i], x2 = v[i + ropeHalf];
        const __int128 c = ropeCos[base + i], s = ropeSin[base + i];
        outBuf[i] = clamp((x1 * c - x2 * s + rnd) >> rs);
        outBuf[i + ropeHalf] = clamp((x2 * c + x1 * s + rnd) >> rs);
    }
}

void
PPUStub::elementwise()
{
    if (scaleMode) {
        scaledElementwise();
        return;
    }
    // Every element-wise mode starts with the integer requant of the int32 inputs.
    std::vector<int8_t> q(numElems);
    for (uint64_t i = 0; i < numElems; i++)
        q[i] = requant(inVals[i]);

    outBuf.resize(numElems);
    switch (cur.mode) {
      case MODE_REQUANT:
        for (uint64_t i = 0; i < numElems; i++)
            outBuf[i] = (uint8_t)q[i];
        break;
      case MODE_SILU:
        for (uint64_t i = 0; i < numElems; i++)
            outBuf[i] = (uint8_t)siluLut[q[i] + 128];
        break;
      case MODE_ROPE: {
        // Pairs (i, i + half), position cur.pos, Q14 cos/sin:
        // y1 = (x1*c - x2*s + 2^13) >> 14, y2 = (x2*c + x1*s + 2^13) >> 14
        const int64_t rnd = (int64_t)1 << (ROPE_Q - 1);
        const uint64_t base = cur.pos * ropeHalf;
        for (unsigned i = 0; i < ropeHalf; i++) {
            int64_t x1 = q[i], x2 = q[i + ropeHalf];
            int64_t c = ropeCos[base + i], s = ropeSin[base + i];
            outBuf[i] = (uint8_t)clamp8((x1 * c - x2 * s + rnd) >> ROPE_Q);
            outBuf[i + ropeHalf] = (uint8_t)clamp8((x2 * c + x1 * s + rnd) >> ROPE_Q);
        }
        break;
      }
    }
}

/**
 * MODE 3, one row (cur.row, token t = row % SM_TOKENS) of INT32 scores S[0..rowBufSlots),
 * scale c_row = C_ROW[SM_HEAD_BASE + row / SM_TOKENS], two passes:
 *   valid slots: s < SM_KEYS and (s < SM_PREFIX, or self-attention and A <= s <= A + t),
 *                A = SM_ACT_BASE (slot of action key 0; 0 means right after the prefix)
 *   pass 1: m = max S[s] over the valid slots (INT32, before any requant)
 *   pass 2: d = min(((m - S[s]) * c_row * 16) >> SHIFT, 255)   (1/16-logit units)
 *           P[s] = exp_lut[d] (0..127), sum += P[s];  masked slots: P = 0
 */
void
PPUStub::softmaxRow()
{
    const std::vector<int32_t> &s = cur.data;
    const uint64_t t = tokenOf(cur.row);
    const int64_t c = cRow[smHeadBase + headOf(cur.row)];
    const uint64_t actBase = smActBase ? smActBase : smPrefix;
    auto valid = [&](uint64_t j) {
        if (j >= smKeys)
            return false;
        if (j < smPrefix)
            return true;
        return smMask == SM_MASK_SELF && j >= actBase && j <= actBase + t;
    };

    bool any = false;
    int32_t m = 0;
    for (uint64_t j = 0; j < rowBufSlots; j++)
        if (valid(j) && (!any || s[j] > m)) {
            m = s[j];
            any = true;
        }
    fatal_if(!any, "%s: softmax row %d has no valid key", name(), t);

    outBuf.assign(rowBufSlots, 0);
    rowSum = 0;
    const uint64_t filled = rowChunks * numElems;
    for (uint64_t j = 0; j < rowBufSlots; j++) {
        if (!valid(j)) {
            if (j < filled)
                stats.softmaxMasked++;
            continue;
        }
        int64_t d = (((int64_t)m - s[j]) * c * 16) >> shift;
        if (d > 255)
            d = 255;
        outBuf[j] = expLut[d];
        rowSum += outBuf[j];
    }
}

/**
 * MODE 4, one row t (cur.row) of P @ V accumulators: divide by the row's sum.
 *   r = 1 / sum ~= y * 2^-(15 + e)   (recipQ15)
 *   ATT[j] = clamp((acc[j] * MULT * y + 2^(sh-1)) >> sh),  sh = SHIFT + 15 + e
 * MULT = s_v / s_att in fixed point (SHIFT): P / sum is already the probability, so the
 * 1/127 of P's scale cancels with the sum's.
 */
void
PPUStub::finishRow()
{
    uint8_t raw[4];
    actOwner->actRead(sumDst + 4 * cur.row, raw, 4);
    inputReady = actOwner->actReadTimed(4);       // the compute needs the row sum first
    const int64_t sigma = (int32_t)((uint32_t)raw[0] | ((uint32_t)raw[1] << 8) |
                                    ((uint32_t)raw[2] << 16) | ((uint32_t)raw[3] << 24));
    fatal_if(sigma <= 0, "%s: row %d has sum %d (run MODE 3 first)", name(), cur.row, sigma);

    int e = 0;
    const int64_t y = recipQ15(sigma, e);
    const double rel = std::fabs((double)y / std::ldexp(1.0, RECIP_Q + e) * sigma - 1.0);
    if (rel > stats.recipMaxRelErr.value())
        stats.recipMaxRelErr = rel;

    const unsigned sh = shift + RECIP_Q + e;
    outBuf.resize(numElems);
    for (uint64_t i = 0; i < numElems; i++) {
        __int128 v = (__int128)inVals[i] * mult * y + ((__int128)1 << (sh - 1));
        v >>= sh;
        outBuf[i] = (uint8_t)(v > 127 ? 127 : (v < -128 ? -128 : (int8_t)v));
    }
}

void
PPUStub::computeDone()
{
    outputStartTick = curTick();
    stats.computeTicks += outputStartTick - computeStartTick;
    if (cur.mode == MODE_SOFTMAX) {
        // P row and its sum into the activation buffer; the row buffer is free again
        const uint8_t raw[4] = {(uint8_t)rowSum, (uint8_t)(rowSum >> 8),
                                (uint8_t)(rowSum >> 16), (uint8_t)(rowSum >> 24)};
        actOwner->actWrite(cur.dst, outBuf.data(), outBuf.size());
        actOwner->actWrite(sumDst + 4 * cur.row, raw, 4);
        stats.softmaxRows++;
        rowsOccupied--;
        actOwner->ppuReady();
        const Tick p_done = actOwner->actReserve(outBuf.size(), IMC_DMA_Engine::ACT_PPU_WRITE);
        schedule(writeEvent, actOwner->actReserve(4, IMC_DMA_Engine::ACT_PPU_WRITE, p_done));
        return;
    }
    if (cur.mode == MODE_FINISH)
        stats.finishRows++;
    if (cur.toActBuf) {
        // Output into the IMC's activation buffer: local write, local latency, no DMA.
        actOwner->actWrite(cur.dst, outBuf.data(), outBuf.size());
        schedule(writeEvent, actOwner->actReserve(outBuf.size(), IMC_DMA_Engine::ACT_PPU_WRITE));
        return;
    }
    dmaPort.dmaAction(MemCmd::WriteReq, cur.dst, outBuf.size(), &writeEvent, outBuf.data(), 0);
}

void
PPUStub::writeDone()
{
    stats.elementsProcessed += outBuf.size();
    stats.commands++;
    jobsDone++;
    if (cur.direct)
        stats.directJobs++;
    if (cur.toActBuf)
        stats.actBufJobs++;
    stats.busyTicks += curTick() - startTick;
    stats.outputTicks += curTick() - outputStartTick;
    DPRINTF(PPUStub, "done: mode %d, %d bytes, %d ticks\n", cur.mode, outBuf.size(),
            curTick() - startTick);

    if (!pending.empty()) {           // chained jobs waiting: next one, still busy
        Job job = std::move(pending.front());
        pending.pop_front();
        startJob(std::move(job));
        if (actOwner)
            actOwner->ppuReady();     // an input FIFO entry is free again
        return;
    }
    busy = false;
    done = true;
    if (actOwner)
        actOwner->ppuReady();         // idle: a stalled IMC can hand over its token
}

} // namespace gem5
