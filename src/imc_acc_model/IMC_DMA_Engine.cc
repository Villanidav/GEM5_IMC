/*
 * Copyright (c) 2024 IMC Accelerator Model
 * All rights reserved.
 */

#include "imc_acc_model/IMC_DMA_Engine.hh"

#include <algorithm>
#include "mem/packet.hh"
#include "mem/packet_access.hh"
#include "sim/system.hh"
#include "debug/IMCAcc.hh"
#include "ppu_stub/ppu_stub.hh"

namespace gem5
{

    IMC_DMA_Engine::IMC_DMA_Engine(const Params &p)
        : DmaDevice(p),
          core(p.core),
          ppu(p.ppu),
          pioAddr(p.pio_addr),
          pioDelay(p.pio_latency),
          srcAddr(0), dstAddr(0), weightAddr(0), transferSize(0),
          bankID(0),
          activeCols(16),
          busy(false),
          lastCommand(0),
          nTokens(0), srcStride(0), dstStride(0), curToken(0), curDst(0), ppuDirect(false),
          dmaReadEvent([this]
                       { dmaReadDone(); }, name()),
          computeEvent([this]
                       { computeDone(); }, name()),
          dmaWriteEvent([this]
                        { dmaWriteDone(); }, name()),
          actBuf(p.act_buf_size, 0),
          actBytesPerCycle(p.act_buf_bytes_per_cycle),
          actAccessCyc(p.act_buf_access_cycles),
          actPorts(p.act_buf_ports),
          actOffset(0),
          srcInActBuf(false),
          wBits(0), wLayout(0), wgtInActBuf(false),
          macroRows(p.macro_rows),
          transposeFillCyc(p.transpose_fill_cycles),
          wgtWriteEnd(0),
          wgtLoadEvent([this] { wgtLoadDone(); }, name() + ".wgtLoadEvent"),
          transposeStats(this),
          actLoadEvent([this] { actLoadDone(); }, name() + ".actLoadEvent"),
          actStoreEvent([this] { actStoreDone(); }, name() + ".actStoreEvent"),
          actStats(this),
          ppuRetryEvent([this] { computeDone(); }, name() + ".ppuRetryEvent"),
          ppuStallStats(this),
          lDataEvent([this] { loadDataReady(); }, name() + ".lDataEvent"),
          lDoneEvent([this] { loadDone(); }, name() + ".lDoneEvent"),
          chanStats(this),
          portStats(this)
    {
        fatal_if(actPorts > 1, "%s: act_buf_ports must be 0 (ideal) or 1 (single port)", name());
        // Allocate internal buffer (64KB)
        bufferSize = 65536;
        buffer = new uint8_t[bufferSize];
        lBuf.assign(bufferSize, 0);
        bankScales.resize(core->getNumWeightBanks());

        fatal_if(actBuf.size() < 144 * 16,
                 "%s: act_buf_size must hold at least one 144x16 macro (2304 B)", name());
        fatal_if(actBytesPerCycle == 0, "%s: act_buf_bytes_per_cycle must be > 0", name());
        // The PPU writes into this engine's activation buffer (OUT_TO_ACTBUF)
        if (ppu)
            ppu->setActBufferOwner(this);
    }

    IMC_DMA_Engine::ActStats::ActStats(statistics::Group *parent)
        : statistics::Group(parent, "act_buf"),
          loadBytes(this, "load_bytes", "Bytes loaded memory -> activation buffer (CMD 4)"),
          storeBytes(this, "store_bytes", "Bytes stored activation buffer -> memory (CMD 5)"),
          readBytes(this, "read_bytes", "Bytes read activation buffer -> macro (CMD 3)"),
          writeBytes(this, "write_bytes", "Bytes written PPU -> activation buffer"),
          wgtReadBytes(this, "weight_read_bytes",
                       "Bytes read activation buffer -> weight array (CMD 1, SRC_SEL = 1)"),
          ppuReadBytes(this, "ppu_read_bytes", "Bytes read activation buffer -> PPU (MODE 4 sums)"),
          highWater(this, "high_water", "Highest activation-buffer byte written + 1 (since reset)"),
          wScaleBytes(this, "w_scale_bytes",
                      "Per-channel weight scales DMA'd after the weight tiles (CMD 1, to the PPU)")
    {
    }

    void
    IMC_DMA_Engine::markWritten(Addr off, uint64_t bytes)
    {
        if (off + bytes > actStats.highWater.value())
            actStats.highWater = off + bytes;
    }

    IMC_DMA_Engine::PpuStallStats::PpuStallStats(statistics::Group *parent)
        : statistics::Group(parent, "ppu_stall"),
          stalls(this, "stalls", "CMD 3 tokens that waited for a free PPU row buffer"),
          stallTicks(this, "stall_ticks", "Ticks the IMC waited for the PPU (back-pressure)")
    {
    }

    IMC_DMA_Engine::TransposeStats::TransposeStats(statistics::Group *parent)
        : statistics::Group(parent, "transpose"),
          tiles(this, "tiles", "Weight tiles loaded through the transpose buffer (COL, 8-bit, act buffer)"),
          bytes(this, "bytes", "Bytes loaded through the transpose buffer")
    {
    }

    IMC_DMA_Engine::ChannelStats::ChannelStats(statistics::Group *parent)
        : statistics::Group(parent, "channels"),
          loads(this, "loads", "Weight loads on the load channel (L_CMD)"),
          loadBusyTicks(this, "load_busy_ticks", "Ticks the load channel was busy"),
          computeBusyTicks(this, "compute_busy_ticks", "Ticks the compute channel was busy (CMD 1..5)"),
          overlapTicks(this, "overlap_ticks", "Ticks both channels were busy at the same time")
    {
    }

    IMC_DMA_Engine::PortStats::PortStats(statistics::Group *parent)
        : statistics::Group(parent, "act_port"),
          accesses(this, "accesses", "Timed activation-buffer accesses, per client"),
          waitTicks(this, "wait_ticks", "Ticks waiting for the activation-buffer port, per client"),
          busyTicks(this, "busy_ticks", "Ticks the activation-buffer port was occupied")
    {
        const char *names[] = {"imc_read", "load_read", "ppu_write", "ppu_read"};
        for (statistics::Vector *v : {&accesses, &waitTicks}) {
            v->init(ACT_CLIENTS);
            for (int i = 0; i < ACT_CLIENTS; i++)
                v->subname(i, names[i]);
        }
    }

    // --- activation-buffer port --------------------------------------------------------------------
    Tick
    IMC_DMA_Engine::actReserve(uint64_t bytes, int client, Tick after)
    {
        const Tick now = std::max(clockEdge(), after);
        const Tick start = actPorts ? std::max(now, actPortFree) : now;
        const Tick done = start + cyclesToTicks(actAccessCycles(bytes));
        if (actPorts)
            actPortFree = done;  // one read or write at a time
        portStats.accesses[client]++;
        portStats.waitTicks[client] += start - now;
        portStats.busyTicks += done - start;
        return done;
    }

    Tick
    IMC_DMA_Engine::actReadTimed(uint64_t bytes)
    {
        if (!actPorts)
            return curTick();    // ideal buffer: these small reads were free, as before
        return actReserve(bytes, ACT_PPU_READ);
    }

    // --- busy-time accounting ------------------------------------------------------------------
    void
    IMC_DMA_Engine::accountBusy()
    {
        const Tick now = curTick();
        const Tick dt = now - busyMark;
        if (dt)
        {
            if (busy)
                chanStats.computeBusyTicks += dt;
            if (lBusy)
                chanStats.loadBusyTicks += dt;
            if (busy && lBusy)
                chanStats.overlapTicks += dt;
        }
        busyMark = now;
    }

    void
    IMC_DMA_Engine::setBusy(bool b)
    {
        accountBusy();
        busy = b;
    }

    void
    IMC_DMA_Engine::setLoadBusy(bool b)
    {
        accountBusy();
        lBusy = b;
    }

    void
    IMC_DMA_Engine::resetStats()
    {
        DmaDevice::resetStats();
        busyMark = curTick();  // count busy time from the reset on
    }

    void
    IMC_DMA_Engine::preDumpStats()
    {
        accountBusy();         // include the interval in progress
        DmaDevice::preDumpStats();
    }

    // --- weight-load timing ----------------------------------------------------------------------
    uint64_t
    IMC_DMA_Engine::writeCyclesFor(uint64_t size, int cols, int bits, int layout, int tRows,
                                   int rowStart) const
    {
        // Rows written per column: stacked K^T = tRows; else bytes per column (x2 for 4-bit)
        uint64_t n;
        if (layout == 2)
        {
            n = tRows > 0 ? tRows : 0;
        }
        else
        {
            if (cols <= 0)
                return 0;
            const int b = bits ? bits : core->getBw();
            n = size / cols * (b == 4 ? 2 : 1);
        }
        if (n == 0)
            return 0;
        // One row write per cycle per macro row; the macro rows (macro_rows each) write in
        // parallel through their own ports, so the load takes as long as its busiest macro row.
        // Stacked tiles (layout 2, or ROW with tile rows): one tile per macro row
        if (layout == 2 || (layout == 1 && tRows > 0))
            return std::min<uint64_t>(layout == 2 ? n : (uint64_t)tRows, macroRows);
        // Contiguous rows [rowStart, + n): the macro row holding most of them
        const uint64_t start = rowStart, end = start + n;
        uint64_t worst = 0;
        for (uint64_t m = start / macroRows; m * macroRows < end; ++m)
        {
            const uint64_t lo = std::max<uint64_t>(start, m * macroRows);
            const uint64_t hi = std::min<uint64_t>(end, (m + 1) * macroRows);
            worst = std::max(worst, hi - lo);
        }
        return worst;
    }

    uint64_t
    IMC_DMA_Engine::writeCycles() const
    {
        return writeCyclesFor(transferSize, activeCols, wBits, wLayout, wTileRows, wRowStart);
    }

    bool
    IMC_DMA_Engine::viaTransposer(int layout, int bits) const
    {
        // Column-major or stacked 8-bit tile (K^T from token-major K): the row writes need the
        // loader's transpose buffer, which adds its fill latency
        const int b = bits ? bits : core->getBw();
        return (layout == 0 || layout == 2) && b == 8;
    }

    void
    IMC_DMA_Engine::wgtLoadDone()
    {
        setBusy(false);
    }

    void
    IMC_DMA_Engine::storeBankScales(int bank, const uint8_t *data, uint64_t bytes)
    {
        bankScales[bank].assign(data, data + bytes);  // empty if the tile has none
        if (bytes)
            actStats.wScaleBytes += bytes;
    }

    // --- LOAD channel ----------------------------------------------------------------------------
    void
    IMC_DMA_Engine::loadStart()
    {
        if (lBusy)
            panic("IMC_DMA_Engine: L_CMD while the load channel is busy");
        if (lBank < 0 || lBank >= core->getNumWeightBanks())
            panic("IMC_DMA_Engine: L_BANK %d, the core has %d banks", lBank, core->getNumWeightBanks());
        if (busy && (lastCommand == 2 || lastCommand == 3) && lBank == cBank)
            panic("IMC_DMA_Engine: load into bank %d while the compute channel uses it", lBank);
        if (lSize + lScaleBytes > lBuf.size())
            panic("IMC_DMA_Engine: load of %d B (+ %d B scales) exceeds %d B", lSize, lScaleBytes,
                  lBuf.size());
        if (lScaleBytes && (lSrcSel || !ppu))
            panic("IMC_DMA_Engine: L_SCALE_BYTES needs a memory load and a PPU");

        setLoadBusy(true);
        chanStats.loads++;
        const uint64_t rows = writeCyclesFor(lSize, lCols, lBits, lLayout, lTileRows, lRowStart);
        if (lSrcSel)
        {
            // From the activation buffer: local read (+ transposer), as CMD 1 with SRC_SEL = 1
            checkActRange(lSrc, lSize);
            std::copy(actBuf.begin() + lSrc, actBuf.begin() + lSrc + lSize, lBuf.begin());
            actStats.wgtReadBytes += lSize;
            Tick done = std::max(actReserve(lSize, ACT_LOAD_READ), clockEdge(Cycles(rows)));
            if (viaTransposer(lLayout, lBits))
            {
                done += cyclesToTicks(Cycles(transposeFillCyc));
                transposeStats.tiles++;
                transposeStats.bytes += lSize;
            }
            schedule(lDoneEvent, done);
        }
        else
        {
            // From memory: the rows are written as the data arrives; done at max(DMA, writes)
            lWriteEnd = clockEdge(Cycles(rows));
            dmaPort.dmaAction(MemCmd::ReadReq, lSrc, lSize + lScaleBytes, &lDataEvent, lBuf.data(), 0);
        }
    }

    void
    IMC_DMA_Engine::loadDataReady()
    {
        if (curTick() < lWriteEnd)
            schedule(lDoneEvent, lWriteEnd);
        else
            loadDone();
    }

    void
    IMC_DMA_Engine::loadDone()
    {
        std::vector<uint8_t> w(lBuf.begin(), lBuf.begin() + lSize);
        core->setWeights(w, lBank, lCols, lBits, lLayout, lTileRows, macroRows, lRowStart, lNoClear);
        storeBankScales(lBank, lBuf.data() + lSize, lSrcSel ? 0 : lScaleBytes);
        setLoadBusy(false);
    }

    void
    IMC_DMA_Engine::checkActRange(Addr off, uint64_t bytes) const
    {
        if (off + bytes > actBuf.size())
            panic("IMC_DMA_Engine: activation buffer access [%#x, %#x) outside its %d bytes",
                  off, off + bytes, actBuf.size());
    }

    Cycles
    IMC_DMA_Engine::actAccessCycles(uint64_t bytes) const
    {
        return Cycles(actAccessCyc + (bytes + actBytesPerCycle - 1) / actBytesPerCycle);
    }

    void
    IMC_DMA_Engine::actWrite(Addr off, const uint8_t *data, uint64_t bytes)
    {
        checkActRange(off, bytes);
        std::copy(data, data + bytes, actBuf.begin() + off);
        actStats.writeBytes += bytes;
        markWritten(off, bytes);
    }

    void
    IMC_DMA_Engine::actRead(Addr off, uint8_t *out, uint64_t bytes)
    {
        checkActRange(off, bytes);
        std::copy(actBuf.begin() + off, actBuf.begin() + off + bytes, out);
        actStats.ppuReadBytes += bytes;
    }

    void
    IMC_DMA_Engine::ppuReady()
    {
        // Retry at the next clock edge (not from inside the PPU's event)
        if (ppuStalled && !ppuRetryEvent.scheduled())
            schedule(ppuRetryEvent, clockEdge());
    }

    IMC_DMA_Engine::~IMC_DMA_Engine()
    {
        delete[] buffer;
    }

    // =============================================================================
    //                            PIO INTERFACE (CPU SIDE)
    // =============================================================================

    AddrRangeList
    IMC_DMA_Engine::getAddrRanges() const
    {
        // Report the address range to the system (512 bytes: 0x100.. = load channel)
        return {RangeSize(pioAddr, 0x200)};
    }

    Tick
    IMC_DMA_Engine::read(PacketPtr pkt)
    {
        // Calculate offset from base address
        Addr offset = pkt->getAddr() - pioAddr;

        // Status Register (Offset 0x28): bit0 = compute channel busy, bit1 = load channel busy
        if (offset == 0x28)
        {
            pkt->setLE<uint64_t>((busy ? 1 : 0) | (lBusy ? 2 : 0));
        }
        else if (offset == 0x168)
        {
            pkt->setLE<uint64_t>(core->getNumWeightBanks());  // NUM_BANKS
        }
        else
        {
            // Return 0 for all other registers on read
            pkt->setLE<uint64_t>(0);
        }

        pkt->makeAtomicResponse();
        return pioDelay;
    }

    Tick
    IMC_DMA_Engine::write(PacketPtr pkt)
    {
        Addr offset = pkt->getAddr() - pioAddr;
        uint64_t data = pkt->getLE<uint64_t>();

        switch (offset)
        {
        case 0x00:
            srcAddr = data;
            break;
        case 0x08:
            dstAddr = data;
            break;
        case 0x10:
            weightAddr = data;
            break;
        case 0x18:
            // This is "transferSize", which maps to "Active Rows" (Inputs)
            transferSize = data;
            break;
        case 0x30:
            bankID = (int)data;   // CMD 1's bank, and the compute bank (as before)
            cBank = (int)data;
            break;
        // LOAD channel
        case 0x100:
            lSrc = data;
            break;
        case 0x108:
            lSrcSel = (data != 0);
            break;
        case 0x110:
            lSize = data;
            break;
        case 0x118:
            lCols = (int)data;
            break;
        case 0x120:
            lRowStart = (int)data;
            break;
        case 0x128:
            lLayout = (int)data;
            break;
        case 0x130:
            lTileRows = (int)data;
            break;
        case 0x138:
            lScaleBytes = data;
            break;
        case 0x140:
            lNoClear = (data != 0);
            break;
        case 0x148:
            lBank = (int)data;
            break;
        case 0x150:
            lBits = (int)data;
            break;
        case 0x158:
            if (data == 1)
                loadStart();
            break;
        case 0x160:
            cBank = (int)data;    // C_BANK: the compute bank only
            break;
            // CPU writes how many filters (columns) are active for this tile
        case 0x38:
            activeCols = (int)data;
            break;
        case 0x40:
            activeRows = (int)data;
            break;
        // CMD 3 ("run N tokens") registers
        case 0x48:
            nTokens = data;
            break;
        case 0x50:
            srcStride = data;
            break;
        case 0x58:
            dstStride = data;
            break;
        case 0x60:
            ppuDirect = (data != 0);
            break;
        // Activation buffer registers
        case 0x68:
            actOffset = data;
            break;
        case 0x70:
            srcInActBuf = (data != 0);
            break;
        // CMD 1 format registers
        case 0x78:
            wBits = (int)data;
            break;
        case 0x80:
            wLayout = (int)data;
            break;
        case 0x88:
            wgtInActBuf = (data != 0);
            break;
        // CMD 3 input placement
        case 0x90:
            inOffset = data;
            break;
        case 0x98:
            inPasses = data;
            break;
        case 0xA0:
            inOffStride = data;
            break;
        case 0xA8:
            wTileRows = (int)data;
            break;
        case 0xB0:
            wRowStart = (int)data;
            break;
        case 0xB8:
            wNoClear = (data != 0);
            break;
        case 0xC0:
            wScaleBytes = data;
            break;
        case 0x20: // COMMAND REGISTER
            if (!busy)
            {
                lastCommand = data;
                setBusy(true);

                if (data == 1)
                {
                    // CMD 1: LOAD WEIGHTS from weightAddr: a memory address (DMA), or with
                    // SRC_SEL = 1 an activation-buffer offset (local copy, local latency).
                    // Each stacked macro writes one input row per cycle through its own port, in
                    // parallel, while the data arrives:
                    // load = max(read, min(rows, macro_rows)) (+ transpose fill, see below).
                    if (transferSize + wScaleBytes > bufferSize)
                        panic("IMC_DMA_Engine: weight tile of %d B (+ %d B scales) exceeds the "
                              "%d B buffer", transferSize, wScaleBytes, bufferSize);
                    if (wScaleBytes && (wgtInActBuf || !ppu))
                        panic("IMC_DMA_Engine: W_SCALE_BYTES needs a memory load and a PPU");
                    if (lBusy)
                        panic("IMC_DMA_Engine: CMD 1 while the load channel is busy");
                    const uint64_t rows = writeCycles();
                    if (wgtInActBuf)
                    {
                        checkActRange(weightAddr, transferSize);
                        std::copy(actBuf.begin() + weightAddr,
                                  actBuf.begin() + weightAddr + transferSize, buffer);
                        actStats.wgtReadBytes += transferSize;
                        Tick done = std::max(actReserve(transferSize, ACT_LOAD_READ),
                                             clockEdge(Cycles(rows)));
                        if (viaTransposer(wLayout, wBits))
                        {
                            done += cyclesToTicks(Cycles(transposeFillCyc));
                            transposeStats.tiles++;
                            transposeStats.bytes += transferSize;
                        }
                        schedule(dmaReadEvent, done);
                    }
                    else
                    {
                        // DMA: the row writes start with the transfer; done at max(DMA, writes)
                        // The tile's per-channel scales (W_SCALE_BYTES) follow it in memory and
                        // come in the same DMA
                        wgtWriteEnd = clockEdge(Cycles(rows));
                        dmaPort.dmaAction(MemCmd::ReadReq, weightAddr, transferSize + wScaleBytes,
                                          &dmaReadEvent, buffer, 0);
                    }
                }
                else if (data == 2)
                {
                    // CMD 2: COMPUTE (Read from srcAddr)
                    curDst = dstAddr;
                    curInOff = 0;
                    dmaPort.dmaAction(MemCmd::ReadReq, srcAddr, transferSize, &dmaReadEvent, buffer, 0);
                }
                else if (data == 3)
                {
                    // CMD 3: RUN N TOKENS. Token t: read srcAddr + t*srcStride (transferSize
                    // bytes), compute, write the int32 results to dstAddr + t*dstStride,
                    // notify the PPU (if connected), then the next token. Busy until the last.
                    if (nTokens == 0)
                        panic("IMC_DMA_Engine: CMD 3 with N_TOKENS = 0");
                    if (inPasses == 0)
                        panic("IMC_DMA_Engine: CMD 3 with IN_PASSES = 0");
                    if (cBank < 0 || cBank >= core->getNumWeightBanks())
                        panic("IMC_DMA_Engine: C_BANK %d, the core has %d banks", cBank,
                              core->getNumWeightBanks());
                    if (lBusy && lBank == cBank)
                        panic("IMC_DMA_Engine: CMD 3 on bank %d while it is being loaded", cBank);
                    // The compute bank's channel scales (if its tile has any) go to the PPU now
                    if (ppu && !bankScales[cBank].empty())
                        ppu->loadChannelScales(bankScales[cBank].data(), bankScales[cBank].size());
                    curToken = 0;
                    startToken();
                }
                else if (data == 4)
                {
                    // CMD 4: ACT_LOAD. Memory at srcAddr -> activation buffer at actOffset,
                    // transferSize bytes, one DMA burst.
                    checkActRange(actOffset, transferSize);
                    markWritten(actOffset, transferSize);
                    dmaPort.dmaAction(MemCmd::ReadReq, srcAddr, transferSize, &actLoadEvent,
                                      actBuf.data() + actOffset, 0);
                }
                else if (data == 5)
                {
                    // CMD 5: ACT_STORE. Activation buffer at actOffset -> memory at dstAddr,
                    // transferSize bytes, one DMA burst.
                    checkActRange(actOffset, transferSize);
                    dmaPort.dmaAction(MemCmd::WriteReq, dstAddr, transferSize, &actStoreEvent,
                                      actBuf.data() + actOffset, 0);
                }
                else
                {
                    setBusy(false);  // unknown command: ignored
                }
            }
            break;
        }

        pkt->makeAtomicResponse();
        return pioDelay;
    }

    // =============================================================================
    //                            DMA LOGIC (ACCELERATOR SIDE)
    // =============================================================================

    void IMC_DMA_Engine::startToken()
    {
        // Token curToken = source token curToken / inPasses, pass curToken % inPasses
        curDst = dstAddr + curToken * dstStride;
        curInOff = inOffset + (curToken % inPasses) * inOffStride;
        Addr src = srcAddr + (curToken / inPasses) * srcStride;
        if (srcInActBuf)
        {
            // Token from the activation buffer: local copy, local latency, no DMA.
            checkActRange(src, transferSize);
            std::copy(actBuf.begin() + src, actBuf.begin() + src + transferSize, buffer);
            actStats.readBytes += transferSize;
            schedule(dmaReadEvent, actReserve(transferSize, ACT_IMC_READ));
            return;
        }
        dmaPort.dmaAction(MemCmd::ReadReq, src, transferSize, &dmaReadEvent, buffer, 0);
    }

    void IMC_DMA_Engine::actLoadDone()
    {
        actStats.loadBytes += transferSize;
        setBusy(false);
    }

    void IMC_DMA_Engine::actStoreDone()
    {
        actStats.storeBytes += transferSize;
        setBusy(false);
    }

    void IMC_DMA_Engine::dmaReadDone()
    {
        std::vector<uint8_t> dataVec(buffer, buffer + transferSize);

        if (lastCommand == 1)
        {
            // --- WEIGHT LOADING MODE ---
            // Pass the bankID to the Core
            core->setWeights(dataVec, bankID, activeCols, wBits, wLayout, wTileRows, macroRows,
                             wRowStart, wNoClear);
            // The tile's channel scales stay with its bank; CMD 3 hands them to the PPU
            storeBankScales(bankID, buffer + transferSize, wgtInActBuf ? 0 : wScaleBytes);
            // DMA load: wait for the macro's row writes if they end after the transfer
            if (!wgtInActBuf && curTick() < wgtWriteEnd)
                schedule(wgtLoadEvent, wgtWriteEnd);
            else
                setBusy(false);
        }
        else if (lastCommand == 2 || lastCommand == 3)
        {
            // --- COMPUTE MODE (CMD 2: one token, CMD 3: token curToken) ---
            // Tell Core which bank to use for calculation
            core->setComputeBank(cBank);

            // Input placement: the token's bytes start at element curInOff, zeros before
            if (curInOff)
                dataVec.insert(dataVec.begin(), curInOff, 0);
            core->setInputs(dataVec);

            // Set active dimensions for gating
            core->setActiveDimensions(activeCols, activeRows);

            core->execute();

            Cycles latency = core->getLatencyCycles();
            schedule(computeEvent, clockEdge(latency));
        }
    }

    void
    IMC_DMA_Engine::computeDone()
    {
        // 1. Get the results from the Core
        const std::vector<int32_t> &results = core->getOutput();

        // CMD 3 with PPU_DIRECT: the results go straight to the PPU (copied into its job),
        // no write to memory; the IMC continues with the next token at once.
        if (lastCommand == 3 && ppuDirect)
        {
            if (!ppu)
                panic("IMC_DMA_Engine: PPU_DIRECT set but no PPU connected (system.imc.ppu)");
            // Back-pressure: no free PPU row buffer -> keep the results, wait for ppuReady()
            if (!ppu->chainCanAccept(curToken))
            {
                if (!ppuStalled)
                {
                    ppuStalled = true;
                    ppuStallStart = curTick();
                    ppuStallStats.stalls++;
                }
                return;
            }
            if (ppuStalled)
            {
                ppuStalled = false;
                ppuStallStats.stallTicks += curTick() - ppuStallStart;
            }
            ppu->chainPushResults(results, curToken);
            tokenDone();
            return;
        }

        // 2. Copy results into the DMA buffer
        // Serialize the int32 results into the uint8 buffer.
        size_t resultBytes = results.size() * sizeof(int32_t);

        if (resultBytes > bufferSize)
        {
            panic("IMC_DMA_Engine: Result size (%d) exceeds DMA buffer (%d)!", resultBytes, bufferSize);
        }

        // Manual serialization (Little Endian)
        for (size_t i = 0; i < results.size(); ++i)
        {
            int32_t val = results[i];
            buffer[i * 4 + 0] = (val >> 0) & 0xFF;
            buffer[i * 4 + 1] = (val >> 8) & 0xFF;
            buffer[i * 4 + 2] = (val >> 16) & 0xFF;
            buffer[i * 4 + 3] = (val >> 24) & 0xFF;
        }

        // 3. Write back to DRAM (CMD 2: dstAddr; CMD 3: dstAddr + curToken * dstStride)
        dmaPort.dmaAction(MemCmd::WriteReq, curDst, resultBytes, &dmaWriteEvent, buffer, 0);
    }

    void
    IMC_DMA_Engine::dmaWriteDone()
    {
        if (lastCommand == 3)
        {
            // Token curToken's int32 results are in memory: hand them to the PPU, then
            // start the next token, so the PPU works on t while the IMC computes t+1.
            if (ppu)
                ppu->chainNotify(curDst, curToken);
            tokenDone();
            return;
        }
        // Write complete. Accelerator is now Idle.
        setBusy(false);
    }

    void
    IMC_DMA_Engine::tokenDone()
    {
        if (++curToken < nTokens * inPasses)
            startToken();
        else
            setBusy(false);
    }

} // namespace gem5