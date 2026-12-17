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
#include "ppu/ppu.hh"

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
          dmaReadEvent([this]
                       { dmaReadDone(); }, name()),
          computeEvent([this]
                       { computeDone(); }, name()),
          dmaWriteEvent([this]
                        { dmaWriteDone(); }, name()),
          actBuf(p.act_buf_size, 0),
          actOffset(0),
          actBytesPerCycle(p.act_buf_bytes_per_cycle),
          actTransferEvent([this]
                           { actTransferDone(); }, name()),
          actStats(this),
          macroRows(p.macro_rows),
          transposeFillCycles(p.transpose_fill_cycles),
          wgtLoadEvent([this]
                       { busy = false; }, name()),
          transposeStats(this),
          ppuRetryEvent([this]
                        { computeDone(); }, name()),
          ppuStallStats(this)
    {
        // Allocate internal buffer (64KB)
        bufferSize = 65536;
        buffer = new uint8_t[bufferSize];

        bankScales.resize(core->getNumWeightBanks());
        // The PPU writes its outputs into this engine's activation buffer
        if (ppu)
            ppu->setImc(this);
    }

    IMC_DMA_Engine::ActStats::ActStats(statistics::Group *parent)
        : statistics::Group(parent, "act_buf"),
          loadBytes(this, "load_bytes", "Bytes loaded memory -> activation buffer (CMD 4)"),
          storeBytes(this, "store_bytes", "Bytes stored activation buffer -> memory (CMD 5)"),
          highWater(this, "high_water", "Highest activation buffer byte written + 1"),
          weightReadBytes(this, "weight_read_bytes",
                          "Bytes read activation buffer -> weight array (CMD 1)")
    {
    }

    IMC_DMA_Engine::TransposeStats::TransposeStats(statistics::Group *parent)
        : statistics::Group(parent, "transpose"),
          tiles(this, "tiles", "Weight tiles loaded through the transpose buffer"),
          bytes(this, "bytes", "Bytes loaded through the transpose buffer")
    {
    }

    IMC_DMA_Engine::PpuStallStats::PpuStallStats(statistics::Group *parent)
        : statistics::Group(parent, "ppu_stall"),
          stallTicks(this, "stall_ticks", "Ticks the IMC waited for a free PPU row buffer")
    {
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
        // Report the address range to the system (256 bytes)
        return {RangeSize(pioAddr, 0x100)};
    }

    Tick
    IMC_DMA_Engine::read(PacketPtr pkt)
    {
        // Calculate offset from base address
        Addr offset = pkt->getAddr() - pioAddr;

        // Status Register (Offset 0x28)
        if (offset == 0x28)
        {
            pkt->setLE<uint64_t>(busy ? 1 : 0);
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
            bankID = (int)data;
            break;
            // CPU writes how many filters (columns) are active for this tile
        case 0x38:
            activeCols = (int)data;
            break;
        case 0x40:
            activeRows = (int)data;
            break;
            // CMD 3 tokens
        case 0x48:
            nTokens = data;
            break;
        case 0x50:
            srcStride = data;
            break;
        case 0x58:
            inPasses = data;
            break;
        case 0x60:
            inOffStride = data;
            break;
        case 0x68:
            actOffset = data;
            break;
            // CMD 1 weight format
        case 0x70:
            wSrcSel = (data != 0); //weights from buffer(1) or dram(0)
            break;
        case 0x78:
            wBits = (int)data;
            break;
        case 0x80:
            wLayout = (int)data;
            break;
        case 0x88:
            wRowStart = (int)data;
            break;
        case 0x90:
            wRowsPerMacro = (int)data;
            break;
        case 0x98:
            wNoClear = (data != 0);
            break;
        case 0xA0:
            wScaleBytes = data;
            break;
        case 0x20: // COMMAND REGISTER
            if (!busy)
            {
                lastCommand = data;
                busy = true;

                if (data == 1)
                {
                    // CMD 1: LOAD WEIGHTS (Read from weightAddr)
                    // W_SRC_SEL = 1: weightAddr is an activation buffer offset (local read, no DMA)
                    // Done when both the data and the row writes are: max(read, writeCycles)
                    uint64_t rowWrites = writeCycles();
                    if (wSrcSel)
                    {
                        checkActRange(weightAddr, transferSize);
                        std::copy(actBuf.begin() + weightAddr,
                                  actBuf.begin() + weightAddr + transferSize, buffer);
                        actStats.weightReadBytes += transferSize;

                        uint64_t cycles = std::max<uint64_t>(actAccessCycles(transferSize), rowWrites);
                        // wLayout = 0: column-major tile so goes through the transpose buffer
                        if (wLayout == 0)
                        {
                            // A column-major tile (e.g. token-major K) goes through the transpose buffer
                            cycles += transposeFillCycles;
                            transposeStats.tiles++;
                            transposeStats.bytes += transferSize;
                        }
                        schedule(dmaReadEvent, clockEdge(Cycles(cycles)));
                    }
                    else // we are loading from DRAM
                    {
                        // The rows are written while the data arrives
                        // The writeCycles() cost model already accounts for the data transfer time
                        wgtWriteEnd = clockEdge(Cycles(rowWrites));
                        dmaPort.dmaAction(MemCmd::ReadReq, weightAddr, transferSize + wScaleBytes,
                                          &dmaReadEvent, buffer, 0);
                    }
                }
                else if (data == 2)
                {
                    // CMD 2: COMPUTE (Read from srcAddr)
                    dmaPort.dmaAction(MemCmd::ReadReq, srcAddr, transferSize, &dmaReadEvent, buffer, 0);
                }
                else if (data == 3)
                {
                    // CMD 3: SEND N TOKENS to the PPU. Token t: read from the activation
                    // buffer, compute, hand the int32 results to the PPU, then the next token
                    if (!ppu || nTokens == 0 || inPasses == 0)
                        panic("IMC_DMA_Engine: CMD 3 needs a PPU, N_TOKENS > 0 and IN_PASSES > 0");
                    // ppu needs the channel scales for the weight tile in use
                    // these are stored in the bankScales vector when the weights are loaded (CMD 1)
                    if (!bankScales[bankID].empty())
                        ppu->setChannelScales(bankScales[bankID]);
                    curToken = 0;
                    startToken();
                }
                else if (data == 4)
                {
                    // CMD 4: ACT LOAD (srcAddr -> activation buffer at actOffset)
                    checkActRange(actOffset, transferSize);
                    markWritten(actOffset, transferSize);
                    dmaPort.dmaAction(MemCmd::ReadReq, srcAddr, transferSize, &actTransferEvent,
                                      actBuf.data() + actOffset, 0);
                }
                else if (data == 5)
                {
                    // CMD 5: ACT STORE (activation buffer at actOffset -> dstAddr)
                    checkActRange(actOffset, transferSize);
                    dmaPort.dmaAction(MemCmd::WriteReq, dstAddr, transferSize, &actTransferEvent,
                                      actBuf.data() + actOffset, 0);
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

    void IMC_DMA_Engine::dmaReadDone()
    {
        std::vector<uint8_t> dataVec(buffer, buffer + transferSize);

        if (lastCommand == 1)
        {
            // --- WEIGHT LOADING MODE ---
            // Pass the bankID to the Core
            core->setWeights(dataVec, bankID, activeCols, wBits, wLayout, wRowStart,
                             wRowsPerMacro, macroRows, wNoClear);
            // The tile's channel scales stay with its bank until CMD 3 hands them to the PPU
            bankScales[bankID].assign(buffer + transferSize,
                                      buffer + transferSize + (wSrcSel ? 0 : wScaleBytes));
            // Memory load: wait for the row writes if they end after the data
            if (curTick() < wgtWriteEnd)
                schedule(wgtLoadEvent, wgtWriteEnd);
            else
                busy = false;
        }
        else if (lastCommand == 2 || lastCommand == 3)
        {
            // --- COMPUTE MODE (CMD 3: token curToken) ---
            // Tell Core which bank to use for calculation
            core->setComputeBank(bankID);

            // CMD 3: the token starts at input row curInOff, zeros before it
            if (lastCommand == 3 && curInOff)
                dataVec.insert(dataVec.begin(), curInOff, 0);
            core->setInputs(dataVec);

            // Set active dimensions for gating
            core->setActiveDimensions(activeCols, activeRows);

            core->execute();

            Cycles latency = core->getLatencyCycles();
            schedule(computeEvent, clockEdge(latency));
        }
    }

    // cost model function for the number of cycles it takes to write the weights to the cim
    // cycles will be  max ( number of cycles it takes to write the rows to the macros , 
    //                       number of cycles it takes to read the weights from memory )
    uint64_t
    IMC_DMA_Engine::writeCycles() const
    {
        // Rows written in each column (4-bit: two weights per byte)
        if (activeCols <= 0)
            return 0;
        int bits = wBits ? wBits : core->getBw();
        uint64_t rows = transferSize / activeCols * (bits == 4 ? 2 : 1);

        // Rows spread over the macros: rowsPerMacro on each
        if (wRowsPerMacro > 0)
            return std::min<uint64_t>(rows, wRowsPerMacro);

        // Contiguous rows [rowStart, rowStart + rows): the macro holding the most of them
        uint64_t start = wRowStart, end = wRowStart + rows, busiest = 0;
        for (uint64_t m = start / macroRows; m * macroRows < end; ++m)
        {
            uint64_t lo = std::max<uint64_t>(start, m * macroRows);
            uint64_t hi = std::min<uint64_t>(end, (m + 1) * macroRows);
            busiest = std::max(busiest, hi - lo);
        }
        return busiest;
    }

    void
    IMC_DMA_Engine::startToken()
    {
        // CMD 3, run curToken: pass curToken % inPasses of token curToken / inPasses,
        // local read from the activation buffer, no DMA
        curInOff = (curToken % inPasses) * inOffStride;
        Addr src = srcAddr + (curToken / inPasses) * srcStride;
        schedule(dmaReadEvent, actRead(src, buffer, transferSize));
    }

    void
    IMC_DMA_Engine::ppuReady()
    {
        // Retry at the next clock edge, not from inside the PPU's event
        if (ppuStalled && !ppuRetryEvent.scheduled())
            schedule(ppuRetryEvent, clockEdge());
    }

    void
    IMC_DMA_Engine::computeDone()
    {
        // 1. Get the results from the Core
        const std::vector<int32_t> &results = core->getOutput();

        // CMD 3: the results go straight to the PPU, then the next token
        if (lastCommand == 3)
        {
            // No free PPU row buffer: keep the results and retry on ppuReady()
            if (!ppu->canAccept(curToken))
            {
                if (!ppuStalled)
                {
                    ppuStalled = true;
                    ppuStallStart = curTick();
                }
                return;
            }
            if (ppuStalled)
            {
                ppuStalled = false;
                ppuStallStats.stallTicks += curTick() - ppuStallStart;
            }
            ppu->pushResults(results, curToken);
            if (++curToken < nTokens * inPasses)
                startToken();
            else
                busy = false;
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

        // 3. Write back to DRAM
        dmaPort.dmaAction(MemCmd::WriteReq, dstAddr, resultBytes, &dmaWriteEvent, buffer, 0);
    }

    void
    IMC_DMA_Engine::dmaWriteDone()
    {
        // Write complete. Accelerator is now Idle.
        busy = false;
    }

    // =============================================================================
    //                            ACTIVATION BUFFER
    // =============================================================================

    void
    IMC_DMA_Engine::actTransferDone()
    {
        if (lastCommand == 4)
            actStats.loadBytes += transferSize;
        else if ( lastCommand == 5 )
            actStats.storeBytes += transferSize;
        else
            panic("IMC_DMA_Engine: actTransferDone called with invalid lastCommand %d", lastCommand);
        busy = false;
    }

    // the cost model is 1 cycle for the first actBytesPerCycle bytes, and 1 cycle for every actBytesPerCycle bytes after that
    Cycles
    IMC_DMA_Engine::actAccessCycles(uint64_t bytes) const
    {
        return Cycles(1 + (bytes + actBytesPerCycle - 1) / actBytesPerCycle);
    }

    // these two functions are used by the PPU to read and write 
    // its outputs into this engine's activation buffer
    Tick
    IMC_DMA_Engine::actRead(Addr off, uint8_t *out, uint64_t bytes)
    {
        checkActRange(off, bytes);
        // copy data from buffer to the output vector (ppu)
        std::copy(actBuf.begin() + off, actBuf.begin() + off + bytes, out);
        return clockEdge(actAccessCycles(bytes));
    }

    Tick
    IMC_DMA_Engine::actWrite(Addr off, const uint8_t *data, uint64_t bytes)
    {
        checkActRange(off, bytes);
        // copy data from the input vector (ppu) to the buffer
        std::copy(data, data + bytes, actBuf.begin() + off);
        markWritten(off, bytes);
        return clockEdge(actAccessCycles(bytes));
    }

    void
    IMC_DMA_Engine::checkActRange(Addr off, uint64_t bytes) const
    {
        if (off + bytes > actBuf.size())
            panic("IMC_DMA_Engine: activation buffer access [%#x, %#x) outside its %d bytes",
                  off, off + bytes, actBuf.size());
    }

    //used for profiling purposes just to know if everything is working as intended
    // without any overflow or out of bounds access
    void
    IMC_DMA_Engine::markWritten(Addr off, uint64_t bytes)
    {
        if (off + bytes > actStats.highWater.value())
            actStats.highWater = off + bytes;
    }

} // namespace gem5