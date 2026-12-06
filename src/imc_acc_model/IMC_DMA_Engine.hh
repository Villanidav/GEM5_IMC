#ifndef __IMC_ACC_MODEL_IMC_DMA_ENGINE_HH__
#define __IMC_ACC_MODEL_IMC_DMA_ENGINE_HH__

#include "base/statistics.hh"
#include "dev/dma_device.hh"
#include "params/IMC_DMA_Engine.hh"
#include "imc_acc_model/digital_imc_core.hh"

namespace gem5
{

    class PPUStub;

    class IMC_DMA_Engine : public DmaDevice
    {
    private:
        // --- Hardware Links ---
        DigitalIMCCore *core;
        PPUStub *ppu; // optional: notified after each token of CMD 3 (chained mode)

        // --- Configuration Variables ---
        Addr pioAddr;
        Tick pioDelay;

        // --- Registers (Memory Map) ---
        Addr srcAddr;
        Addr dstAddr;
        Addr weightAddr;
        uint32_t transferSize;
        int bankID;
        int activeCols;
        int activeRows;

        bool busy;
        int lastCommand;

        // --- CMD 3 ("run N tokens") ---
        uint64_t nTokens;   // 0x48
        uint64_t srcStride; // 0x50
        uint64_t dstStride; // 0x58
        uint64_t curToken;  // token being processed
        Addr curDst;        // where the current token's int32 results go
        bool ppuDirect;     // 0x60: CMD 3 hands the int32 results to the PPU, no DMA write
        void startToken();  // DMA-read token curToken (CMD 3)
        void tokenDone();   // CMD 3: next token, or idle after the last

        // --- Internal Buffers ---
        uint8_t *buffer;
        uint32_t bufferSize;

        // --- Event Handlers ---
        void dmaReadDone();
        EventFunctionWrapper dmaReadEvent;

        void computeDone();
        EventFunctionWrapper computeEvent;

        void dmaWriteDone();
        EventFunctionWrapper dmaWriteEvent;

        // --- Activation buffer ---
        std::vector<uint8_t> actBuf;
        const unsigned actBytesPerCycle;
        const unsigned actAccessCyc;
        const unsigned actPorts;   // 0 = ideal (any number of accesses at once), 1 = single port
        Tick actPortFree = 0;      // single port: busy until this tick
        Addr actOffset;    // 0x68: buffer offset for CMD 4 / CMD 5
        bool srcInActBuf;  // 0x70: CMD 3 reads tokens from the buffer (SRC = buffer offset)

        // --- CMD 1 (load weights) format ---
        int wBits;         // 0x78: 0 = the core's bw, or 4 / 8 for this load
        int wLayout;       // 0x80: 0 = column-major, 1 = row-major, 2 = stacked K^T (8-bit)
        bool wgtInActBuf;  // 0x88 SRC_SEL: 0 = WGT is a memory address, 1 = a buffer offset
        int wTileRows = 0; // 0xA8: WLAYOUT 2: rows per K^T tile; WLAYOUT 1: > 0 stacks the rows
        int wRowStart = 0; // 0xB0 W_ROW_START: first virtual row written
        bool wNoClear = false; // 0xB8 W_NO_CLEAR: 1 = keep the rows this load does not write
        uint64_t wScaleBytes = 0; // 0xC0 W_SCALE_BYTES: per-channel scales after the weights
                                  // (memory loads only), handed to the PPU

        // --- CMD 3 input placement (sum-5 mode: the input offset selects a stacked tile) ---
        // Token i of a CMD 3: source token i / IN_PASSES, pass i % IN_PASSES; its bytes are
        // placed at element IN_OFFSET + pass * IN_OFF_STRIDE of the input, the rest is zero.
        uint64_t inOffset = 0;     // 0x90
        uint64_t inPasses = 1;     // 0x98
        uint64_t inOffStride = 0;  // 0xA0
        uint64_t curInOff = 0;     // input offset of the token in flight

        // --- CMD 1 timing: load = max(read, min(rows, macro_rows)) (+ transpose fill) ---
        const unsigned macroRows;    // input rows per physical macro (each has its own write port)
        const unsigned transposeFillCyc;
        Tick wgtWriteEnd;            // DMA loads: when the macros' row writes finish
        // Row-write cycles of a load: the busiest macro row (the stacked macros write in parallel)
        uint64_t writeCyclesFor(uint64_t size, int cols, int bits, int layout, int tileRows,
                                int rowStart) const;
        uint64_t writeCycles() const; // of the CMD 1 registers
        bool viaTransposer(int layout, int bits) const;  // COL / stacked 8-bit from the buffer
        void wgtLoadDone();          // macro written: idle
        EventFunctionWrapper wgtLoadEvent;

        struct TransposeStats : public statistics::Group
        {
            TransposeStats(statistics::Group *parent);
            statistics::Scalar tiles;  // tiles through the transpose buffer
            statistics::Scalar bytes;
        } transposeStats;

        void checkActRange(Addr off, uint64_t bytes) const;

        void actLoadDone();   // CMD 4 finished
        EventFunctionWrapper actLoadEvent;
        void actStoreDone();  // CMD 5 finished
        EventFunctionWrapper actStoreEvent;

        struct ActStats : public statistics::Group
        {
            ActStats(statistics::Group *parent);
            statistics::Scalar loadBytes;   // memory -> buffer (CMD 4)
            statistics::Scalar storeBytes;  // buffer -> memory (CMD 5)
            statistics::Scalar readBytes;   // buffer -> macro (CMD 3, SRC_IN_ACTBUF)
            statistics::Scalar writeBytes;  // PPU -> buffer (OUT_TO_ACTBUF)
            statistics::Scalar wgtReadBytes; // buffer -> weight array (CMD 1, SRC_SEL = 1)
            statistics::Scalar ppuReadBytes; // buffer -> PPU (MODE 4 row sums)
            statistics::Scalar highWater;    // highest buffer byte written (+1)
            statistics::Scalar wScaleBytes;  // per-channel scales DMA'd with the weight tiles
        } actStats;
        void markWritten(Addr off, uint64_t bytes);  // updates the high-water mark

        // --- Back-pressure from the PPU (CMD 3 with PPU_DIRECT) ---
        // When the PPU cannot take a token (its row buffers are full), the token's results stay
        // in the core's output and the IMC waits; the PPU calls ppuReady() when a row frees up.
        bool ppuStalled = false;
        Tick ppuStallStart = 0;
        EventFunctionWrapper ppuRetryEvent;  // retries computeDone()

        struct PpuStallStats : public statistics::Group
        {
            PpuStallStats(statistics::Group *parent);
            statistics::Scalar stalls;
            statistics::Scalar stallTicks;
        } ppuStallStats;

        // --- LOAD channel (registers 0x100..0x158): weight loads into any bank, running at the
        //     same time as the compute channel (CMD 3 on C_BANK). Same timing as CMD 1:
        //     max(data arrival, row writes) (+ transposer fill). STATUS bit1 = load busy. ---
        Addr lSrc = 0;             // 0x100 L_SRC: memory address, or buffer offset if L_SRC_SEL
        bool lSrcSel = false;      // 0x108 L_SRC_SEL: 0 = memory (DMA), 1 = activation buffer
        uint64_t lSize = 0;        // 0x110 L_SIZE: weight bytes
        int lCols = 0;             // 0x118 L_COLS: active columns
        int lRowStart = 0;         // 0x120 L_ROW_START
        int lLayout = 0;           // 0x128 L_LAYOUT
        int lTileRows = 0;         // 0x130 L_TILE_ROWS
        uint64_t lScaleBytes = 0;  // 0x138 L_SCALE_BYTES: channel scales after the weights
        bool lNoClear = false;     // 0x140 L_NO_CLEAR
        int lBank = 0;             // 0x148 L_BANK
        int lBits = 0;             // 0x150 L_WBITS (0 = the core's bw)
                                   // 0x158 L_CMD (1 = start)
        int cBank = 0;             // 0x160 C_BANK: the bank CMD 2/3 compute with (BANK sets it too)
                                   // 0x168 NUM_BANKS (read-only)
        bool lBusy = false;
        Tick lWriteEnd = 0;
        std::vector<uint8_t> lBuf; // simulator landing area of the load channel's DMA
        void loadStart();
        void loadDataReady();      // DMA data arrived: done now or when the row writes end
        void loadDone();           // weights written into lBank
        EventFunctionWrapper lDataEvent;
        EventFunctionWrapper lDoneEvent;

        // Per-channel scales of the tile in each bank; handed to the PPU when CMD 3 starts on
        // that bank (so a prefetched tile's scales never replace the ones in use)
        std::vector<std::vector<uint8_t>> bankScales;
        void storeBankScales(int bank, const uint8_t *data, uint64_t bytes);

        // Busy-time accounting of the two channels
        Tick busyMark = 0;
        void accountBusy();
        void setBusy(bool b);
        void setLoadBusy(bool b);

        struct ChannelStats : public statistics::Group
        {
            ChannelStats(statistics::Group *parent);
            statistics::Scalar loads;            // loads started on the load channel
            statistics::Scalar loadBusyTicks;    // load channel busy
            statistics::Scalar computeBusyTicks; // compute channel busy (CMD 1..5)
            statistics::Scalar overlapTicks;     // both busy at the same time
        } chanStats;

        struct PortStats : public statistics::Group
        {
            PortStats(statistics::Group *parent);
            statistics::Vector accesses;   // per client (imc_read, load_read, ppu_write, ppu_read)
            statistics::Vector waitTicks;  // waiting for the port, per client
            statistics::Scalar busyTicks;  // port occupied
        } portStats;

    public:
        // Activation-buffer clients (port statistics)
        enum ActClient { ACT_IMC_READ = 0, ACT_LOAD_READ, ACT_PPU_WRITE, ACT_PPU_READ, ACT_CLIENTS };

        /**
         * One timed access of `bytes` to the activation buffer, not before `after`; returns the tick
         * it completes (1 + ceil(bytes / bytes_per_cycle) IMC cycles). Single port: one access at a
         * time, in request order; ideal: no waiting.
         */
        Tick actReserve(uint64_t bytes, int client, Tick after = 0);
        /** The PPU's small reads (SX[t], row sums): timed on the single port, free if ideal. */
        Tick actReadTimed(uint64_t bytes);
        void resetStats() override;
        void preDumpStats() override;
        // This typedef is required for the Params to work correctly
        typedef IMC_DMA_EngineParams Params;
        const Params &params() const { return (const Params &)_params; }

        IMC_DMA_Engine(const Params &p);
        ~IMC_DMA_Engine();

        // --- PIO Interface (CPU -> Accelerator) ---
        Tick read(PacketPtr pkt) override;
        Tick write(PacketPtr pkt) override;
        AddrRangeList getAddrRanges() const override;

        // --- Activation buffer interface for the PPU (OUT_TO_ACTBUF, MODE 4 sums) ---
        void actWrite(Addr off, const uint8_t *data, uint64_t bytes);
        void actRead(Addr off, uint8_t *out, uint64_t bytes);
        Cycles actAccessCycles(uint64_t bytes) const;

        // --- PPU back-pressure: a row buffer is free again ---
        void ppuReady();
    };

} // namespace gem5

#endif // __IMC_ACC_MODEL_IMC_DMA_ENGINE_HH__