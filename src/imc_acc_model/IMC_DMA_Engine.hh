#ifndef __IMC_ACC_MODEL_IMC_DMA_ENGINE_HH__
#define __IMC_ACC_MODEL_IMC_DMA_ENGINE_HH__

#include "base/statistics.hh"
#include "dev/dma_device.hh"
#include "params/IMC_DMA_Engine.hh"
#include "imc_acc_model/digital_imc_core.hh"

namespace gem5
{

    class PPU;

    class IMC_DMA_Engine : public DmaDevice
    {
    private:
        // --- Hardware Links ---
        DigitalIMCCore *core;
        PPU *ppu; // receives the int32 results of CMD 3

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

        // --- Activation Buffer ---
        std::vector<uint8_t> actBuf;
        Addr actOffset; // buffer offset of CMD 4 / CMD 5
        const unsigned actBytesPerCycle;

        Cycles actAccessCycles(uint64_t bytes) const; // local access: 1 + ceil(bytes / width)
        void checkActRange(Addr off, uint64_t bytes) const;
        void markWritten(Addr off, uint64_t bytes); // updates the high-water mark

        void actTransferDone(); // CMD 4 / CMD 5 finished
        EventFunctionWrapper actTransferEvent;

        struct ActStats : public statistics::Group
        {
            ActStats(statistics::Group *parent);
            statistics::Scalar loadBytes;  // memory -> buffer (CMD 4)
            statistics::Scalar storeBytes; // buffer -> memory (CMD 5)
            statistics::Scalar highWater;  // highest buffer byte written + 1
            statistics::Scalar weightReadBytes; // buffer -> weight array (CMD 1)
        } actStats;

        // --- CMD 1 Weight Format (see DigitalIMCCore::setWeights) ---
        const unsigned macroRows;
        bool wSrcSel = false;  // 0 = weightAddr is a memory address, 1 = a buffer offset
        int wBits = 0;
        int wLayout = 0;
        int wRowStart = 0;
        int wRowsPerMacro = 0;
        bool wNoClear = false;

        // --- CMD 1 Timing: each macro writes one row per cycle, all macros in parallel ---
        const unsigned transposeFillCycles;
        Tick wgtWriteEnd = 0;         // memory loads: when the row writes end
        uint64_t writeCycles() const; // row writes of the busiest macro
        EventFunctionWrapper wgtLoadEvent;

        struct TransposeStats : public statistics::Group
        {
            TransposeStats(statistics::Group *parent);
            statistics::Scalar tiles; // tiles loaded through the transpose buffer
            statistics::Scalar bytes;
        } transposeStats;

        // --- CMD 3: run N tokens from the activation buffer through the PPU ---
        uint64_t nTokens = 0;   // token t is read at srcAddr + t * srcStride
        uint64_t srcStride = 0;
        // Each token runs inPasses times, pass p places it at input row p * inOffStride
        uint64_t inPasses = 1;
        uint64_t inOffStride = 0;
        uint64_t curInOff = 0;
        uint64_t curToken = 0;
        void startToken();

        // The IMC waits, holding its results, while the PPU has no free row buffer
        bool ppuStalled = false;
        Tick ppuStallStart = 0;
        EventFunctionWrapper ppuRetryEvent;

        struct PpuStallStats : public statistics::Group
        {
            PpuStallStats(statistics::Group *parent);
            statistics::Scalar stallTicks;
        } ppuStallStats;

        // --- Per-channel scales of the tile in each bank (W_SCALE_BYTES after the weights),
        //     handed to the PPU when CMD 3 starts on that bank ---
        uint64_t wScaleBytes = 0;
        std::vector<std::vector<uint8_t>> bankScales;

    public:
        // This typedef is required for the Params to work correctly
        typedef IMC_DMA_EngineParams Params;
        const Params &params() const { return (const Params &)_params; }

        IMC_DMA_Engine(const Params &p);
        ~IMC_DMA_Engine();

        // --- PIO Interface (CPU -> Accelerator) ---
        Tick read(PacketPtr pkt) override;
        Tick write(PacketPtr pkt) override;
        AddrRangeList getAddrRanges() const override;

        // --- Activation buffer access for the PPU: returns the tick the access ends ---
        Tick actRead(Addr off, uint8_t *out, uint64_t bytes);
        Tick actWrite(Addr off, const uint8_t *data, uint64_t bytes);

        // The PPU freed a row buffer: a stalled CMD 3 can go on
        void ppuReady();
    };

} // namespace gem5

#endif // __IMC_ACC_MODEL_IMC_DMA_ENGINE_HH__