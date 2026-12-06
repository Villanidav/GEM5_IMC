#ifndef __PPU_STUB_PPU_STUB_HH__
#define __PPU_STUB_PPU_STUB_HH__

#include <deque>
#include <vector>

#include "base/statistics.hh"
#include "dev/dma_device.hh"
#include "params/PPUStub.hh"

namespace gem5
{

class IMC_DMA_Engine;

/**
 * PPUStub: a post-processing unit modeled like IMC_DMA_Engine.
 * A job: get N int32 (DMA read from memory, or handed over directly by the IMC)
 * -> MODE 0..2: requant (+ SiLU table / RoPE) -> wait the mode's latency
 * -> write N int8 (DMA or activation buffer) -> next job, or STATUS done.
 * MODE 3 (softmax) collects ROW_CHUNKS IMC tokens into one row buffer, then writes a uint8
 * P row and its INT32 sum into the activation buffer. MODE 4 (finish) divides a P @ V row by
 * that sum. The arithmetic is exact (same as the Python golden); only its timing is a formula.
 */
class PPUStub : public DmaDevice
{
  private:
    // --- configuration ---
    const Addr pioAddr;
    const Tick pioDelay;
    const unsigned lanes;
    const std::vector<int8_t> siluLut;
    const std::vector<uint8_t> expLut;    // MODE 3: P = expLut[d], d in 1/16-logit units
    const std::vector<int16_t> ropeCos;   // MODE 2, Q14, [pos][i]
    const std::vector<int16_t> ropeSin;
    const unsigned ropeHalf;
    const unsigned rowBufRows;            // MODE 3 row buffers (2 = double buffering)
    const unsigned inFifoEntries;         // MODE 0/1/2/4 input FIFO (N INT32 each); 0 = unlimited
    const unsigned rowBufSlots;           // INT32 slots per row buffer = P row length (256)

    // compute latency per mode (see PPUStub.py)
    const unsigned requantExtra;
    const unsigned siluExtra;
    const unsigned ropeExtra;
    const unsigned smSweeps;
    const unsigned smExtra;
    const unsigned recipLatency;
    Cycles computeCycles(uint64_t mode, uint64_t n) const;

    // --- registers ---
    Addr srcAddr = 0;
    Addr dstAddr = 0;
    uint64_t numElems = 0;
    uint64_t mode = 0;
    int64_t mult = 0;
    uint64_t shift = 0;
    uint64_t outStride = 0;   // chained mode: token t's output goes to DST + t * outStride
    uint64_t posBase = 0;     // RoPE: position of token 0 (token t -> posBase + t)
    bool chain = false;       // chained mode enabled (CHAIN register)
    bool outToActBuf = false; // OUT_TO_ACTBUF: write outputs into the IMC's activation buffer
    uint64_t rowChunks = 1;   // MODE 3: IMC tokens per row (chunk k -> slots k*N .. k*N+N-1)
    uint64_t smMask = 0;      // MODE 3: 0 = self-attention (causal action keys), 1 = cross
    uint64_t smPrefix = 0;    // MODE 3: prefix keys (always valid)
    uint64_t smKeys = 0;      // MODE 3: keys in the row (slots >= smKeys are masked)
    Addr sumDst = 0;          // MODE 3 / 4: row t's INT32 sum at buffer offset sumDst + 4 t
    uint64_t jobsDone = 0;    // JOBS_DONE (read-only): jobs finished since CHAIN was written
    // Rows of several heads in one chain: row r = head (r / SM_TOKENS), token t = r % SM_TOKENS.
    // t drives the causal mask and the RoPE position; the output goes to
    // DST + t * OUT_STRIDE + (r / SM_TOKENS) * OUT_HEAD_STRIDE. SM_TOKENS = 0: t = r (one head).
    uint64_t smTokens = 0;       // 0x90 SM_TOKENS
    uint64_t outHeadStride = 0;  // 0x98 OUT_HEAD_STRIDE
    uint64_t smHeadBase = 0;     // 0xA0 SM_HEAD_BASE: row r uses C_ROW[base + r / SM_TOKENS]
    uint64_t smActBase = 0;      // 0xA8 SM_ACT_BASE: slot of action key 0 (0 = SM_PREFIX)
    uint64_t tokenOf(uint64_t row) const { return smTokens ? row % smTokens : row; }
    uint64_t headOf(uint64_t row) const { return smTokens ? row / smTokens : 0; }

    // --- real scales (SCALE_MODE = 1), see process() ---
    // MODE 0 / 2 multiplier per token t and channel c, in fixed point:
    //   SXO    = (SX[t] * INV_SOUT + 2^15) >> 16          s_x[t] / s_out, Q24
    //   MULT_c = (SXO * SW[c] + 2^27) >> 28               s_x[t] s_w[c] / s_out, Q20
    // SX[t]: INT32 Q24 table in the activation buffer at SX_SRC (one per token);
    // SW[c]: INT32 Q24 per channel, loaded with the weight tile (IMC CMD 1, W_SCALE_BYTES);
    // INV_SOUT = round(2^16 / s_out), written once per projection.
    uint64_t scaleMode = 0;      // 0xB0 SCALE_MODE: 0 = one MULT register, 1 = real scales
    Addr sxSrc = 0;              // 0xB8 SX_SRC: buffer offset of the SX table
    int64_t invSout = 0;         // 0xC0 INV_SOUT
    static constexpr unsigned N_CROW = 16;
    int64_t cRow[N_CROW] = {};   // 0x100 + 8 i: C_ROW[i] = round(s_q[i] s_k / 8 * 2^SHIFT)
    std::vector<int64_t> chanScale;  // SW[c], Q24 (from the last weight tile)
    Addr outAddr(uint64_t row) const;
    IMC_DMA_Engine *actOwner = nullptr;  // set by the IMC that owns the activation buffer
    bool busy = false;
    bool done = false;

    // --- jobs ---
    struct Job
    {
        Addr src = 0;               // int32 input in memory (when !direct)
        Addr dst = 0;               // output: memory address, or buffer offset if toActBuf
        bool direct = false;        // input handed over by the IMC: no DMA read
        bool toActBuf = false;      // output into the IMC's activation buffer: no DMA write
        uint64_t pos = 0;           // RoPE position of this job's token
        uint64_t row = 0;           // MODE 3 / 4: row (query token) index
        uint64_t mode = 0;          // MODE when the job started
        std::vector<int32_t> data;  // the input values (when direct; MODE 3: the whole row)
    };
    Job cur;                        // job in flight
    std::deque<Job> pending;        // chained jobs waiting
    void enqueue(Job job);          // start now, or queue if busy
    void startJob(Job job);
    void process();                 // compute cur's output, then schedule the latency
    void elementwise();             // MODE 0..2
    void scaledElementwise();       // MODE 0 / 2 with SCALE_MODE = 1 (real scales)
    void softmaxRow();              // MODE 3
    void finishRow();               // MODE 4

    // MODE 3 row buffers: the row being filled, and how many rows are held
    // (filling + complete + in compute). A row is freed when its compute is done.
    Job filling;
    bool fillingActive = false;
    unsigned rowsOccupied = 0;
    void pushSoftmaxChunk(const std::vector<int32_t> &results, uint64_t token);
    int32_t rowSum = 0;             // MODE 3: sum of the P row in flight

    Tick startTick = 0;             // job start
    Tick computeStartTick = 0;      // input available, compute starts
    Tick inputReady = 0;            // the job's activation-buffer reads (SX, sums) are done
    Tick outputStartTick = 0;       // compute done, output starts
    std::vector<uint8_t> inBuf;     // DMA read buffer: N int32, little endian
    std::vector<int32_t> inVals;    // input values of the job in flight (MODE 0..2, 4)
    std::vector<uint8_t> outBuf;    // output bytes

    int8_t requant(int32_t acc) const;

    // --- events: DMA read done -> compute done -> DMA write done ---
    void readDone();
    EventFunctionWrapper readEvent;
    void computeDone();
    EventFunctionWrapper computeEvent;
    void writeDone();
    EventFunctionWrapper writeEvent;

    struct PPUStats : public statistics::Group
    {
        PPUStats(statistics::Group *parent);
        statistics::Scalar elementsProcessed;
        statistics::Scalar commands;
        statistics::Scalar directJobs;
        statistics::Scalar actBufJobs;
        statistics::Scalar busyTicks;
        statistics::Scalar computeTicks;  // input available -> compute done (the mode's latency)
        statistics::Scalar outputTicks;   // compute done -> output written (DMA or act buffer)
        statistics::Scalar softmaxRows;   // MODE 3 rows
        statistics::Scalar softmaxMasked; // MODE 3: masked slots among the filled ones
        statistics::Scalar finishRows;    // MODE 4 rows
        statistics::Scalar recipMaxRelErr; // MODE 4: max |r / (1/sum) - 1|
        statistics::Scalar chanScaleBytes; // SW bytes received with the weight tiles
        statistics::Scalar sxReadBytes;    // SX table bytes read from the activation buffer
        // Input queue, per mode (requant, silu, rope, softmax, finish): jobs waiting while the
        // PPU is busy (MODE 3: complete rows waiting). Depth = waiting jobs after a push.
        statistics::Vector queuePushes;    // jobs handed over
        statistics::Vector queueMaxDepth;  // deepest the queue got
        statistics::Vector queueDepthSum;  // depth seen at each push (mean = sum / pushes)
    } stats;

  public:
    PARAMS(PPUStub);
    PPUStub(const Params &p);

    void startup() override;  // prints the latency of every mode

    Tick read(PacketPtr pkt) override;
    Tick write(PacketPtr pkt) override;
    AddrRangeList getAddrRanges() const override;

    /**
     * Chained mode, through memory: the IMC has written token `token`'s int32 results at
     * `accAddr`. Processes them into DST + token * OUT_STRIDE (queued if busy).
     */
    void chainNotify(Addr accAddr, uint64_t token);

    /**
     * Chained mode, direct: the IMC hands over token `token`'s int32 results (copied).
     * MODE 0..2, 4: processes them into DST + token * OUT_STRIDE (queued if busy).
     * MODE 3: chunk token % ROW_CHUNKS of row token / ROW_CHUNKS.
     */
    void chainPushResults(const std::vector<int32_t> &results, uint64_t token);

    /** MODE 3: false when `token` starts a new row and every row buffer is held. */
    bool chainCanAccept(uint64_t token) const;

    /** Called by the IMC that owns the activation buffer (used with OUT_TO_ACTBUF). */
    void setActBufferOwner(IMC_DMA_Engine *imc) { actOwner = imc; }

    /** The per-channel scales SW (INT32 Q24, little endian) that came with a weight tile. */
    void loadChannelScales(const uint8_t *data, uint64_t bytes);
};

} // namespace gem5

#endif // __PPU_STUB_PPU_STUB_HH__
