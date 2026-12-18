#ifndef __PPU_PPU_HH__
#define __PPU_PPU_HH__

#include <array>
#include <deque>
#include <vector>

#include "base/statistics.hh"
#include "dev/io_device.hh"
#include "params/PPU.hh"

namespace gem5
{

class IMC_DMA_Engine;

/**
 * Post-processing unit: turns the int32 results of each IMC token into int8 and writes them
 * into the IMC's activation buffer. One job per token (MODE 2: per score row), in order; a job
 * that arrives while the PPU is busy waits in a queue. The arithmetic is exact (the same integer steps as the Python
 * golden), the timing is a formula per mode.
 */
class PPU : public BasicPioDevice
{
  private:
    const unsigned lanes;
    const unsigned requantExtra;
    const unsigned ropeExtra;
    const unsigned smExtra;
    const unsigned recipLatency;
    const unsigned rowBufRows;           // MODE 2 row buffers of rowBufSlots INT32
    static constexpr uint64_t rowBufSlots = 256;
    const std::vector<int16_t> ropeCos; // Q14, [pos][i]
    const std::vector<int16_t> ropeSin;
    std::array<uint8_t, 256> expLut;    // 127 * exp(-i / 16)

    // --- Registers ---
    uint64_t mode = 0;
    uint64_t numElems = 0;  // values x token
    Addr dst = 0;
    uint64_t outStride = 0;
    uint64_t headStride = 0; // 0 = row r at DST + r * outStride
    uint64_t jobsDone = 0;
    Addr sxSrc = 0;
    int64_t invSout = 0;
    uint64_t posBase = 0;
    // MODE 2 (softmax)
    uint64_t rowChunks = 0; // IMC runs per score row
    uint64_t smMask = 0;    // 0 = self (prefix + action keys up to t), 1 = cross (prefix)
    uint64_t smPrefix = 0;
    uint64_t smActBase = 0; // slot of the first action key
    Addr sumDst = 0;
    uint64_t smTokens = 0;  // rows per head: row r is token r % smTokens of head r / smTokens
    std::array<int64_t, 16> cRow{}; // per head: s_q s_k / sqrt(d) in Q28
    // MODE 3 (finish)
    int64_t multAtt = 0;    // s_v / s_att in Q20

    std::vector<int64_t> chanScale; // SW[c] of the weight tile in use
    IMC_DMA_Engine *imc = nullptr;

    // one job is processed at a time, the rest wait in a queue
    // each job is a token's int32 results, which are requantized and written to the IMC's activation buffer
    struct Job
    {
        uint64_t token = 0;
        uint64_t pos = 0; // RoPE position
        Addr dst = 0;
        std::vector<int32_t> acc; // the token's int32 results
        int32_t max = INT32_MIN;  // MODE 2: max over the valid keys
    };
    Job cur;
    Job filling; // MODE 2: the score row whose chunks are arriving
    int64_t rowSum = 0;
    uint64_t rowsHeld = 0; // row buffers in use, from a row's first chunk to its write
    bool busy = false;
    // the jobs that arrive while the PPU is busy
    // tests showed that we never queue more than 1
    std::deque<Job> pending;
    std::vector<uint8_t> out;
    Tick startTick = 0;
    Tick outputStartTick = 0;

    Addr outAddr(uint64_t row) const;
    void enqueue(Job job);
    void startJob(Job job);
    void pushChunk(const std::vector<int32_t> &results, uint64_t run);
    bool valid(uint64_t row, uint64_t slot) const;
    Cycles computeCycles() const;
    // The modes return the tick their input is ready (SX[t] read from the buffer)
    Tick scale(std::vector<__int128> &v); // v[c] = acc[c] * s_x s_w[c] / s_out, Q20
    Tick requant();                       // MODE 0
    Tick rope();                          // MODE 1
    Tick softmax();                       // MODE 2
    Tick finish();                        // MODE 3

    void computeDone();
    EventFunctionWrapper computeEvent;
    void writeDone();
    EventFunctionWrapper writeEvent;

    struct PPUStats : public statistics::Group
    {
        PPUStats(statistics::Group *parent);
        statistics::Scalar busyTicks;
        statistics::Scalar computeTicks;
        statistics::Scalar outputTicks;
        statistics::Scalar softmaxRows;
        statistics::Scalar finishRows;
    } stats;

  public:
    PARAMS(PPU);
    PPU(const Params &p);

    Tick read(PacketPtr pkt) override;
    Tick write(PacketPtr pkt) override;

    // Connects the PPU to the IMC
    void setImc(IMC_DMA_Engine *owner) { imc = owner; }

    // The per-channel scales SW of the weight tile in use
    void setChannelScales(const std::vector<uint8_t> &bytes);

    // CMD 3: token `token`'s int32 results (copied)
    void pushResults(const std::vector<int32_t> &results, uint64_t token);
    // False while a new score row finds no free row buffer (the IMC must wait)
    bool canAccept(uint64_t token) const;
};

} // namespace gem5

#endif // __PPU_PPU_HH__
