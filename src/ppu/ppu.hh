#ifndef __PPU_PPU_HH__
#define __PPU_PPU_HH__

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
 * into the IMC's activation buffer. One job per token, in order; a job that arrives while the
 * PPU is busy waits in a queue. The arithmetic is exact (the same integer steps as the Python
 * golden), the timing is a formula per mode.
 */
class PPU : public BasicPioDevice
{
  private:
    const unsigned lanes;
    const unsigned requantExtra;
    const unsigned ropeExtra;
    const std::vector<int16_t> ropeCos; // Q14, [pos][i]
    const std::vector<int16_t> ropeSin;

    // --- Registers ---
    uint64_t mode = 0;
    uint64_t numElems = 0;  // values x token
    Addr dst = 0;
    uint64_t outStride = 0;
    uint64_t jobsDone = 0;
    Addr sxSrc = 0;
    int64_t invSout = 0;
    uint64_t posBase = 0;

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
    };
    Job cur;
    bool busy = false;
    // the jobs that arrive while the PPU is busy
    // tests showed that we never queue more than 1
    std::deque<Job> pending;
    std::vector<uint8_t> out;
    Tick startTick = 0;
    Tick outputStartTick = 0;

    void startJob(Job job);
    Cycles computeCycles() const;
    // The modes return the tick their input is ready (SX[t] read from the buffer)
    Tick scale(std::vector<__int128> &v); // v[c] = acc[c] * s_x s_w[c] / s_out, Q20
    Tick requant();                       // MODE 0
    Tick rope();                          // MODE 1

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
};

} // namespace gem5

#endif // __PPU_PPU_HH__
