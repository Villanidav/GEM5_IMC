#ifndef __IMC_ACC_MODEL_DIGITAL_IMC_CORE_HH__
#define __IMC_ACC_MODEL_DIGITAL_IMC_CORE_HH__

#include <vector>
#include "params/DigitalIMCCore.hh"
#include "sim/clocked_object.hh"
#include "base/statistics.hh" // Required for the stats struct

namespace gem5
{
    /**
     * DigitalIMCCore: The computational heart of the IMC Accelerator.
     * This class is a purely functional model of the validated IMC logic.
     * It does not handle gem5 events or timing directly; it relies on
     * the parent (IMCAccelerator) to schedule execution.
     */

    class DigitalIMCCore : public ClockedObject
    {
    private:
        // 1. Configuration Parameters
        const int Di;             // number of inputs to the IMC
        const int Do_dim;         // number of outputs to the IMC
        const int M;              // multiplexing factor, so the number of weights that share the same
                                  // logic for multiplication and adder tree so they need to be processed sequentially
        const int numMacros;      //
        const int numWeightBanks; // this allows supporting simultaneous MAC and write

        const int Bi;            // input bit precision
        const int Bw;            // weight bit precision
        const int Bcycles;       // number of input bits processed per cycle
        const bool inputSigned;  // is input signed
        const bool weightSigned; // is weights signed

        const double energyPerMacFj; // energy per MAC operation

        // Internal registers to store these values
        int regActiveCols;      // number of columns filled in the IMC(number of outputs/filters)
        int regActiveRows;      // number of rows filled in the IMC(number of inputs)
        int currentComputeBank; // which bank of weighs is currently used
        std::vector<int> bankBits; // weight bits of what each bank holds (set by setWeights)

        // --- 2. Data Buffers ---
        std::vector<uint8_t> inputBuffer;
        std::vector<uint8_t> weightBuffer;
        std::vector<int32_t> outputBuffer;

        // --- 3. The Math Logic ---
        // This is the function containing your validated loops
        void performFunctionalCompute();

        // General decoder that handles any bit width (4, 8, etc.)
        int32_t decodeValue(uint8_t val, int bits, bool isSigned);

    protected:
        // --- 4. Statistics ---
        struct IMCStats : public statistics::Group
        {
            IMCStats(statistics::Group *parent);

            statistics::Scalar totalOps;
            statistics::Scalar totalEnergyFj;
            statistics::Scalar totalProcessingLatency;
        } stats;

    public:
        DigitalIMCCore(const DigitalIMCCoreParams &p);
        virtual ~DigitalIMCCore() = default;

        // --- The Parent Interface ---
        int getBw() const { return Bw; }
        int getBi() const { return Bi; }
        int getDi() const { return Di; }
        int getDo() const { return Do_dim; }
        int getM() const { return M; }
        int getNumMacros() const { return numMacros; }
        int getNumWeightBanks() const { return numWeightBanks; }

        // 1. Write Inputs (Standard broadcast)
        void setInputs(const std::vector<uint8_t> &in);

        // 2. Write Weights (To a specific background bank)
        //    wbits:  0 = the configured bw, or 4 / 8 for this load
        //    layout: 0 = column-major (a column's weights are contiguous bytes),
        //            1 = row-major (a row's weights, one per column, are contiguous; 8-bit only)
        //            2 = stacked K^T (8-bit only): `in` is token-major K, tileRows bytes per key;
        //                key s goes to column s % activeCols, rows (s / activeCols) * stackStride
        //                + 0..tileRows-1.
        //    rowStart: first virtual row written (every layout); layout 1 with tileRows > 0
        //              stacks its rows: row r -> rowStart + (r / tileRows) * stackStride + r % tileRows
        //    noClear:  false = zero every row of the active columns first (rows not written
        //              read as 0); true = keep them (a tile built from several loads)
        void setWeights(const std::vector<uint8_t> &in, int bankID, int activeCols,
                        int wbits = 0, int layout = 0, int tileRows = 0, int stackStride = 0,
                        int rowStart = 0, bool noClear = false);

        // 3. Configure Gating (The "Shape" of the computation)
        void setActiveDimensions(int activeCols, int activeRows);

        // 4. Select Active Bank (Switch buffers)
        void setComputeBank(int bankID);

        /**
         * execute: Triggers the computation.
         * The Wrapper calls this exactly when the timer expires.
         */
        void execute();

        /**
         * getLatencyTicks: Calculates the execution duration.
         * The Wrapper uses this to schedule the "Done" event.
         * Returns: The number of gem5 Ticks the operation takes.
         */
        Cycles getLatencyCycles() const;

        /**
         * getOutput: Retrieves the results.
         * Called by the Wrapper to write data back to the Scratchpad.
         */
        const std::vector<int32_t> &getOutput() const;

        // Updated Buffer Clear method
        void clearInputBuffer()
        {
            // Fills with actual zeros, keeping the memory allocated (fast)
            std::fill(inputBuffer.begin(), inputBuffer.end(), 0);
        }
    };

} // namespace gem5

#endif // __IMC_ACC_MODEL_DIGITAL_IMC_CORE_HH__
