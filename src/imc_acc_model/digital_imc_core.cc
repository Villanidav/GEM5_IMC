#include "imc_acc_model/digital_imc_core.hh"
#include <cmath>
#include "base/trace.hh"
#include "debug/IMCAcc.hh"
#include "sim/core.hh"

namespace gem5
{

    DigitalIMCCore::DigitalIMCCore(const DigitalIMCCoreParams &p) : ClockedObject(p),
                                                                    // Initialize ALL const variables defined in .hh
                                                                    Di(p.di),
                                                                    Do_dim(p.do_dim),
                                                                    M(p.m_batches),
                                                                    numMacros(p.num_macros),
                                                                    numWeightBanks(p.num_weight_banks),
                                                                    Bi(p.bi), // Added
                                                                    Bw(p.bw), // Added
                                                                    Bcycles(p.bcycles),
                                                                    inputSigned(p.input_signed),
                                                                    weightSigned(p.weight_signed),
                                                                    energyPerMacFj(p.energy_per_mac_fj),
                                                                    stats(this) // Initialize stats group
    {
        // Resize output buffer based on your logic
        inputBuffer.resize(Di * M, 0);
        weightBuffer.resize(Di * M * Do_dim * numMacros * numWeightBanks, 0);
        outputBuffer.resize(Do_dim * numMacros, 0);
        // --- 2. Initialize Registers ---
        regActiveCols = numMacros * Do_dim; // Default to Max
        regActiveRows = Di * M;             // Default to Max
        currentComputeBank = 0;             // Default to Bank 0
        bankBits.assign(numWeightBanks, Bw); // until a load says otherwise
    }

    DigitalIMCCore::IMCStats::IMCStats(statistics::Group *parent)
        : statistics::Group(parent),
          totalOps(this, "total_ops", "Total Operations Executed"),
          totalEnergyFj(this, "total_energy_fj", "Total Energy (fJ)"),
          totalProcessingLatency(this, "total_processing_latency", "Total execution time in Ticks")
    {
    }

    int32_t DigitalIMCCore::decodeValue(uint8_t val, int bits, bool isSigned)
    {
        // 1. Mask the value to the correct width (e.g., 0xF for 4-bit, 0xFF for 8-bit)
        int32_t mask = (1 << bits) - 1;
        val &= mask;

        if (!isSigned)
            return (int32_t)val;

        // 2. Check Sign Bit (The MSB of the defined width)
        // For 4-bit, sign bit is bit 3 (1000 = 8)
        // For 8-bit, sign bit is bit 7 (10000000 = 128)
        int32_t signBit = 1 << (bits - 1);

        if (val & signBit)
        {
            // Sign Extension: If 4-bit value is 1010 (10), we want 1111...1010 (-6)
            // We subtract 2^bits. e.g., 10 - 16 = -6.
            return (int32_t)val - (1 << bits);
        }

        return (int32_t)val;
    }
    void DigitalIMCCore::setComputeBank(int bankID)
    {
        if (bankID >= numWeightBanks)
        {
            panic("DigitalIMCCore: Requesting invalid bank ID %d (Max %d)", bankID, numWeightBanks);
        }
        currentComputeBank = bankID;
    }

    void DigitalIMCCore::setWeights(const std::vector<uint8_t> &in, int bankID, int activeCols,
                                    int wbits, int layout, int tileRows, int stackStride,
                                    int rowStart, bool noClear)
    {
        DPRINTF(IMCAcc, "setWeights: Bank=%d, ActiveCols=%d, Bytes=%d, Bits=%d, Layout=%d, "
                "RowStart=%d, NoClear=%d\n",
                bankID, activeCols, in.size(), wbits, layout, rowStart, noClear);

        if (bankID >= numWeightBanks)
            panic("Invalid Bank ID!");

        // 1. Calculate Physical Hardware Stride
        // HW_MAX_ROWS = Di * M (e.g., 144)
        size_t hwStride = Di * M;
        size_t bankOffset = bankID * (hwStride * Do_dim * numMacros);

        // 2. Safety Check
        if (activeCols <= 0 || in.empty())
            return;

        // 3. Weight format of this load (0 = the configured bw)
        const int bits = wbits ? wbits : Bw;
        if (bits != 4 && bits != 8)
            panic("DigitalIMCCore: weight bits must be 4 or 8 (got %d)", bits);
        if (activeCols > Do_dim * numMacros)
            panic("DigitalIMCCore: %d active columns, the array has %d", activeCols, Do_dim * numMacros);
        bankBits[bankID] = bits;   // the compute decodes this bank with these bits
        if (rowStart < 0 || (size_t)rowStart >= hwStride)
            panic("DigitalIMCCore: weight row start %d outside the array's %d rows",
                  rowStart, hwStride);

        // Clear: unless noClear, every row of the active columns is zeroed first, so the rows
        // this load does not write read as 0. A tile built from several loads: the first one
        // clears, the others use noClear (W_NO_CLEAR = 1).
        if (!noClear)
            for (int col = 0; col < activeCols; ++col)
                std::fill(weightBuffer.begin() + bankOffset + col * hwStride,
                          weightBuffer.begin() + bankOffset + (col + 1) * hwStride, 0);

        if (layout == 2)
        {
            // --- STACKED K^T (8-bit): tile k = keys k*activeCols .. k*activeCols + activeCols-1,
            // at rows rowStart + k*stackStride .. + tileRows-1 (macro row k). In sum-5 mode the
            // input selects the tile: only its rows carry non-zero inputs. ---
            if (bits != 8)
                panic("DigitalIMCCore: stacked K^T layout is supported for 8-bit only");
            if (tileRows <= 0 || stackStride < tileRows)
                panic("DigitalIMCCore: stacked K^T needs 0 < tile rows (%d) <= stack stride (%d)",
                      tileRows, stackStride);
            if (in.size() % tileRows != 0)
                panic("DigitalIMCCore: %d bytes is not a whole number of %d-byte keys",
                      in.size(), tileRows);
            const size_t keys = in.size() / tileRows;
            const size_t tiles = (keys + activeCols - 1) / activeCols;
            if (rowStart + (tiles - 1) * stackStride + tileRows > hwStride)
                panic("DigitalIMCCore: %d tiles x %d rows from row %d exceed the array's %d rows",
                      tiles, stackStride, rowStart, hwStride);
            for (size_t s = 0; s < keys; ++s)
            {
                const size_t dest = bankOffset + (s % activeCols) * hwStride + rowStart +
                                    (s / activeCols) * stackStride;
                for (int d = 0; d < tileRows; ++d)
                    weightBuffer[dest + d] = in[s * tileRows + d];
            }
            return;
        }
        if (layout == 1)
        {
            // --- ROW-MAJOR (8-bit): row r = bytes [r*activeCols, (r+1)*activeCols), one per column,
            // written to virtual row rowStart + r; with tileRows > 0 the rows are stacked tiles:
            // row r -> rowStart + (r / tileRows) * stackStride + r % tileRows (macro row r / tileRows).
            if (bits != 8)
                panic("DigitalIMCCore: row-major weight layout is supported for 8-bit only");
            if (in.size() % activeCols != 0)
                panic("DigitalIMCCore: %d bytes is not a whole number of %d-column rows",
                      in.size(), activeCols);
            if (tileRows > 0 && stackStride < tileRows)
                panic("DigitalIMCCore: stacked rows need tile rows (%d) <= stack stride (%d)",
                      tileRows, stackStride);
            const size_t rows = in.size() / activeCols;
            for (size_t r = 0; r < rows; ++r)
            {
                const size_t vr = tileRows > 0
                    ? rowStart + (r / tileRows) * stackStride + r % tileRows
                    : rowStart + r;
                if (vr >= hwStride)
                    panic("DigitalIMCCore: row %d goes to virtual row %d, the array has %d",
                          r, vr, hwStride);
                for (int col = 0; col < activeCols; ++col)
                    weightBuffer[bankOffset + col * hwStride + vr] = in[r * activeCols + col];
            }
            return;
        }
        if (layout != 0)
            panic("DigitalIMCCore: weight layout must be 0 (column-major), 1 (row-major) "
                  "or 2 (stacked K^T)");
        if (in.size() % activeCols != 0)
            panic("DigitalIMCCore: %d bytes is not a whole number of %d columns", in.size(), activeCols);
        if (rowStart + (in.size() / activeCols) * (bits == 4 ? 2 : 1) > hwStride)
            panic("DigitalIMCCore: column from row %d longer than the array's %d rows",
                  rowStart, hwStride);

        // --- COLUMN-MAJOR (Jreige's layout) ---
        bool is4BitMode = (bits == 4);

        if (is4BitMode)
        {
            // --- 4-BIT UNPACKING + STRIDING ---

            // Logic: Input is packed bytes. 1 Byte = 2 Weights.
            // We need to calculate how many bytes belong to ONE column.
            size_t bytesPerCol = in.size() / activeCols;

            for (int col = 0; col < activeCols; ++col)
            {
                // Destination: Where this column starts in the sparse array
                // e.g. Col 0 @ 0, Col 1 @ 144... (+ the load's first row)
                size_t destIdx = bankOffset + (col * hwStride) + rowStart;

                // Source: Where this column starts in the packed input vector
                size_t srcIdx = col * bytesPerCol;

                // Inner Loop: Unpack one column
                for (size_t i = 0; i < bytesPerCol; ++i)
                {
                    uint8_t packed = in[srcIdx + i];

                    // Lower 4 bits -> Weight 2*i
                    weightBuffer[destIdx + (2 * i)] = packed & 0xF;

                    // Upper 4 bits -> Weight 2*i + 1
                    weightBuffer[destIdx + (2 * i) + 1] = (packed >> 4) & 0xF;
                }
            }
        }
        else
        {
            // --- 8-BIT COPY + STRIDING ---

            // Logic: 1 Byte = 1 Weight.
            size_t rowsPerCol = in.size() / activeCols;

            for (int col = 0; col < activeCols; ++col)
            {
                // Destination: Sparse Stride (e.g. 144) (+ the load's first row)
                size_t destIdx = bankOffset + (col * hwStride) + rowStart;

                // Source: Contiguous (Packed)
                size_t srcIdx = col * rowsPerCol;

                // Copy the column
                for (size_t r = 0; r < rowsPerCol; ++r)
                {
                    weightBuffer[destIdx + r] = in[srcIdx + r];
                }
            }
        }
    }

    void DigitalIMCCore::setInputs(const std::vector<uint8_t> &in)
    {

        DPRINTF(IMCAcc, "setInputs: Bytes=%d, PackedMode=%d\n", in.size(), (Bi == 4));
        // 1. Safety Clear: Wipe old data to prevent "ghost" signals
        clearInputBuffer();

        // Calculate how many Logical Values (pixels/activations) the hardware expects
        size_t logicalSize = Di * M;

        // 2. CHECK: Is the input PACKED
        bool isPacked = (Bi == 4) && (in.size() <= (logicalSize + 1) / 2);

        if (isPacked)
        {
            // --- UNPACKING LOOP ---
            for (size_t i = 0; i < in.size(); ++i)
            {
                uint8_t packed = in[i];

                // Nibble 0 (Lower 4 bits) -> Index 2*i
                if ((2 * i) < inputBuffer.size())
                {
                    inputBuffer[2 * i] = packed & 0xF;
                }

                // Nibble 1 (Upper 4 bits) -> Index 2*i + 1
                if ((2 * i + 1) < inputBuffer.size())
                {
                    inputBuffer[2 * i + 1] = (packed >> 4) & 0xF;
                }
            }
        }
        else
        {
            // --- STANDARD COPY (Already Unpacked / 8-bit Mode) ---
            if (in.size() > inputBuffer.size())
            {
                panic("Input size (%d) exceeds Core buffer capacity (%d)!",
                      in.size(), inputBuffer.size());
            }
            std::copy(in.begin(), in.end(), inputBuffer.begin());
        }
    }

    Cycles DigitalIMCCore::getLatencyCycles() const
    {
        // 1. Calculate how many serial batches are actually needed based on Active Rows
        int batchesNeeded = (regActiveRows + Di - 1) / Di;

        // 2. Compute Latency
        double cycles_per_op = (double)Bi / (double)Bcycles;
        double total_cycles = batchesNeeded * cycles_per_op;

        return Cycles((uint64_t)std::ceil(total_cycles));
    }

    void DigitalIMCCore::execute()
    {
        performFunctionalCompute();

        // 1. Calculate how long it took
        Cycles lat = getLatencyCycles();

        // 2. Update the Total Latency Statistic
        // Convert Cycles -> Ticks because gem5 stats usually track time in Ticks
        stats.totalProcessingLatency += cyclesToTicks(lat);
    }

    const std::vector<int32_t> &DigitalIMCCore::getOutput() const
    {
        return outputBuffer;
    }

    void DigitalIMCCore::setActiveDimensions(int activeCols, int activeRows)
    {
        // Clamp to hardware limits to prevent segfaults
        int maxCols = numMacros * Do_dim;
        int maxRows = Di * M;

        if (activeCols > maxCols)
            activeCols = maxCols;
        if (activeRows > maxRows)
            activeRows = maxRows;

        // Set Registers
        regActiveCols = activeCols;
        regActiveRows = activeRows;
    }

    void
    DigitalIMCCore::performFunctionalCompute()
    {
        if (inputBuffer.empty() || weightBuffer.empty())
            return;

        DPRINTF(IMCAcc, "Compute Start: ActiveRows=%d, ActiveCols=%d, Bank=%d\n",
                regActiveRows, regActiveCols, currentComputeBank);

        // Simulates the "Clear Accumulators" signal at the start of a cycle.
        std::fill(outputBuffer.begin(), outputBuffer.end(), 0);

        long long currentRunOps = 0;
        double currentRunEnergy = 0.0;

        size_t bankSize = (Di * M * Do_dim * numMacros);
        size_t bankoffset = currentComputeBank * bankSize;

        // 1. Read Control Registers
        int remainingGlobalCols = regActiveCols;
        int totalActiveRows = regActiveRows;

        // 2. Calculate Batches needed
        int batchesNeeded = (totalActiveRows + Di - 1) / Di;
        if (batchesNeeded > M)
            batchesNeeded = M; // Safety Clamp

        // 1. Loop Macros
        for (int m = 0; m < numMacros; ++m)
        {
            // Macro Gating: If this macro is beyond the active columns
            int colsInThisMacro = remainingGlobalCols;
            if (colsInThisMacro > Do_dim)
                colsInThisMacro = Do_dim;

            // Skip idle macros
            if (colsInThisMacro <= 0)
            {
                remainingGlobalCols -= Do_dim;
                continue;
            }

            // 2. Loop Batches (Temporal)
            for (int batch = 0; batch < batchesNeeded; ++batch)
            {
                // Calculate Active Rows for THIS batch
                int rowsProcessed = batch * Di;
                int rowsRemaining = totalActiveRows - rowsProcessed;
                int rowsInBatch = (rowsRemaining > Di) ? Di : rowsRemaining;

                if (rowsInBatch <= 0)
                    continue;

                // --- FUNCTIONAL BLOCK ---
                for (int col = 0; col < colsInThisMacro; ++col)
                {
                    for (int row = 0; row < rowsInBatch; ++row)
                    {
                        int inputIdx = (batch * Di) + row;
                        // Adjusted weight indexing to match flat buffer
                        int weightIdx = ((m * Do_dim + col) * (Di * M)) + inputIdx;

                        // Safety check
                        if (inputIdx < inputBuffer.size() && weightIdx < weightBuffer.size())
                        {
                            uint8_t raw_a = inputBuffer[inputIdx];
                            uint8_t raw_b = weightBuffer[weightIdx + bankoffset];

                            // 1. Decode Input (Activations)
                            int32_t val_a = decodeValue(raw_a, Bi, inputSigned);
                            int32_t val_b = decodeValue(raw_b, bankBits[currentComputeBank], weightSigned);
                            // 2. Multiply and Accumulate
                            //    C++ handles the "Signed * Unsigned" automatically
                            //    because both are now safe int32_t containers.
                            outputBuffer[(m * Do_dim) + col] += val_a * val_b;

                            currentRunOps++; // Count 1 MAC
                        }
                    }
                }
                // Energy is paid for every MAC performed in the array (active or not usually, depends on gating)
                currentRunEnergy += (rowsInBatch * colsInThisMacro * energyPerMacFj);
                // Energy Calculation:
                // Only pay for the batches actually ran.
            }
            // Prepare for next macro
            remainingGlobalCols -= colsInThisMacro;
        }

        stats.totalOps += currentRunOps;

        stats.totalEnergyFj += currentRunEnergy;
    }

} // namespace gem5
