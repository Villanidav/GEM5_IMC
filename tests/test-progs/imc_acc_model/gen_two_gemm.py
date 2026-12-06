#!/usr/bin/env python3
"""gen_two_gemm.py: test data and golden results for two chained W4A8 GEMMs on the DIMC (config 0).

Config 0: di=144, do_dim=16, num_macros=1, m_batches=1, W4 (bw=4, signed), A8 (bi=8, signed).

    GEMM1:  Y = requant1(X @ W1)    X: 50x144 int8,  W1: 144x16 int4  ->  Y: 50x16 int8
    GEMM2:  Z = requant2(Y @ W2)    Y: 50x16  int8,  W2: 16x16  int4  ->  Z: 50x16 int8
            (only 16 of the 144 rows are used -> ACTIVE_ROWS = 16)

Requantization, one (mult, shift) per layer, computed exactly like the C test program:
    y = clamp((acc * mult + 2^(shift-1)) >> shift, -128, 127)      64-bit, arithmetic shift
mult is chosen so the largest |acc| of the layer maps to 127.

Weights are also written in the DIMC's 4-bit layout (IMC_DMA_Engine CMD=1 -> DigitalIMCCore::setWeights):
column by column (one column = one output), two weights per byte, low nibble = even row.

Writes to OUTDIR (default: two_gemm_data/ next to this script):
    X.bin, W1.bin, W2.bin            logical values, one int8 per value, row-major
    W1_packed.bin, W2_packed.bin     DIMC 4-bit layout (what the DMA loads)
    Y_golden.bin, Z_golden.bin       int8, row-major [token][output]
    requant.txt                      mult and shift of each layer
    two_gemm_data.h                  all of the above for the RISC-V program

Standard library only:  python3 gen_two_gemm.py [--seed N] [--outdir DIR]
"""
import argparse
import os
import random

TOKENS, K1, N1, K2, N2 = 50, 144, 16, 16, 16
SHIFT = 20  # requant shift; large enough that mult has ~12+ bits of precision


def matmul(a, b):
    """a: rows x k, b: k x n (lists of ints) -> rows x n, exact integers."""
    k, n = len(b), len(b[0])
    return [[sum(row[i] * b[i][j] for i in range(k)) for j in range(n)] for row in a]


def requant(acc, mult, shift):
    """Same formula as requant() in two_gemm_w4a8.c. Python's >> on ints is arithmetic (floor)."""
    v = (acc * mult + (1 << (shift - 1))) >> shift
    return max(-128, min(127, v))


def choose_mult(acc, shift):
    """Per-layer multiplier so that max |acc| -> 127."""
    peak = max(abs(v) for row in acc for v in row)
    return max(1, round(127 * (1 << shift) / peak)) if peak else 1 << shift


def pack_w4_columns(w):
    """w: K x N int4 values -> DIMC layout: for each column n, K/2 bytes (low nibble = row 2i)."""
    k, n = len(w), len(w[0])
    assert k % 2 == 0, "4-bit packing needs an even number of rows"
    out = bytearray()
    for col in range(n):
        for i in range(k // 2):
            out.append((w[2 * i][col] & 0xF) | ((w[2 * i + 1][col] & 0xF) << 4))
    return bytes(out)


def unpack_w4_columns(packed, k, n):
    """Inverse of pack_w4_columns, with the same sign extension as DigitalIMCCore::decodeValue."""
    def s4(v):
        return v - 16 if v & 0x8 else v
    w = [[0] * n for _ in range(k)]
    per_col = k // 2
    for col in range(n):
        for i in range(per_col):
            byte = packed[col * per_col + i]
            w[2 * i][col] = s4(byte & 0xF)
            w[2 * i + 1][col] = s4(byte >> 4)
    return w


def flat(m):
    return [v for row in m for v in row]


def as_bytes(values):
    return bytes(v & 0xFF for v in values)


def c_array(ctype, name, values, fmt="{:4d}", per_line=16):
    lines = []
    for i in range(0, len(values), per_line):
        lines.append("    " + ", ".join(fmt.format(v) for v in values[i:i + per_line]) + ",")
    return f"static const {ctype} {name}[{len(values)}] = {{\n" + "\n".join(lines) + "\n};\n"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default=os.path.join(here, "two_gemm_data"))
    args = ap.parse_args()
    rng = random.Random(args.seed)

    # --- inputs: full int8 activations, full int4 weights ---------------------------------
    x = [[rng.randint(-128, 127) for _ in range(K1)] for _ in range(TOKENS)]
    w1 = [[rng.randint(-8, 7) for _ in range(N1)] for _ in range(K1)]
    w2 = [[rng.randint(-8, 7) for _ in range(N2)] for _ in range(K2)]

    # --- golden: GEMM1 -> requant -> GEMM2 -> requant ---------------------------------------
    acc1 = matmul(x, w1)
    mult1 = choose_mult(acc1, SHIFT)
    y = [[requant(v, mult1, SHIFT) for v in row] for row in acc1]
    acc2 = matmul(y, w2)
    mult2 = choose_mult(acc2, SHIFT)
    z = [[requant(v, mult2, SHIFT) for v in row] for row in acc2]

    # --- DIMC weight layout, checked by unpacking it again -----------------------------------
    w1p, w2p = pack_w4_columns(w1), pack_w4_columns(w2)
    assert unpack_w4_columns(w1p, K1, N1) == w1 and unpack_w4_columns(w2p, K2, N2) == w2
    assert len(w1p) == N1 * K1 // 2 and len(w2p) == N2 * K2 // 2

    # --- write the files -----------------------------------------------------------------------
    os.makedirs(args.outdir, exist_ok=True)
    files = {
        "X.bin": as_bytes(flat(x)), "W1.bin": as_bytes(flat(w1)), "W2.bin": as_bytes(flat(w2)),
        "W1_packed.bin": w1p, "W2_packed.bin": w2p,
        "Y_golden.bin": as_bytes(flat(y)), "Z_golden.bin": as_bytes(flat(z)),
    }
    for name, data in files.items():
        with open(os.path.join(args.outdir, name), "wb") as f:
            f.write(data)
    with open(os.path.join(args.outdir, "requant.txt"), "w") as f:
        f.write(f"layer1 mult={mult1} shift={SHIFT} max|acc|={max(abs(v) for v in flat(acc1))}\n")
        f.write(f"layer2 mult={mult2} shift={SHIFT} max|acc|={max(abs(v) for v in flat(acc2))}\n")

    header = [
        "/* two_gemm_data.h: generated by gen_two_gemm.py, do not edit. */",
        "#ifndef TWO_GEMM_DATA_H", "#define TWO_GEMM_DATA_H", "", "#include <stdint.h>", "",
        f"/* seed {args.seed} */",
        f"#define TG_TOKENS {TOKENS}", f"#define TG_K1 {K1}", f"#define TG_N1 {N1}",
        f"#define TG_K2 {K2}", f"#define TG_N2 {N2}",
        f"#define TG_W1_PACKED_BYTES {len(w1p)}", f"#define TG_W2_PACKED_BYTES {len(w2p)}",
        f"#define TG_REQ1_MULT {mult1}", f"#define TG_REQ1_SHIFT {SHIFT}",
        f"#define TG_REQ2_MULT {mult2}", f"#define TG_REQ2_SHIFT {SHIFT}", "",
        "/* X[token][k], int8 */", c_array("int8_t", "tg_X", flat(x)),
        "/* W1, W2 in the DIMC 4-bit layout: column by column, low nibble = even row */",
        c_array("uint8_t", "tg_W1_packed", list(w1p), fmt="0x{:02x}"),
        c_array("uint8_t", "tg_W2_packed", list(w2p), fmt="0x{:02x}"),
        "/* golden results, int8 [token][output] */",
        c_array("int8_t", "tg_Y_golden", flat(y)), c_array("int8_t", "tg_Z_golden", flat(z)),
        "#endif /* TWO_GEMM_DATA_H */", "",
    ]
    with open(os.path.join(args.outdir, "two_gemm_data.h"), "w") as f:
        f.write("\n".join(header))

    print(f"wrote {len(files) + 2} files to {args.outdir}")
    print(f"layer1: mult={mult1} shift={SHIFT}   layer2: mult={mult2} shift={SHIFT}")


if __name__ == "__main__":
    main()
