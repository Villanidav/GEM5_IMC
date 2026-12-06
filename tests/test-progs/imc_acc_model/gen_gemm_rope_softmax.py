#!/usr/bin/env python3
"""gen_gemm_rope_softmax.py: data, tables and golden results for GEMM1 -> RoPE -> GEMM2 -> softmax
(W4A8, DIMC config 0, PPU modes 2 and 3).

    GEMM1:    A = requant1(X @ W1)     X: 50x144 int8, W1: 144x32 int4 -> 2 tiles of 16 outputs
    RoPE:     Y = rope(A) per tile     each 16-output tile = one toy head of dim 16;
                                       pairs (i, i+8), angle = pos / 10000^(2i/16), pos = token index
    GEMM2:    B = requant2(Y @ W2)     Y: 50x32 int8, W2: 32x8 int4 -> 8 outputs (ACTIVE_COLS = 8)
    softmax:  P = softmax_u8(B)        over the 8 outputs of each token, uint8, row-max scale

Integer definitions (the PPU stub implements exactly these):
    requant:  y = clamp((acc * mult + 2^(shift-1)) >> shift, -128, 127)          64-bit, arithmetic
    RoPE:     c = rope_cos[pos][i], s = rope_sin[pos][i]   (int16, Q14: round(cos * 2^14))
              y1 = clamp((x1*c - x2*s + 2^13) >> 14),  y2 = clamp((x2*c + x1*s + 2^13) >> 14)
              x1 = a[i], x2 = a[i + 8], i = 0..7; results back to positions i and i + 8
    softmax:  P[i] = exp_lut[z_max - z[i]],  exp_lut[k] = floor(255 * exp(-k / 16) + 0.5), k = 0..255

Writes to OUTDIR (default: gemm_rope_softmax_data/ next to this script):
    X.bin, W1.bin, W2.bin, W1_packed.bin, W2_packed.bin, Y_golden.bin, P_golden.bin,
    exp_lut.bin (256 x uint8), rope_cos.bin, rope_sin.bin (TOKENS x 8 x int16 LE), params.txt,
    gemm_rope_softmax_data.h

Standard library only:  python3 gen_gemm_rope_softmax.py [--seed N] [--outdir DIR]
"""
import argparse
import math
import os
import random
import struct

TOKENS, K1, N1, N2 = 50, 144, 32, 8
K2 = N1
TILE_COLS = 16         # macro columns = outputs per tile = RoPE head dim
ROPE_HALF = TILE_COLS // 2
ROPE_BASE = 10000.0
ROPE_Q = 14            # cos/sin in Q14
SHIFT = 20             # requant shift
SM_SHIFT = 4           # softmax input scale: z / 16


def matmul(a, b):
    k, n = len(b), len(b[0])
    return [[sum(row[i] * b[i][j] for i in range(k)) for j in range(n)] for row in a]


def clamp8(v):
    return max(-128, min(127, v))


def requant(acc, mult, shift):
    return clamp8((acc * mult + (1 << (shift - 1))) >> shift)


def choose_mult(acc, shift):
    peak = max(abs(v) for row in acc for v in row)
    return max(1, round(127 * (1 << shift) / peak)) if peak else 1 << shift


def rope_tables(positions, half, d):
    """Q14 cos/sin, [pos][i], angle = pos / base^(2i/d)."""
    cos_t, sin_t = [], []
    for pos in range(positions):
        for i in range(half):
            ang = pos / (ROPE_BASE ** (2.0 * i / d))
            cos_t.append(int(round(math.cos(ang) * (1 << ROPE_Q))))
            sin_t.append(int(round(math.sin(ang) * (1 << ROPE_Q))))
    return cos_t, sin_t


def rope_head(a, pos, cos_t, sin_t, half):
    """Integer RoPE of one head (2*half values), same as PPUStub mode 2."""
    out = list(a)
    rnd = 1 << (ROPE_Q - 1)
    for i in range(half):
        x1, x2 = a[i], a[i + half]
        c, s = cos_t[pos * half + i], sin_t[pos * half + i]
        out[i] = clamp8((x1 * c - x2 * s + rnd) >> ROPE_Q)
        out[i + half] = clamp8((x2 * c + x1 * s + rnd) >> ROPE_Q)
    return out


def exp_lut():
    return [int(math.floor(255.0 * math.exp(-k / float(1 << SM_SHIFT)) + 0.5)) for k in range(256)]


def softmax_u8(z, lut):
    top = max(z)
    return [lut[top - v] for v in z]


def pack_w4_columns(w):
    k, n = len(w), len(w[0])
    assert k % 2 == 0
    out = bytearray()
    for col in range(n):
        for i in range(k // 2):
            out.append((w[2 * i][col] & 0xF) | ((w[2 * i + 1][col] & 0xF) << 4))
    return bytes(out)


def flat(m):
    return [v for row in m for v in row]


def as_bytes(values):
    return bytes(v & 0xFF for v in values)


def as_i16(values):
    return b"".join(struct.pack("<h", v) for v in values)


def c_array(ctype, name, values, fmt="{:4d}", per_line=16):
    lines = ["    " + ", ".join(fmt.format(v) for v in values[i:i + per_line]) + ","
             for i in range(0, len(values), per_line)]
    return f"static const {ctype} {name}[{len(values)}] = {{\n" + "\n".join(lines) + "\n};\n"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default=os.path.join(here, "gemm_rope_softmax_data"))
    args = ap.parse_args()
    rng = random.Random(args.seed)

    x = [[rng.randint(-128, 127) for _ in range(K1)] for _ in range(TOKENS)]
    w1 = [[rng.randint(-8, 7) for _ in range(N1)] for _ in range(K1)]
    w2 = [[rng.randint(-8, 7) for _ in range(N2)] for _ in range(K2)]
    cos_t, sin_t = rope_tables(TOKENS, ROPE_HALF, TILE_COLS)
    lut = exp_lut()
    assert all(abs(v) <= 32767 for v in cos_t + sin_t)

    # GEMM1 -> requant1 -> RoPE per 16-output tile (pos = token index)
    acc1 = matmul(x, w1)
    mult1 = choose_mult(acc1, SHIFT)
    y = []
    for t, row in enumerate(acc1):
        a = [requant(v, mult1, SHIFT) for v in row]
        y.append([v for tile in range(N1 // TILE_COLS)
                  for v in rope_head(a[tile * TILE_COLS:(tile + 1) * TILE_COLS], t, cos_t, sin_t, ROPE_HALF)])

    # GEMM2 (8 outputs) -> requant2 -> softmax over the 8
    acc2 = matmul(y, w2)
    mult2 = choose_mult(acc2, SHIFT)
    p = [softmax_u8([requant(v, mult2, SHIFT) for v in row], lut) for row in acc2]

    w1p, w2p = pack_w4_columns(w1), pack_w4_columns(w2)
    assert len(w1p) == N1 * K1 // 2 and len(w2p) == N2 * K2 // 2

    os.makedirs(args.outdir, exist_ok=True)
    files = {
        "X.bin": as_bytes(flat(x)), "W1.bin": as_bytes(flat(w1)), "W2.bin": as_bytes(flat(w2)),
        "W1_packed.bin": w1p, "W2_packed.bin": w2p,
        "Y_golden.bin": as_bytes(flat(y)), "P_golden.bin": bytes(flat(p)),
        "exp_lut.bin": bytes(lut), "rope_cos.bin": as_i16(cos_t), "rope_sin.bin": as_i16(sin_t),
    }
    for name, data in files.items():
        with open(os.path.join(args.outdir, name), "wb") as f:
            f.write(data)
    with open(os.path.join(args.outdir, "params.txt"), "w") as f:
        f.write(f"layer1 mult={mult1} shift={SHIFT}\nlayer2 mult={mult2} shift={SHIFT}\n"
                f"rope: head dim {TILE_COLS}, half {ROPE_HALF}, base {ROPE_BASE}, Q{ROPE_Q}, {TOKENS} positions\n"
                f"softmax: exp_lut[k] = floor(255*exp(-k/{1 << SM_SHIFT})+0.5)\n")

    header = [
        "/* gemm_rope_softmax_data.h: generated by gen_gemm_rope_softmax.py, do not edit. */",
        "#ifndef GEMM_ROPE_SOFTMAX_DATA_H", "#define GEMM_ROPE_SOFTMAX_DATA_H", "",
        "#include <stdint.h>", "",
        f"/* seed {args.seed} */",
        f"#define GR_TOKENS {TOKENS}", f"#define GR_K1 {K1}", f"#define GR_N1 {N1}",
        f"#define GR_K2 {K2}", f"#define GR_N2 {N2}",
        f"#define GR_TILE_COLS {TILE_COLS}", f"#define GR_NTILES1 {N1 // TILE_COLS}",
        f"#define GR_TILE1_BYTES {TILE_COLS * K1 // 2}",
        f"#define GR_W1_PACKED_BYTES {len(w1p)}", f"#define GR_W2_PACKED_BYTES {len(w2p)}",
        f"#define GR_REQ1_MULT {mult1}", f"#define GR_REQ1_SHIFT {SHIFT}",
        f"#define GR_REQ2_MULT {mult2}", f"#define GR_REQ2_SHIFT {SHIFT}", "",
        "/* X[token][k], int8 */", c_array("int8_t", "gr_X", flat(x)),
        "/* W1, W2 in the DIMC 4-bit layout: column by column, low nibble = even row */",
        c_array("uint8_t", "gr_W1_packed", list(w1p), fmt="0x{:02x}"),
        c_array("uint8_t", "gr_W2_packed", list(w2p), fmt="0x{:02x}"),
        "/* golden: Y = RoPE(requant1(X W1)) int8 [token][32], P = softmax_u8(requant2(Y W2)) uint8 [token][8] */",
        c_array("int8_t", "gr_Y_golden", flat(y)), c_array("uint8_t", "gr_P_golden", flat(p)),
        "#endif /* GEMM_ROPE_SOFTMAX_DATA_H */", "",
    ]
    with open(os.path.join(args.outdir, "gemm_rope_softmax_data.h"), "w") as f:
        f.write("\n".join(header))

    print(f"wrote {len(files) + 2} files to {args.outdir}")
    print(f"layer1: mult={mult1}   layer2: mult={mult2}   shift={SHIFT}")


if __name__ == "__main__":
    main()
