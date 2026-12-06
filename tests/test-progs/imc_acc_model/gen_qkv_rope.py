#!/usr/bin/env python3
"""gen_qkv_rope.py: data, tables and golden for one SmolVLA-expert self-attention layer, up to
QKV + RoPE (W4A8, virtual macro 720 x 64 = 5 x 4 Mori macros in SUM-5 mode).

    X: 50 x 720 int8 (the already normalized input of the layer)
    Q = RoPE(requant_q(X @ Wq))   Wq: 720 x 960 int4 -> 15 heads of 64
    K = RoPE(requant_k(X @ Wk))   Wk: 720 x 320 int4 ->  5 heads of 64
    V =      requant_v(X @ Wv)    Wv: 720 x 320 int4 ->  5 heads of 64
    RoPE per head of 64: pairs (i, i + 32), angle = pos / 10000^(2i/64), pos = POS_BASE + t
    (as LeRobot's apply_rope, max_wavelength 10000; the 50 action tokens come after the
    177-token prefix, assumed fully valid).

Integer definitions (the PPU stub implements exactly these):
    requant: y = clamp((acc * mult + 2^(shift-1)) >> shift, -128, 127), one mult per projection
    RoPE:    c, s = Q14 cos/sin;  y1 = clamp((x1*c - x2*s + 2^13) >> 14), y2 = clamp((x2*c + x1*s + 2^13) >> 14)

Weights are packed in the DIMC 4-bit layout (column by column, low nibble = even row), so
head h of a projection is the contiguous bytes [h * 23040, (h + 1) * 23040).

Writes to OUTDIR (default: qkv_rope_data/ next to this script):
    X.bin, Wq_packed.bin, Wk_packed.bin, Wv_packed.bin, Q_golden.bin, K_golden.bin, V_golden.bin,
    rope_cos.bin, rope_sin.bin (int16 LE, [pos][i]), exp_lut.bin (unused here, the PPU loader
    expects it), params.txt, qkv_rope_data.h (sizes, requant constants, data folder path)

Standard library only:  python3 gen_qkv_rope.py [--seed N] [--outdir DIR]
"""
import argparse
import math
import operator
import os
import random
import struct

TOKENS, D_MODEL, HEAD_DIM = 50, 720, 64
N_Q_HEADS, N_KV_HEADS = 15, 5
POS_BASE = 177              # position of the first action token (after the prefix)
ROPE_BASE, ROPE_Q = 10000.0, 14
SHIFT = 20                  # requant shift
HALF = HEAD_DIM // 2


def clamp8(v):
    return max(-128, min(127, v))


def matmul(x, w):
    """x: T x K, w: K x N -> T x N, exact integers (columns pre-transposed for speed)."""
    cols = list(zip(*w))
    return [[sum(map(operator.mul, row, col)) for col in cols] for row in x]


def requant(acc, mult):
    return clamp8((acc * mult + (1 << (SHIFT - 1))) >> SHIFT)


def choose_mult(acc):
    peak = max(abs(v) for row in acc for v in row)
    return max(1, round(127 * (1 << SHIFT) / peak)) if peak else 1 << SHIFT


def rope_tables(positions):
    cos_t, sin_t = [], []
    for pos in range(positions):
        for i in range(HALF):
            ang = pos / (ROPE_BASE ** (2.0 * i / HEAD_DIM))
            cos_t.append(int(round(math.cos(ang) * (1 << ROPE_Q))))
            sin_t.append(int(round(math.sin(ang) * (1 << ROPE_Q))))
    return cos_t, sin_t


def rope_head(a, pos, cos_t, sin_t):
    out = list(a)
    rnd = 1 << (ROPE_Q - 1)
    for i in range(HALF):
        x1, x2 = a[i], a[i + HALF]
        c, s = cos_t[pos * HALF + i], sin_t[pos * HALF + i]
        out[i] = clamp8((x1 * c - x2 * s + rnd) >> ROPE_Q)
        out[i + HALF] = clamp8((x2 * c + x1 * s + rnd) >> ROPE_Q)
    return out


def project(x, w, n_heads, rope, cos_t, sin_t):
    acc = matmul(x, w)
    mult = choose_mult(acc)
    out = []
    for t, row in enumerate(acc):
        a = [requant(v, mult) for v in row]
        if rope:
            a = [v for h in range(n_heads)
                 for v in rope_head(a[h * HEAD_DIM:(h + 1) * HEAD_DIM], POS_BASE + t, cos_t, sin_t)]
        out.append(a)
    return out, mult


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


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default=os.path.join(here, "qkv_rope_data"))
    args = ap.parse_args()
    outdir = os.path.abspath(args.outdir)
    rng = random.Random(args.seed)

    def int4_matrix(k, n):
        return [[rng.randint(-8, 7) for _ in range(n)] for _ in range(k)]

    x = [[rng.randint(-128, 127) for _ in range(D_MODEL)] for _ in range(TOKENS)]
    wq = int4_matrix(D_MODEL, N_Q_HEADS * HEAD_DIM)
    wk = int4_matrix(D_MODEL, N_KV_HEADS * HEAD_DIM)
    wv = int4_matrix(D_MODEL, N_KV_HEADS * HEAD_DIM)
    cos_t, sin_t = rope_tables(POS_BASE + TOKENS)

    q, mult_q = project(x, wq, N_Q_HEADS, True, cos_t, sin_t)
    k, mult_k = project(x, wk, N_KV_HEADS, True, cos_t, sin_t)
    v, mult_v = project(x, wv, N_KV_HEADS, False, cos_t, sin_t)

    os.makedirs(outdir, exist_ok=True)
    files = {
        "X.bin": as_bytes(flat(x)),
        "Wq_packed.bin": pack_w4_columns(wq), "Wk_packed.bin": pack_w4_columns(wk),
        "Wv_packed.bin": pack_w4_columns(wv),
        "Q_golden.bin": as_bytes(flat(q)), "K_golden.bin": as_bytes(flat(k)),
        "V_golden.bin": as_bytes(flat(v)),
        "rope_cos.bin": as_i16(cos_t), "rope_sin.bin": as_i16(sin_t),
        "exp_lut.bin": bytes(int(math.floor(255.0 * math.exp(-i / 16.0) + 0.5)) for i in range(256)),
    }
    for name, data in files.items():
        with open(os.path.join(outdir, name), "wb") as f:
            f.write(data)
    with open(os.path.join(outdir, "params.txt"), "w") as f:
        f.write(f"mult q={mult_q} k={mult_k} v={mult_v} shift={SHIFT}\n"
                f"rope: head {HEAD_DIM}, half {HALF}, base {ROPE_BASE}, Q{ROPE_Q}, "
                f"positions {POS_BASE}..{POS_BASE + TOKENS - 1}\n")

    header = f"""/* qkv_rope_data.h: generated by gen_qkv_rope.py, do not edit. */
#ifndef QKV_ROPE_DATA_H
#define QKV_ROPE_DATA_H

/* seed {args.seed}; binary data files are in QKV_DATA_DIR */
#define QKV_DATA_DIR "{outdir}"

#define TOKENS     {TOKENS}
#define D_MODEL    {D_MODEL}
#define HEAD_DIM   {HEAD_DIM}
#define N_Q_HEADS  {N_Q_HEADS}
#define N_KV_HEADS {N_KV_HEADS}
#define Q_DIM      (N_Q_HEADS * HEAD_DIM)   /* 960 */
#define KV_DIM     (N_KV_HEADS * HEAD_DIM)  /* 320 */
#define TILE_BYTES (D_MODEL * HEAD_DIM / 2) /* one 720x64 int4 tile = 23040 B */
#define POS_BASE   {POS_BASE}

#define REQ_SHIFT  {SHIFT}
#define REQ_Q_MULT {mult_q}
#define REQ_K_MULT {mult_k}
#define REQ_V_MULT {mult_v}

#endif /* QKV_ROPE_DATA_H */
"""
    with open(os.path.join(outdir, "qkv_rope_data.h"), "w") as f:
        f.write(header)

    print(f"wrote {len(files) + 2} files to {outdir}")
    print(f"mult q={mult_q} k={mult_k} v={mult_v} shift={SHIFT}")


if __name__ == "__main__":
    main()
