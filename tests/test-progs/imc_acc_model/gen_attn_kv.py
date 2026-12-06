#!/usr/bin/env python3
"""gen_attn_kv.py: data and golden for the KV region and one attention head of a SmolVLA-expert
attention layer (v1 data path: virtual macro 720 x 64 = 5 x 4 Mori macros in sum-5 mode).

KV region, per KV head h (5 heads of 64): two token-major blocks of 227 x 64 in the buffer
    K_h: rows 0..176 = prefix keys (random int8 here), rows 177..226 = the 50 action tokens' K
    V_h: the same with V
    K = RoPE(requant_k(X @ Wk)) at positions 177 + t,  V = requant_v(X @ Wv)   (as gen_qkv_rope.py)

One attention head (KV head ATT_HEAD, query q: random int8, 50 x 64):
  1. Scores: K^T in 4 tiles of 64 keys, stacked one per macro row (tile k at rows 144k..144k+63;
     tile 3 has keys 192..226, its columns 35..63 are zero). Query row t runs 4 passes with q[t]
     at input offset 144k: S[t][64k + j] = q[t] . K[64k + j]. Slots 227..255 are empty.
  2. Softmax (PPU MODE 3), per row t, c_row = round(s_q[t] * s_k / 8 * 2^SM_SHIFT):
       valid: s < 177, or (self-attention) 177 <= s <= 177 + t;  masked: P = 0
       m = max S[t][s] over valid s
       d = min(((m - S) * c_row * 16) >> SM_SHIFT, 255);  P = exp_lut[d] (exp_lut[0] = 127)
       sum = sum of P (INT32)
  3. P @ V: acc[t][j] = sum_s P[t][s] V[s][j]   (V as weights, 227 rows)
  4. Finish (PPU MODE 4): 1/sum = y * 2^-(15+e) (seed + one Newton step, recip_q15),
       ATT[t][j] = clamp((acc * MULT * y + 2^(sh-1)) >> sh),  sh = SHIFT + 15 + e,
       MULT = s_v / s_att in fixed point (SHIFT); P / sum is already the probability.

Writes to OUTDIR (default: attn_kv_data/ next to this script):
    X.bin, Wk_packed.bin, Wv_packed.bin, prefix_K.bin, prefix_V.bin ([h][s][d], 5 x 177 x 64),
    q.bin (50 x 64), KV_golden.bin (K_0..K_4 then V_0..V_4, 227 x 64 each),
    P_golden.bin (50 x 256 uint8), SUM_golden.bin (50 x int32 LE), ATT_golden.bin (50 x 64 int8),
    sm_row_scale.bin (50 x int32 LE), rope_cos.bin, rope_sin.bin (227 positions),
    exp_lut.bin (256 x uint8, 0..127), params.txt, attn_kv_data.h

Standard library only:  python3 gen_attn_kv.py [--seed N] [--outdir DIR] [--mask self|cross]
"""
import argparse
import math
import os
import random
import struct

from gen_qkv_rope import (D_MODEL, HEAD_DIM, N_KV_HEADS, POS_BASE, SHIFT, TOKENS, as_bytes, as_i16,
                          clamp8, flat, matmul, pack_w4_columns, project, rope_tables)

PREFIX = POS_BASE               # 177 prefix keys
KV_ROWS = PREFIX + TOKENS       # 227 rows per K/V block
ATT_HEAD = 0                    # KV head of the attention head
MACRO_ROWS = 144                # rows per macro row: K^T tile k at input offset 144k
SM_CHUNKS = 4                   # 64-key tiles per score row
ROW_SLOTS = 256                 # PPU row buffer slots = P row stride in bytes
SM_SHIFT = 28                   # fixed-point shift of c_row
RECIP_Q = 15
S_K = 0.02                      # K scale (real = int * S_K)


def s_q(t):
    """Per-token Q scale (varies with t so the per-row scale table is exercised)."""
    return 0.02 * (1.0 + t / 100.0)


def head(m, h):
    """Columns h*64 .. h*64+63 of a T x 320 matrix."""
    return [row[h * HEAD_DIM:(h + 1) * HEAD_DIM] for row in m]


def transpose(m):
    return [list(c) for c in zip(*m)]


def as_i32(values):
    return b"".join(struct.pack("<i", v) for v in values)


def recip_q15(sigma):
    """1 / sigma ~= y * 2^-(15 + e): seed ROM (64 midpoints of [1, 2)) + one Newton step.
    Same integer steps as recipQ15() in ppu_stub.cc."""
    e = sigma.bit_length() - 1
    x = sigma << (RECIP_Q - e) if e <= RECIP_Q else sigma >> (e - RECIP_Q)
    i = (x >> (RECIP_Q - 6)) & 63
    y0 = ((1 << 22) + (129 + 2 * i) // 2) // (129 + 2 * i)
    xy = (x * y0) >> RECIP_Q
    return (y0 * ((1 << (RECIP_Q + 1)) - xy)) >> RECIP_Q, e


def recip_rel_err(sigma):
    y, e = recip_q15(sigma)
    return abs(y / 2.0 ** (RECIP_Q + e) * sigma - 1.0)


def valid_slot(s, t, self_attn):
    if s >= KV_ROWS:
        return False
    if s < PREFIX:
        return True
    return self_attn and s <= PREFIX + t


def softmax_row(srow, t, c, self_attn, exp_lut):
    m = max(srow[s] for s in range(ROW_SLOTS) if valid_slot(s, t, self_attn))
    p = [0] * ROW_SLOTS
    for s in range(ROW_SLOTS):
        if valid_slot(s, t, self_attn):
            d = min(((m - srow[s]) * c * 16) >> SM_SHIFT, 255)
            p[s] = exp_lut[d]
    return p, sum(p)


def finish_row(acc_row, sigma, mult):
    y, e = recip_q15(sigma)
    sh = SHIFT + RECIP_Q + e
    return [clamp8((a * mult * y + (1 << (sh - 1))) >> sh) for a in acc_row]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default=os.path.join(here, "attn_kv_data"))
    ap.add_argument("--mask", choices=("self", "cross"), default="self",
                    help="self: prefix + action keys 0..t (causal); cross: prefix keys only")
    args = ap.parse_args()
    outdir = os.path.abspath(args.outdir)
    rng = random.Random(args.seed)
    self_attn = args.mask == "self"

    def int_matrix(rows, cols, lo, hi):
        return [[rng.randint(lo, hi) for _ in range(cols)] for _ in range(rows)]

    x = int_matrix(TOKENS, D_MODEL, -128, 127)
    wk = int_matrix(D_MODEL, N_KV_HEADS * HEAD_DIM, -8, 7)
    wv = int_matrix(D_MODEL, N_KV_HEADS * HEAD_DIM, -8, 7)
    prefix_k = [int_matrix(PREFIX, HEAD_DIM, -128, 127) for _ in range(N_KV_HEADS)]
    prefix_v = [int_matrix(PREFIX, HEAD_DIM, -128, 127) for _ in range(N_KV_HEADS)]
    q = int_matrix(TOKENS, HEAD_DIM, -128, 127)
    cos_t, sin_t = rope_tables(KV_ROWS)
    exp_lut = [int(math.floor(127.0 * math.exp(-i / 16.0) + 0.5)) for i in range(256)]

    # 1. K/V projections of the 50 action tokens (same math as qkv_rope)
    k_act, mult_k = project(x, wk, N_KV_HEADS, True, cos_t, sin_t)
    v_act, mult_v = project(x, wv, N_KV_HEADS, False, cos_t, sin_t)

    # 2. The token-major blocks: prefix rows, then the action rows
    k_blk = [prefix_k[h] + head(k_act, h) for h in range(N_KV_HEADS)]
    v_blk = [prefix_v[h] + head(v_act, h) for h in range(N_KV_HEADS)]

    # 3. One attention head: scores (slot s = key s, slots 227..255 empty), softmax, P @ V, finish
    k0, v0 = k_blk[ATT_HEAD], v_blk[ATT_HEAD]
    scores = [row + [0] * (ROW_SLOTS - KV_ROWS) for row in matmul(q, transpose(k0))]
    c_row = [int(round(s_q(t) * S_K / 8.0 * (1 << SM_SHIFT))) for t in range(TOKENS)]
    p_rows, sums = [], []
    for t in range(TOKENS):
        p, sigma = softmax_row(scores[t], t, c_row[t], self_attn, exp_lut)
        p_rows.append(p)
        sums.append(sigma)
    acc = matmul([p[:KV_ROWS] for p in p_rows], v0)
    peak = max(abs(a) / sums[t] for t in range(TOKENS) for a in acc[t])
    mult_att = max(1, round(127 * (1 << SHIFT) / peak))
    att = [finish_row(acc[t], sums[t], mult_att) for t in range(TOKENS)]

    # Reports: the reciprocal over every possible sum (127 .. 227 * 127) and over this test's
    # sums; ATT against a float reference (float softmax of the same logits, same output scale)
    err_all = max(recip_rel_err(s) for s in range(127, KV_ROWS * 127 + 1))
    err_test = max(recip_rel_err(s) for s in sums)
    att_err = 0.0
    for t in range(TOKENS):
        keys = [s for s in range(KV_ROWS) if valid_slot(s, t, self_attn)]
        logits = [scores[t][s] * s_q(t) * S_K / 8.0 for s in keys]
        top = max(logits)
        w = [math.exp(z - top) for z in logits]
        tot = sum(w)
        for j in range(HEAD_DIM):
            ref = sum(wi * v0[s][j] for wi, s in zip(w, keys)) / tot * 127.0 / peak
            att_err = max(att_err, abs(att[t][j] - ref))

    os.makedirs(outdir, exist_ok=True)

    def blocks(mats):
        return b"".join(as_bytes(flat(m)) for m in mats)

    files = {
        "X.bin": as_bytes(flat(x)),
        "Wk_packed.bin": pack_w4_columns(wk), "Wv_packed.bin": pack_w4_columns(wv),
        "prefix_K.bin": blocks(prefix_k), "prefix_V.bin": blocks(prefix_v),
        "q.bin": as_bytes(flat(q)),
        "KV_golden.bin": blocks(k_blk + v_blk),
        "P_golden.bin": bytes(flat(p_rows)), "SUM_golden.bin": as_i32(sums),
        "ATT_golden.bin": as_bytes(flat(att)),
        "sm_row_scale.bin": as_i32(c_row),
        "rope_cos.bin": as_i16(cos_t), "rope_sin.bin": as_i16(sin_t),
        "exp_lut.bin": bytes(exp_lut),
    }
    for name, data in files.items():
        with open(os.path.join(outdir, name), "wb") as f:
            f.write(data)

    report = (f"mult k={mult_k} v={mult_v} att={mult_att} shift={SHIFT}; softmax shift={SM_SHIFT}, "
              f"c_row {c_row[0]}..{c_row[-1]}\n"
              f"blocks: {N_KV_HEADS} x {KV_ROWS} x {HEAD_DIM} (prefix {PREFIX}, action {TOKENS}); "
              f"attention head: KV head {ATT_HEAD}, mask {args.mask}\n"
              f"row sums {min(sums)}..{max(sums)}\n"
              f"reciprocal max relative error: {err_all:.3e} (all sums 127..{KV_ROWS * 127}), "
              f"{err_test:.3e} (this test)\n"
              f"ATT vs float reference: max {att_err:.2f} LSB\n")
    with open(os.path.join(outdir, "params.txt"), "w") as f:
        f.write(report)

    header = f"""/* attn_kv_data.h: generated by gen_attn_kv.py, do not edit. */
#ifndef ATTN_KV_DATA_H
#define ATTN_KV_DATA_H

/* seed {args.seed}; binary data files are in ATTN_DATA_DIR */
#define ATTN_DATA_DIR "{outdir}"

#define TOKENS       {TOKENS}
#define D_MODEL      {D_MODEL}
#define HEAD_DIM     {HEAD_DIM}
#define N_KV_HEADS   {N_KV_HEADS}
#define TILE_BYTES   (D_MODEL * HEAD_DIM / 2)  /* one 720x64 int4 tile = 23040 B */
#define PREFIX       {PREFIX}                     /* prefix keys = position of the first action token */
#define KV_ROWS      {KV_ROWS}                     /* rows per K/V block */
#define BLK_BYTES    (KV_ROWS * HEAD_DIM)      /* 14528 B */

#define ATT_HEAD     {ATT_HEAD}                       /* KV head of the attention head */
#define ATT_MASK     {0 if self_attn else 1}                       /* 0 = self-attention, 1 = cross */
#define MACRO_ROWS   {MACRO_ROWS}                     /* K^T tile k at input offset k * MACRO_ROWS */
#define SM_CHUNKS    {SM_CHUNKS}                       /* 64-key tiles per score row */
#define ROW_SLOTS    {ROW_SLOTS}                     /* P row stride (bytes) */
#define SM_SHIFT     {SM_SHIFT}

#define REQ_SHIFT    {SHIFT}
#define REQ_K_MULT   {mult_k}
#define REQ_V_MULT   {mult_v}
#define REQ_ATT_MULT {mult_att}

#endif /* ATTN_KV_DATA_H */
"""
    with open(os.path.join(outdir, "attn_kv_data.h"), "w") as f:
        f.write(header)

    print(f"wrote {len(files) + 2} files to {outdir}")
    print(report, end="")


if __name__ == "__main__":
    main()
