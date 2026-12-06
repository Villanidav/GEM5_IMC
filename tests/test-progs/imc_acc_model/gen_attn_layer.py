#!/usr/bin/env python3
"""gen_attn_layer.py: golden and gem5 data for one SmolVLA-expert attention layer up to ATT (before
o_proj), from REAL model data with REAL scales (export_attn_real.py: w4a8_gptq, test frame, flow
step 0). Self-attention = expert layer 0 (attn_layer_v2.c); --cross = layer 1 (attn_ca.c).

Every INT32 -> INT8 step uses scales fixed in advance, never the tensor's own result:
  projections (PPU SCALE_MODE 1, per token t and output channel c):
      SX[t] = round(s_x[t] 2^24), SW[c] = round(s_w[c] 2^24), INV = round(2^16 / s_out)
      SXO   = (SX[t] INV + 2^15) >> 16
      MULT  = (SXO SW[c] + 2^27) >> 28                 = s_x[t] s_w[c] / s_out in Q20
      v     = acc MULT
      no RoPE: y = clamp8((v + 2^19) >> 20)
      RoPE:    y1 = clamp8((v1 cos - v2 sin + 2^33) >> 34), y2 = clamp8((v2 cos + v1 sin + 2^33) >> 34)
               (Q14 cos/sin; s_w applied before RoPE, which mixes channels d and d + 32)
      s_out: Q_j -> s_q[j] (static, calibration), K_act -> s_k[h], V_act -> s_v[h]
  prefix K / V (SA: the VLM cache; CA: K_ca / V_ca): round(K / s_k[h]), round(V / s_v[h])
  softmax: C_ROW[j] = round(s_q[j] s_k[h] / 8 2^28), one per head (as before, d in 1/16 logit)
  finish:  MULT_ATT[h] = round(s_v[h] / s_att 2^20), times 1/sum (seed ROM + one Newton step)
Python only, for comparison: the same with dynamic Q (s_q of each token's 64 values).

Slots (score columns = P inputs = V rows):
  SA: 0..P_valid-1 prefix | ..191 pad (masked, 0) | 192..241 action keys 0..49 (causal) | ..255 empty
  CA: 0..P_valid-1 prefix (all valid, cross mask) | ..191 pad
Requires P_valid <= 192 (3 K^T tiles for the prefix).

Reads REAL/export.npz + REAL/scales.json (default real_data/ next to this script). Writes to OUTDIR
(default attn_layer_data/, or attn_ca_data/ with --cross):
    X.bin (50 x 720 int8), SX.bin (50 x int32 Q24),
    Wq.bin (15 tiles: 23,040 B packed W4 + 64 x int32 Q24 SW = 23,296 B), SA: Wk.bin, Wv.bin (5 tiles)
    KT.bin (per KV head: K^T padded to 192 keys, tile-major, 3 x 64 rows x 64 B = 12,288 B)
    V.bin  (per KV head: V padded to 192 rows, 192 x 64 = 12,288 B)
    ATT_golden.bin (50 x 960 int8), exp_lut.bin, rope_cos.bin, rope_sin.bin (256 positions),
    params.txt (report), attn_layer_data.h / attn_ca_data.h (sizes, register constants)

    ~/smolvla-env/bin/python gen_attn_layer.py [--cross] [--real DIR] [--outdir DIR]
"""
import argparse
import json
import math
import os
import struct

import numpy as np

from gen_qkv_rope import pack_w4_columns, rope_tables

T, D_MODEL, HD, NQ, NKV = 50, 720, 64, 15, 5
GQA, HALF = NQ // NKV, HD // 2
REQ_SHIFT, SX_Q, INV_FRAC, ROPE_Q, SM_SHIFT, RECIP_Q = 20, 24, 16, 14, 28, 15
ROW_SLOTS, MACRO_ROWS, PRE_KEYS, ACT_BASE = 256, 144, 192, 192
PV_ROWS = ACT_BASE + T          # 242 (SA)
SA_CHUNKS, CA_CHUNKS = 4, 3
ROPE_POSITIONS = 256
TILE_BYTES = D_MODEL * HD // 2  # 23,040
TILE_STRIDE = TILE_BYTES + 4 * HD


def fx(v, q):
    return int(round(float(v) * (1 << q)))


def clamp8(v):
    return max(-128, min(127, v))


class Saturation:
    def __init__(self):
        self.n, self.clip = {}, {}

    def add(self, name, values):
        vals = [int(v) for v in np.ravel(values)]
        self.n[name] = self.n.get(name, 0) + len(vals)
        self.clip[name] = self.clip.get(name, 0) + sum(v > 127 or v < -128 for v in vals)

    def lines(self):
        return "".join(f"  {k:<8} {100.0 * self.clip[k] / self.n[k]:.3f} % of {self.n[k]}\n" for k in self.n)


def project(X, W_rows, SX, SW, inv, pos0, cos_t, sin_t, sat, name):
    """INT8 [50, 64] of one head's projection, exactly as the PPU (SCALE_MODE 1). pos0 None: no RoPE."""
    acc = X.astype(np.int64) @ W_rows.astype(np.int64).T
    out = np.zeros((T, HD), dtype=np.int64)
    for t in range(T):
        sxo = (SX[t] * inv + (1 << (INV_FRAC - 1))) >> INV_FRAC
        v = [int(acc[t, c]) * ((sxo * SW[c] + (1 << 27)) >> 28) for c in range(HD)]
        if pos0 is None:
            y = [(z + (1 << (REQ_SHIFT - 1))) >> REQ_SHIFT for z in v]
        else:
            rs = REQ_SHIFT + ROPE_Q
            p, y = pos0 + t, [0] * HD
            for i in range(HALF):
                c, s = cos_t[p * HALF + i], sin_t[p * HALF + i]
                y[i] = (v[i] * c - v[i + HALF] * s + (1 << (rs - 1))) >> rs
                y[i + HALF] = (v[i + HALF] * c + v[i] * s + (1 << (rs - 1))) >> rs
        sat.add(name, y)
        out[t] = [clamp8(z) for z in y]
    return out


def project_float(X, W_rows, s_x, s_w, pos0, cos_t, sin_t):
    """The same projection in float (for dynamic Q): RoPE(acc s_x s_w) with the Q14 tables."""
    acc = (X.astype(np.int64) @ W_rows.astype(np.int64).T).astype(np.float64)
    v = acc * s_x[:, None] * s_w[None, :]
    if pos0 is None:
        return v
    out = np.empty_like(v)
    for t in range(T):
        p = pos0 + t
        c = np.array(cos_t[p * HALF:(p + 1) * HALF]) / 2 ** ROPE_Q
        s = np.array(sin_t[p * HALF:(p + 1) * HALF]) / 2 ** ROPE_Q
        out[t, :HALF] = v[t, :HALF] * c - v[t, HALF:] * s
        out[t, HALF:] = v[t, HALF:] * c + v[t, :HALF] * s
    return out


def quant_float(x, s, sat, name):
    q = np.rint(x / s).astype(np.int64)
    sat.add(name, q)
    return np.clip(q, -128, 127)


def softmax_row(srow, valid, c, exp_lut):
    m = max(srow[s] for s in valid)
    p = [0] * ROW_SLOTS
    for s in valid:
        p[s] = exp_lut[min(((m - srow[s]) * c * 16) >> SM_SHIFT, 255)]
    return p, sum(p)


def recip_q15(sigma):
    e = sigma.bit_length() - 1
    x = sigma << (RECIP_Q - e) if e <= RECIP_Q else sigma >> (e - RECIP_Q)
    i = (x >> (RECIP_Q - 6)) & 63
    y0 = ((1 << 22) + (129 + 2 * i) // 2) // (129 + 2 * i)
    return (y0 * ((1 << (RECIP_Q + 1)) - ((x * y0) >> RECIP_Q))) >> RECIP_Q, e


def finish_row(acc_row, sigma, mult, sat):
    y, e = recip_q15(sigma)
    sh = REQ_SHIFT + RECIP_Q + e
    r = [(int(a) * mult * y + (1 << (sh - 1))) >> sh for a in acc_row]
    sat.add("ATT", r)
    return [clamp8(v) for v in r]


def attention_head(Q, c_rows, K_slots, V_rows, valid_of, mult_att, exp_lut, sat):
    """Q [50, 64] int, c_rows: one C_ROW per token row, K_slots [256, 64], V_rows [n, 64]."""
    S = Q @ K_slots.T                                            # [50, 256] int64
    n = V_rows.shape[0]
    att = np.zeros((T, HD), dtype=np.int64)
    sums = []
    for t in range(T):
        p, sigma = softmax_row([int(v) for v in S[t]], valid_of(t), c_rows[t], exp_lut)
        acc = np.array(p[:n], dtype=np.int64) @ V_rows
        att[t] = finish_row(acc, sigma, mult_att, sat)
        sums.append(sigma)
    return att, sums


def kt_image(K_int):
    """[P, 64] int keys -> K^T padded to 192 keys, tile-major (3 tiles of 64 rows x 64 B)."""
    Kp = np.zeros((PRE_KEYS, HD), dtype=np.int64)
    Kp[:K_int.shape[0]] = K_int
    return bytes((int(Kp[64 * k + c, d]) & 0xFF) for k in range(PRE_KEYS // 64) for d in range(HD)
                 for c in range(64))


def v_image(V_int):
    Vp = np.zeros((PRE_KEYS, HD), dtype=np.int64)
    Vp[:V_int.shape[0]] = V_int
    return bytes(int(v) & 0xFF for v in Vp.ravel())


def tile_image(W_rows, s_w):
    """One head's 720 x 64 W4 tile (DIMC column layout) + its 64 SW (int32 Q24)."""
    return pack_w4_columns(W_rows.T.tolist()) + struct.pack("<64i", *[fx(s, SX_Q) for s in s_w])


def head_errors(att_int, ref, s_att):
    e = att_int.astype(np.float64) * s_att - ref
    lsb = np.abs(e) / s_att
    rms_ref = math.sqrt(float(np.mean(ref ** 2)))
    a = att_int.astype(np.float64).ravel() * s_att
    cos = float(a @ ref.ravel() / (np.linalg.norm(a) * np.linalg.norm(ref) + 1e-30))
    return {"max": float(lsb.max()), "mean": float(lsb.mean()), "rms": math.sqrt(float(np.mean(lsb ** 2))),
            "rel_rms": math.sqrt(float(np.mean(e ** 2))) / max(rms_ref, 1e-30), "cos": cos}


def c_arr(name, vals):
    return f"static const int64_t {name}[{len(vals)}] = {{{', '.join(str(v) for v in vals)}}};\n"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cross", action="store_true", help="cross-attention layer (expert layer 1, attn_ca.c)")
    ap.add_argument("--real", default=os.path.join(here, "real_data"), help="export_attn_real.py output")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()
    L = 1 if args.cross else 0
    kind = "CA" if args.cross else "SA"
    outdir = os.path.abspath(args.outdir or os.path.join(here, "attn_ca_data" if args.cross else "attn_layer_data"))

    d = np.load(os.path.join(args.real, "export.npz"))
    with open(os.path.join(args.real, "scales.json")) as f:
        sj = json.load(f)
    sc = {k: v[str(L)] for k, v in sj["scales"].items()}
    g = lambda n: d[f"L{L}_{n}"]  # noqa: E731
    p_valid, pos_q0 = int(g("P_valid")), int(g("pos_q0"))
    assert p_valid <= PRE_KEYS, f"{p_valid} valid prefix keys > {PRE_KEYS}: needs a 4th prefix K^T tile"
    X, s_x = g("X_int8").astype(np.int64), g("s_x").astype(np.float64)
    SX = [fx(s, SX_Q) for s in s_x]
    s_q, s_k, s_v, s_att = sc["s_q"], sc["s_k"], sc["s_v"], sc["s_att"]
    cos_t, sin_t = rope_tables(ROPE_POSITIONS)
    exp_lut = [int(math.floor(127.0 * math.exp(-i / 16.0) + 0.5)) for i in range(256)]
    Wq, s_wq = g("Wq_int"), g("s_wq").astype(np.float64)
    INV_Q = [fx(1.0 / s, INV_FRAC) for s in s_q]
    INV_K = [fx(1.0 / s, INV_FRAC) for s in s_k]
    INV_V = [fx(1.0 / s, INV_FRAC) for s in s_v]
    C_ROW = [fx(s_q[j] * s_k[j // GQA] / 8.0, SM_SHIFT) for j in range(NQ)]
    MULT_ATT = [fx(s_v[h] / s_att, REQ_SHIFT) for h in range(NKV)]
    SWq = lambda j: [fx(s, SX_Q) for s in s_wq[j * HD:(j + 1) * HD]]  # noqa: E731

    sat, sat_dyn = Saturation(), Saturation()
    att = np.zeros((T, NQ * HD), dtype=np.int64)
    att_dyn = np.zeros_like(att)
    kt_img, v_img, all_sums = b"", b"", []
    if kind == "SA":
        Wk, s_wk = g("Wk_int"), g("s_wk").astype(np.float64)
        Wv, s_wv = g("Wv_int"), g("s_wv").astype(np.float64)
    for h in range(NKV):
        cols = slice(h * HD, (h + 1) * HD)
        Kpre = quant_float(g("Kpre")[:, cols], s_k[h], sat, "Kpre")
        Vpre = quant_float(g("Vpre")[:, cols], s_v[h], sat, "Vpre")
        kt_img += kt_image(Kpre)
        v_img += v_image(Vpre)
        K_slots = np.zeros((ROW_SLOTS, HD), dtype=np.int64)
        K_slots[:p_valid] = Kpre
        if kind == "SA":
            rows = Wk[cols]
            K_act = project(X, rows, SX, [fx(s, SX_Q) for s in s_wk[cols]], INV_K[h], p_valid,
                            cos_t, sin_t, sat, "K_act")
            V_act = project(X, Wv[cols], SX, [fx(s, SX_Q) for s in s_wv[cols]], INV_V[h], None,
                            cos_t, sin_t, sat, "V_act")
            K_slots[ACT_BASE:ACT_BASE + T] = K_act
            V_rows = np.zeros((PV_ROWS, HD), dtype=np.int64)
            V_rows[:p_valid] = Vpre
            V_rows[ACT_BASE:] = V_act
            valid_of = lambda t: list(range(p_valid)) + list(range(ACT_BASE, ACT_BASE + t + 1))  # noqa: E731
        else:
            V_rows = np.zeros((PRE_KEYS, HD), dtype=np.int64)
            V_rows[:p_valid] = Vpre
            valid_of = lambda t: list(range(p_valid))  # noqa: E731
        for jj in range(GQA):
            j = GQA * h + jj
            qrows = Wq[j * HD:(j + 1) * HD]
            Q = project(X, qrows, SX, SWq(j), INV_Q[j], pos_q0, cos_t, sin_t, sat, "Q")
            a, sums = attention_head(Q, [C_ROW[j]] * T, K_slots, V_rows, valid_of, MULT_ATT[h], exp_lut, sat)
            att[:, j * HD:(j + 1) * HD] = a
            all_sums += sums
            # Python only: dynamic Q (s_q of each token's 64 values)
            qf = project_float(X, qrows, s_x, s_wq[j * HD:(j + 1) * HD], pos_q0, cos_t, sin_t)
            s_dyn = np.maximum(np.abs(qf).max(1), 1e-12) / 127
            Qd = np.clip(np.rint(qf / s_dyn[:, None]), -128, 127).astype(np.int64)
            c_dyn = [fx(s_dyn[t] * s_k[h] / 8.0, SM_SHIFT) for t in range(T)]
            ad, _ = attention_head(Qd, c_dyn, K_slots, V_rows, valid_of, MULT_ATT[h], exp_lut, sat_dyn)
            att_dyn[:, j * HD:(j + 1) * HD] = ad

    # Report
    ref = g("att_ref").astype(np.float64)
    lines = [f"{kind} = expert layer {L}; test frame: episode {sj['meta']['test_episode']}, "
             f"frame {sj['meta']['test_frame']} ({sj['meta']['test_task']}); flow step 0\n",
             f"P_valid {p_valid}, Q RoPE positions {pos_q0}..{pos_q0 + T - 1}; scales: s_q "
             f"{min(s_q):.4g}..{max(s_q):.4g} (p{sj['q_pct']} calib), s_att {s_att:.4g}, "
             f"s_k {min(s_k):.4g}..{max(s_k):.4g}, s_v {min(s_v):.4g}..{max(s_v):.4g} "
             f"(margins k {max(sc['margin_k']):.2f}, v {max(sc['margin_v']):.2f})\n",
             f"row sums {min(all_sums)}..{max(all_sums)}\n",
             "ATT vs float reference (w4a8_gptq model), per head, error in ATT LSB (s_att):\n",
             "  head  static Q: max   mean    rms  rel_rms    cos  | dynamic Q: max   mean    rms  rel_rms    cos\n"]
    for j in range(NQ):
        cols = slice(j * HD, (j + 1) * HD)
        es, ed = head_errors(att[:, cols], ref[:, cols], s_att), head_errors(att_dyn[:, cols], ref[:, cols], s_att)
        lines.append(f"  {j:4d}  {es['max']:13.2f} {es['mean']:6.3f} {es['rms']:6.3f} {es['rel_rms']:8.4f} "
                     f"{es['cos']:6.4f}  | {ed['max']:13.2f} {ed['mean']:6.3f} {ed['rms']:6.3f} "
                     f"{ed['rel_rms']:8.4f} {ed['cos']:6.4f}\n")
    es, ed = head_errors(att, ref, s_att), head_errors(att_dyn, ref, s_att)
    lines.append(f"   all  {es['max']:13.2f} {es['mean']:6.3f} {es['rms']:6.3f} {es['rel_rms']:8.4f} "
                 f"{es['cos']:6.4f}  | {ed['max']:13.2f} {ed['mean']:6.3f} {ed['rms']:6.3f} "
                 f"{ed['rel_rms']:8.4f} {ed['cos']:6.4f}\n")
    lines.append("saturation (values clamped to INT8), static Q:\n" + sat.lines())
    lines.append("saturation, dynamic Q:\n" + sat_dyn.lines())
    report = "".join(lines)

    # Files
    os.makedirs(outdir, exist_ok=True)
    files = {
        "X.bin": bytes(int(v) & 0xFF for v in X.ravel()),
        "SX.bin": struct.pack(f"<{T}i", *SX),
        "Wq.bin": b"".join(tile_image(Wq[j * HD:(j + 1) * HD], s_wq[j * HD:(j + 1) * HD]) for j in range(NQ)),
        "KT.bin": kt_img, "V.bin": v_img,
        "ATT_golden.bin": bytes(int(v) & 0xFF for v in att.ravel()),
        "exp_lut.bin": bytes(exp_lut),
        "rope_cos.bin": struct.pack(f"<{len(cos_t)}h", *cos_t),
        "rope_sin.bin": struct.pack(f"<{len(sin_t)}h", *sin_t),
    }
    if kind == "SA":
        files["Wk.bin"] = b"".join(tile_image(Wk[h * HD:(h + 1) * HD], s_wk[h * HD:(h + 1) * HD]) for h in range(NKV))
        files["Wv.bin"] = b"".join(tile_image(Wv[h * HD:(h + 1) * HD], s_wv[h * HD:(h + 1) * HD]) for h in range(NKV))
    for name, data in files.items():
        with open(os.path.join(outdir, name), "wb") as f:
            f.write(data)
    with open(os.path.join(outdir, "params.txt"), "w") as f:
        f.write(report)

    hname = "attn_ca_data" if kind == "CA" else "attn_layer_data"
    guard = hname.upper() + "_H"
    kv = (c_arr("INV_K", INV_K) + c_arr("INV_V", INV_V)) if kind == "SA" else ""
    shape = (f"#define PRE_KEYS      {PRE_KEYS}                    /* prefix slots: 3 K^T tiles */\n"
             f"#define ACT_BASE      {ACT_BASE}                    /* slot / V row of action key 0 */\n"
             f"#define PV_ROWS       {PV_ROWS}                    /* score slots, P inputs, V rows */\n"
             f"#define SM_CHUNKS     {SA_CHUNKS}\n#define ATT_MASK      0                      /* self */\n"
             if kind == "SA" else
             f"#define CA_SLOTS      {PRE_KEYS}                    /* 3 K^T tiles, P inputs, V rows */\n"
             f"#define CA_CHUNKS     {CA_CHUNKS}\n")
    header = f"""/* {hname}.h: generated by gen_attn_layer.py{' --cross' if args.cross else ''} from real data, do not edit. */
#ifndef {guard}
#define {guard}

#include <stdint.h>

/* {kind} = expert layer {L}; binary data files are in ATTN_DATA_DIR */
#define ATTN_DATA_DIR "{outdir}"

#define TOKENS        {T}
#define D_MODEL       {D_MODEL}
#define HEAD_DIM      {HD}
#define N_Q_HEADS     {NQ}
#define N_KV_HEADS    {NKV}
#define GQA           {GQA}
#define TILE_BYTES    {TILE_BYTES}                  /* one 720 x 64 W4 tile */
#define TILE_STRIDE   {TILE_STRIDE}                  /* + 64 x int32 Q24 channel scales */
#define ATT_ROW_BYTES (N_Q_HEADS * HEAD_DIM)
#define KV_IMG_BYTES  ({PRE_KEYS} * HEAD_DIM)      /* KT / V image per KV head: 12,288 B */
#define P_VALID       {p_valid}                    /* valid prefix keys of the test frame */
#define POS_Q0        {pos_q0}                    /* RoPE position of action token 0 */
{shape}#define MACRO_ROWS    {MACRO_ROWS}
#define ROW_SLOTS     {ROW_SLOTS}
#define SM_SHIFT      {SM_SHIFT}
#define REQ_SHIFT     {REQ_SHIFT}

/* register constants (from scales.json; written by the CPU once per layer / per projection) */
{c_arr("C_ROW", C_ROW)}{c_arr("INV_Q", INV_Q)}{kv}{c_arr("MULT_ATT", MULT_ATT)}
#endif /* {guard} */
"""
    with open(os.path.join(outdir, f"{hname}.h"), "w") as f:
        f.write(header)
    print(f"wrote {len(files) + 2} files to {outdir}")
    print(report, end="")


if __name__ == "__main__":
    main()
