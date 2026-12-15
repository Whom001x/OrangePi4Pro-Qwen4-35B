#!/usr/bin/env python3
"""Bit-exact & FP16-fast parity verification of liblamq_opi.so against LookAtMyQuant codec.py math."""
import ctypes
import math
import os
import sys
import numpy as np

PERIODIC_RTR_KSEQ = {
    "rtr1": (1,), "rtr2": (2,), "rtr3": (3,), "rtr4": (4,), "rtr5": (5,),
    "rtr1p5": (1, 2), "rtr2p25": (2, 2, 2, 3), "rtr2p5": (2, 3),
    "rtr2p75": (2, 3, 3, 3), "rtr3p5": (3, 4),
}


def ref_fwht(x):
    y = np.asarray(x, dtype=np.float32).copy()
    n = y.shape[-1]
    h = 1
    while h < n:
        y = y.reshape(-1, 2, h)
        a, b = y[:, 0, :], y[:, 1, :]
        y = np.stack([a + b, a - b], axis=1).reshape(n)
        h <<= 1
    return y * np.float32(1.0 / math.sqrt(n))


def ref_rtr_bit_offsets(n, steps):
    p = len(steps)
    periods = np.arange(n // p - 1, -1, -1, dtype=np.int32) * sum(steps)
    if p == 1:
        return periods
    poff = np.array([sum(steps[i + 1:]) for i in range(p)], dtype=np.int32)
    return (periods[:, None] + poff[None, :]).reshape(n)


def ref_decode_trellis(packed_i32, scales_f16, lut_f32, n, fmt):
    steps = PERIODIC_RTR_KSEQ[fmt]
    u = np.ascontiguousarray(packed_i32).view(np.uint32).astype(np.uint64)
    u = np.concatenate([u, np.zeros((*u.shape[:-1], 1), dtype=np.uint64)], axis=-1)
    bp = ref_rtr_bit_offsets(n, steps)
    wi, off = bp >> 5, bp & 31
    pair = u[..., wi] | (u[..., wi + 1] << np.uint64(32))
    states = ((pair >> off.astype(np.uint64)) & np.uint64(4095)).astype(np.int64)
    return lut_f32[states] * scales_f16.astype(np.float32)[..., None]


def ref_unpack_lm(packed, n, bits):
    if bits == 8:
        return packed.astype(np.int64)
    if bits == 4:
        p = packed.astype(np.int64)
        return np.stack([p & 15, (p >> 4) & 15], axis=-1).reshape(-1, n)
    if bits == 6:
        t = packed.astype(np.int64).reshape(-1, n // 4, 3)
        v = t[..., 0] | (t[..., 1] << 8) | (t[..., 2] << 16)
        return np.stack([v & 63, (v >> 6) & 63, (v >> 12) & 63, (v >> 18) & 63], axis=-1).reshape(-1, n)
    if bits == 5:
        u = np.ascontiguousarray(packed).view(np.uint32).astype(np.uint64)
        u = np.concatenate([u, np.zeros((u.shape[0], 1), dtype=np.uint64)], axis=-1)
        bp = np.arange(n, dtype=np.int64) * 5
        wi, off = bp >> 5, bp & 31
        pair = u[:, wi] | (u[:, wi + 1] << np.uint64(32))
        return ((pair >> off.astype(np.uint64)) & np.uint64(31)).astype(np.int64)
    raise ValueError(bits)


def main():
    lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "build/liblamq_opi.so"))
    # NumPy .ctypes.data is a Python integer. Preserve all 64 address bits on the board.
    types = {"p": ctypes.c_void_p, "i": ctypes.c_int, "s": ctypes.c_char_p, "f": ctypes.c_float}
    signatures = {
        "rht_in_f32": "pppi", "rht_out_f32": "pppi",
        "gemv_rtr": "pppppiisi", "gemv_lm": "pppppiiii",
        "gemv_rtr_sdot": "pppppiis", "gemv_rtr_sdot_nopair": "pppppiis",
        "gemv_lm_sdot": "pppppiii", "gemv_bf16": "pppii",
        "gemm_rtr_sdot_batch": "pppppiiis", "gemm_lm_sdot_batch": "pppppiiii",
        "gdn_step": "ppppffpi", "gdn_step_batch": "ppppppppii",
        "gdn_replay": "pppppii", "gdn_conv_silu": "ppppi",
        "hc_silu_scale": "pif", "hc_gated_mix": "pppii", "silu_mul": "pppi",
        "qsa_score_q8": "pppiii",
    }
    for name, sig in signatures.items():
        fn = getattr(lib, "lamq_" + name)
        fn.argtypes = [types[c] for c in sig]
        fn.restype = None
    rng = np.random.default_rng(2026)

    # 1. RHT In / Out
    for n in (128, 256, 512, 2048, 8192):
        x = rng.standard_normal(n).astype(np.float32)
        signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=n)
        y_c = np.zeros(n, dtype=np.float32)
        lib.lamq_rht_in_f32(x.ctypes.data, signs.ctypes.data, y_c.ctypes.data, n)
        y_ref = ref_fwht(x * signs.astype(np.float32))
        err = float(np.max(np.abs(y_c - y_ref)))
        assert err < 1e-5, f"rht_in n={n} err={err}"

        lib.lamq_rht_out_f32(x.ctypes.data, signs.ctypes.data, y_c.ctypes.data, n)
        y_ref = ref_fwht(x) * signs.astype(np.float32)
        err2 = float(np.max(np.abs(y_c - y_ref)))
        assert err2 < 1e-5, f"rht_out n={n} err={err2}"
    print("[PASS] NEON FWHT rht_in & rht_out (dims 128..8192) max_err < 1e-5")

    # 2. All 10 Periodic RTR formats (FP32 exact, FP16, and Round 2 SDOT)
    M, N = 64, 512
    lut = rng.standard_normal(4096).astype(np.float32)
    x_hat = rng.standard_normal(N).astype(np.float32)
    scales = (0.02 + 0.03 * rng.random(M)).astype(np.float16)

    for fmt, steps in PERIODIC_RTR_KSEQ.items():
        wpr = ((N // len(steps)) * sum(steps)) // 32
        codes = rng.integers(0, 1 << 32, size=(M, wpr), dtype=np.uint32).view(np.int32)
        W_ref = ref_decode_trellis(codes, scales, lut, N, fmt)
        y_ref = W_ref @ x_hat

        for fast_f16 in (0, 1):
            y_c = np.zeros(M, dtype=np.float32)
            lib.lamq_gemv_rtr(
                codes.ctypes.data, scales.ctypes.data, lut.ctypes.data, x_hat.ctypes.data,
                y_c.ctypes.data, M, N, fmt.encode(), fast_f16
            )
            max_err = float(np.max(np.abs(y_c - y_ref)))
            rel_err = float(np.linalg.norm(y_c - y_ref) / (np.linalg.norm(y_ref) + 1e-9))
            tol = 1e-4 if fast_f16 == 0 else 5e-3
            assert rel_err < tol, f"{fmt} fast_f16={fast_f16} rel_err={rel_err} max_err={max_err}"

        sdot_msg = ""
        if len(steps) == 1:
            y_s = np.zeros(M, dtype=np.float32)
            lib.lamq_gemv_rtr_sdot(
                codes.ctypes.data, scales.ctypes.data, lut.ctypes.data, x_hat.ctypes.data,
                y_s.ctypes.data, M, N, fmt.encode()
            )
            s_err = float(np.linalg.norm(y_s - y_ref) / (np.linalg.norm(y_ref) + 1e-9))
            assert s_err < 0.015, f"{fmt} sdot rel_err={s_err}"
            sdot_msg = f" | SDOT rel_err={s_err:.2e}"
        print(f"  [PASS] {fmt:7s} (wpr={wpr:2d}): fp32 & fp16 verified{sdot_msg}")

    # 3. Lloyd-Max lm4, lm5, lm6, lm8 (FP32, FP16, and Round 2 vqtbl+SDOT)
    for bits in (4, 5, 6, 8):
        lm_lut = rng.standard_normal(1 << bits).astype(np.float32)
        row_bytes = (N * bits) // 8
        codes = rng.integers(0, 256, size=(M, row_bytes), dtype=np.uint8)
        idx = ref_unpack_lm(codes, N, bits)
        W_ref = lm_lut[idx] * scales.astype(np.float32)[:, None]
        y_ref = W_ref @ x_hat
        for fast_f16 in (0, 1):
            y_c = np.zeros(M, dtype=np.float32)
            lib.lamq_gemv_lm(
                codes.ctypes.data, scales.ctypes.data, lm_lut.ctypes.data, x_hat.ctypes.data,
                y_c.ctypes.data, M, N, bits, fast_f16
            )
            rel_err = float(np.linalg.norm(y_c - y_ref) / (np.linalg.norm(y_ref) + 1e-9))
            tol = 1e-4 if fast_f16 == 0 else 5e-3
            assert rel_err < tol, f"lm{bits} fast_f16={fast_f16} rel_err={rel_err}"

        y_s = np.zeros(M, dtype=np.float32)
        lib.lamq_gemv_lm_sdot(
            codes.ctypes.data, scales.ctypes.data, lm_lut.ctypes.data, x_hat.ctypes.data,
            y_s.ctypes.data, M, N, bits
        )
        s_err = float(np.linalg.norm(y_s - y_ref) / (np.linalg.norm(y_ref) + 1e-9))
        assert s_err < 0.015, f"lm{bits} sdot rel_err={s_err}"
        print(f"  [PASS] lm{bits}    (rb={row_bytes:3d}): fp32 & fp16 verified | vqtbl+SDOT rel_err={s_err:.2e}")

    # 4. BF16 GEMV
    w_f32 = rng.standard_normal((M, N)).astype(np.float32)
    w_bf16 = (w_f32.view(np.uint32) >> 16).astype(np.uint16)
    w_ref = (w_bf16.astype(np.uint32) << 16).view(np.float32)
    y_ref = w_ref @ x_hat
    y_c = np.zeros(M, dtype=np.float32)
    lib.lamq_gemv_bf16(w_bf16.ctypes.data, x_hat.ctypes.data, y_c.ctypes.data, M, N)
    rel_err = float(np.linalg.norm(y_c - y_ref) / (np.linalg.norm(y_ref) + 1e-9))
    assert rel_err < 1e-5, f"bf16 rel_err={rel_err}"
    print(f"  [PASS] bf16    NEON GEMV verified (rel_err={rel_err:.2e})")

    # 5. GatedDeltaNet 128x128 step
    S0 = rng.standard_normal((128, 128)).astype(np.float32) * 0.1
    q = rng.standard_normal(128).astype(np.float32) * 0.1
    k = rng.standard_normal(128).astype(np.float32) * 0.1
    v = rng.standard_normal(128).astype(np.float32) * 0.5
    dec, beta = 0.93, 0.27
    S_ref = S0 * dec
    kv_mem = (S_ref * k[:, None]).sum(axis=0)
    delta = (v - kv_mem) * beta
    S_ref = S_ref + k[:, None] * delta[None, :]
    out_ref = (S_ref * q[:, None]).sum(axis=0)

    S_c = S0.copy()
    out_c = np.zeros(128, dtype=np.float32)
    lib.lamq_gdn_step(S_c.ctypes.data, q.ctypes.data, k.ctypes.data, v.ctypes.data,
                      ctypes.c_float(dec), ctypes.c_float(beta), out_c.ctypes.data, 128)
    assert float(np.max(np.abs(out_c - out_ref))) < 1e-5
    assert float(np.max(np.abs(S_c - S_ref))) < 1e-5
    print("  [PASS] GatedDeltaNet 128x128 NEON step verified (max_err < 1e-5)")

    # 6. Round 3 Batched SDOT GEMM (B=4) for RTR2/3/4 (incl. Pair-LUT) and LM4/5/6/8
    B = 4
    X_hat = rng.standard_normal((B, N)).astype(np.float32)
    for fmt in ("rtr2", "rtr3", "rtr4"):
        steps = PERIODIC_RTR_KSEQ[fmt]
        wpr = ((N // len(steps)) * sum(steps)) // 32
        codes = rng.integers(0, 1 << 32, size=(M, wpr), dtype=np.uint32).view(np.int32)
        W_ref = ref_decode_trellis(codes, scales, lut, N, fmt)
        Y_ref = X_hat @ W_ref.T
        Y_c = np.zeros((B, M), dtype=np.float32)
        lib.lamq_gemm_rtr_sdot_batch(
            codes.ctypes.data, scales.ctypes.data, lut.ctypes.data,
            X_hat.ctypes.data, Y_c.ctypes.data, B, M, N, fmt.encode()
        )
        b_err = float(np.linalg.norm(Y_c - Y_ref) / (np.linalg.norm(Y_ref) + 1e-9))
        assert b_err < 0.015, f"batch {fmt} rel_err={b_err}"
        print(f"  [PASS] Batch(B={B}) {fmt:4s} SDOT+PairLUT GEMM verified (rel_err={b_err:.2e})")

    for bits in (4, 5, 6, 8):
        lm_lut = rng.standard_normal(1 << bits).astype(np.float32)
        row_bytes = (N * bits) // 8
        codes = rng.integers(0, 256, size=(M, row_bytes), dtype=np.uint8)
        idx = ref_unpack_lm(codes, N, bits)
        W_ref = lm_lut[idx] * scales.astype(np.float32)[:, None]
        Y_ref = X_hat @ W_ref.T
        Y_c = np.zeros((B, M), dtype=np.float32)
        lib.lamq_gemm_lm_sdot_batch(
            codes.ctypes.data, scales.ctypes.data, lm_lut.ctypes.data,
            X_hat.ctypes.data, Y_c.ctypes.data, B, M, N, bits
        )
        b_err = float(np.linalg.norm(Y_c - Y_ref) / (np.linalg.norm(Y_ref) + 1e-9))
        assert b_err < 0.015, f"batch lm{bits} rel_err={b_err}"
        print(f"  [PASS] Batch(B={B}) lm{bits}  vqtbl+SDOT GEMM verified (rel_err={b_err:.2e})")

    # 7. Round 3 Batched L1d-strip GDN (B=4) + Exact Rollback Replay (n_keep=2)
    qb = rng.standard_normal((B, 128)).astype(np.float32) * 0.1
    kb = rng.standard_normal((B, 128)).astype(np.float32) * 0.1
    vb = rng.standard_normal((B, 128)).astype(np.float32) * 0.5
    decb = np.array([0.93, 0.95, 0.91, 0.96], dtype=np.float32)
    betab = np.array([0.27, 0.31, 0.19, 0.42], dtype=np.float32)
    S_ref_b = S0.copy()
    out_ref_b = np.zeros((B, 128), dtype=np.float32)
    S_after2 = None
    for t in range(B):
        S_ref_b = S_ref_b * decb[t]
        km = (S_ref_b * kb[t][:, None]).sum(axis=0)
        dl = (vb[t] - km) * betab[t]
        S_ref_b = S_ref_b + kb[t][:, None] * dl[None, :]
        out_ref_b[t] = (S_ref_b * qb[t][:, None]).sum(axis=0)
        if t == 1:
            S_after2 = S_ref_b.copy()

    S_out_c = np.zeros_like(S0)
    out_c_b = np.zeros((B, 128), dtype=np.float32)
    lib.lamq_gdn_step_batch(S0.ctypes.data, S_out_c.ctypes.data, qb.ctypes.data, kb.ctypes.data,
                            vb.ctypes.data, decb.ctypes.data, betab.ctypes.data, out_c_b.ctypes.data, B, 128)
    assert float(np.max(np.abs(out_c_b - out_ref_b))) < 1e-5
    assert float(np.max(np.abs(S_out_c - S_ref_b))) < 1e-5

    S_rep = S0.copy()
    lib.lamq_gdn_replay(S_rep.ctypes.data, kb.ctypes.data, vb.ctypes.data, decb.ctypes.data, betab.ctypes.data, 2, 128)
    assert float(np.max(np.abs(S_rep - S_after2))) < 1e-5
    print("  [PASS] Round 3 Batched GDN (B=4) + Exact Rollback Replay (n_keep=2) verified (max_err < 1e-5)")

    # 8. NEON Conv1D + fast_exp SiLU parity
    dim_c = 2048
    cbuf = rng.standard_normal((3, dim_c)).astype(np.float32)
    cw = rng.standard_normal((4, dim_c)).astype(np.float32) * 0.3
    xnew = rng.standard_normal(dim_c).astype(np.float32)
    acc_ref = cbuf[0]*cw[0] + cbuf[1]*cw[1] + cbuf[2]*cw[2] + xnew*cw[3]
    y_silu_ref = acc_ref / (1.0 + np.exp(-acc_ref))
    y_silu_c = np.zeros(dim_c, dtype=np.float32)
    cbuf_c = cbuf.copy()
    lib.lamq_gdn_conv_silu(cbuf_c.ctypes.data, cw.ctypes.data, xnew.ctypes.data, y_silu_c.ctypes.data, dim_c)
    assert float(np.max(np.abs(y_silu_c - y_silu_ref))) < 1e-5
    print("  [PASS] Round 3 NEON Conv1D + fast_exp SiLU verified (max_err < 1e-5)")

    # 9. Round 5 Core-aware pair_rtr3 (A76) vs 1-load lut4k (A55) bit-exact identity
    steps3 = PERIODIC_RTR_KSEQ["rtr3"]
    wpr3 = ((N // len(steps3)) * sum(steps3)) // 32
    codes3 = rng.integers(0, 1 << 32, size=(M, wpr3), dtype=np.uint32).view(np.int32)
    y_pair3 = np.zeros(M, dtype=np.float32)
    y_lut4k = np.zeros(M, dtype=np.float32)
    lib.lamq_gemv_rtr_sdot(codes3.ctypes.data, scales.ctypes.data, lut.ctypes.data, x_hat.ctypes.data,
                           y_pair3.ctypes.data, M, N, b"rtr3")
    lib.lamq_gemv_rtr_sdot_nopair(codes3.ctypes.data, scales.ctypes.data, lut.ctypes.data, x_hat.ctypes.data,
                                  y_lut4k.ctypes.data, M, N, b"rtr3")
    diff3 = float(np.max(np.abs(y_pair3 - y_lut4k)))
    assert diff3 == 0.0, f"pair_rtr3 vs 1-load lut4k mismatch: {diff3}"
    print("  [PASS] Round 5 rtr3 1-load pair_rtr3 (A76) == lut4k (A55) bit-exact (diff=0.0)")

    # 10. Round 5 NEON HC SiLU scale & 4-stream gated mix parity
    x_hc = rng.standard_normal(1024).astype(np.float32) * 2.0
    x_hc_c = x_hc.copy()
    sc = 0.25
    lib.lamq_hc_silu_scale(x_hc_c.ctypes.data, 1024, sc)
    v_ref = x_hc * sc
    y_hc_ref = v_ref / (1.0 + np.exp(-v_ref))
    hc_silu_err = float(np.max(np.abs(x_hc_c - y_hc_ref)))
    assert hc_silu_err < 1e-5, f"hc_silu_scale err={hc_silu_err}"

    C_hc, H_hc = 4, 2048
    hnorm = rng.standard_normal((C_hc, H_hc)).astype(np.float32)
    up_hc = rng.standard_normal((C_hc, H_hc)).astype(np.float32) * 2.5
    mix_c = np.zeros(H_hc, dtype=np.float32)
    lib.lamq_hc_gated_mix(hnorm.ctypes.data, up_hc.ctypes.data, mix_c.ctypes.data, C_hc, H_hc)
    mix_ref = (hnorm / (1.0 + np.exp(-up_hc))).mean(axis=0).astype(np.float32)
    mix_err = float(np.max(np.abs(mix_c - mix_ref)))
    assert mix_err < 1e-5, f"hc_gated_mix err={mix_err}"
    print(f"  [PASS] Round 5 NEON HC SiLU + 4-stream Gated Mix verified (max_err={max(hc_silu_err, mix_err):.2e})")

    # 11. Round 7 NEON MoE SwiGLU (silu_mul_f32_neon) parity
    g_m = rng.standard_normal(512).astype(np.float32) * 2.5
    u_m = rng.standard_normal(512).astype(np.float32) * 1.5
    o_m = np.zeros(512, dtype=np.float32)
    lib.lamq_silu_mul(g_m.ctypes.data, u_m.ctypes.data, o_m.ctypes.data, 512)
    o_ref = (g_m / (1.0 + np.exp(-g_m))) * u_m
    sw_err = float(np.max(np.abs(o_m - o_ref)))
    assert sw_err < 1e-5, f"silu_mul err={sw_err}"
    print(f"  [PASS] Round 7 NEON MoE SwiGLU (silu_mul_f32_neon) verified (max_err={sw_err:.2e})")

    # 12. Round 9 Q8_0 QSA Indexer SDOT scorer parity (n_groups=1024, 4 heads x 128 dim)
    n_grp, idx_nh, idx_d = 1024, 4, 128
    iq_qsa = rng.standard_normal((idx_nh, idx_d)).astype(np.float32) * 0.4
    k_cmp = rng.standard_normal((n_grp, idx_d)).astype(np.float32) * 0.4
    dots_ref = np.maximum(0.0, k_cmp @ iq_qsa.T).sum(axis=1).astype(np.float32)
    scores_c = np.zeros(n_grp, dtype=np.float32)
    lib.lamq_qsa_score_q8(iq_qsa.ctypes.data, k_cmp.ctypes.data, scores_c.ctypes.data, n_grp, idx_nh, idx_d)
    qsa_rel = float(np.linalg.norm(scores_c - dots_ref) / (np.linalg.norm(dots_ref) + 1e-9))
    top_ref = set(np.argsort(-dots_ref)[:128].tolist())
    top_c = set(np.argsort(-scores_c)[:128].tolist())
    overlap = len(top_ref & top_c) / 128.0
    assert qsa_rel < 0.015 and overlap >= 0.96, f"qsa_score_q8 rel_err={qsa_rel}, top128_overlap={overlap}"
    print(f"  [PASS] Round 9 Q8_0 QSA SDOT scorer (1024 groups) verified (rel_err={qsa_rel:.2e}, top128_overlap={overlap*100:.1f}%)")

    # 13. Round 10 BS=5 batched GEMM parity (rtr2/3/4 & lm4/5/6/8 for K=4 B=5 single-pass verify)
    B5 = 5
    X_b5_hat = rng.standard_normal((B5, N)).astype(np.float32)
    for fmt in ("rtr2", "rtr3", "rtr4"):
        steps = PERIODIC_RTR_KSEQ[fmt]
        wpr = ((N // len(steps)) * sum(steps)) // 32
        codes = rng.integers(0, 1 << 32, size=(M, wpr), dtype=np.uint32).view(np.int32)
        W_ref = ref_decode_trellis(codes, scales, lut, N, fmt)
        Y_ref = X_b5_hat @ W_ref.T
        Y_c = np.zeros((B5, M), dtype=np.float32)
        lib.lamq_gemm_rtr_sdot_batch(
            codes.ctypes.data, scales.ctypes.data, lut.ctypes.data,
            X_b5_hat.ctypes.data, Y_c.ctypes.data, B5, M, N, fmt.encode()
        )
        b_err = float(np.linalg.norm(Y_c - Y_ref) / (np.linalg.norm(Y_ref) + 1e-9))
        assert b_err < 0.015, f"batch5 {fmt} rel_err={b_err}"
        print(f"  [PASS] Round 10 Batch(B=5) {fmt:4s} SDOT+PairLUT GEMM verified (rel_err={b_err:.2e})")
    for bits in (4, 5, 6, 8):
        lm_lut = rng.standard_normal(1 << bits).astype(np.float32)
        row_bytes = (N * bits) // 8
        codes = rng.integers(0, 256, size=(M, row_bytes), dtype=np.uint8)
        idx = ref_unpack_lm(codes, N, bits)
        W_ref = lm_lut[idx] * scales.astype(np.float32)[:, None]
        Y_ref = X_b5_hat @ W_ref.T
        Y_c = np.zeros((B5, M), dtype=np.float32)
        lib.lamq_gemm_lm_sdot_batch(
            codes.ctypes.data, scales.ctypes.data, lm_lut.ctypes.data,
            X_b5_hat.ctypes.data, Y_c.ctypes.data, B5, M, N, bits
        )
        b_err = float(np.linalg.norm(Y_c - Y_ref) / (np.linalg.norm(Y_ref) + 1e-9))
        assert b_err < 0.015, f"batch5 lm{bits} rel_err={b_err}"
        print(f"  [PASS] Round 10 Batch(B=5) lm{bits}  vqtbl+SDOT GEMM verified (rel_err={b_err:.2e})")

    print("\nALL KERNEL PARITY CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()
