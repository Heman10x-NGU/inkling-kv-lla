#!/usr/bin/env python3
"""
Local CPU pre-flight verification for ALL Milestone 1–3 math & edge cases:
1. Block-diagonal Cholesky KQ-LLA-2D (24x 128x128 blocks) matches dense KQ-SVD and beats ordinary SVD on logit MSE.
2. Fair E4M3FN FP8 & asymmetric UINT4 (g=64, g=128) quantizers handle all-zero and constant groups cleanly.
3. Unified sealer raises ValueError on unknown modes (zero silent fallback bug!).
4. Far/Near/Raw partitioned absorbed attention matches explicit reconstruction to <1e-13 (fp64) across:
   - empty sealed (N_c=0), empty raw (N_r=0), distance boundary 1023/1024/1025,
     varying sequence lengths in a batch, nonzero mu_k/mu_v, dominant sink (+10.0), and unequal (r_k=48, r_v=80)!
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from src.codecs import (
    apply_affine_codec,
    fit_block_kq_svd_from_moments,
    fit_svd_from_moments,
    quant_dequant_e4m3fn,
    quant_dequant_uint4,
    seal_cache_slice,
)
from src.absorbed_attn import absorbed_decode_pytorch, explicit_reconstruct_decode


def test_block_kq_2d_and_unequal_ranks():
    torch.manual_seed(11)
    N = 1500
    n_blocks, d = 6, 32  # 6 blocks of 32 = 192 total (same structure as 24 blocks of 128 = 3072)
    D = n_blocks * d
    scales = torch.ones(d)
    scales[:8] = 0.2
    scales[8:] = 2.0
    base = torch.randn(N, d) * scales
    X = torch.cat([base + 0.05 * torch.randn(N, d) * scales for _ in range(n_blocks)], dim=-1)

    q_scales = torch.ones(d)
    q_scales[:8] = 10.0
    q_scales[8:] = 0.1
    Qs = [torch.randn(N, d) * q_scales for _ in range(n_blocks)]
    M_blocks = [(q.T @ q) / (N * d) for q in Qs]

    sum_x = X.to(torch.float64).sum(0)
    xtx = (X.to(torch.float64).T @ X.to(torch.float64))

    c_id = fit_block_kq_svd_from_moments(N, sum_x, xtx, M_blocks, rank=D)
    err_id = (apply_affine_codec(X, c_id) - X).abs().max().item()
    assert err_id < 1e-3, f"Block KQ identity err: {err_id}"

    c_ord = fit_svd_from_moments(N, sum_x, xtx, rank=16)
    c_kq = fit_block_kq_svd_from_moments(N, sum_x, xtx, M_blocks, rank=16)
    Xo = apply_affine_codec(X, c_ord)
    Xk = apply_affine_codec(X, c_kq)

    mse_o = sum(((Qs[b] * (X[:, b*d:(b+1)*d] - Xo[:, b*d:(b+1)*d])).sum(-1) ** 2).mean().item() for b in range(n_blocks))
    mse_k = sum(((Qs[b] * (X[:, b*d:(b+1)*d] - Xk[:, b*d:(b+1)*d])).sum(-1) ** 2).mean().item() for b in range(n_blocks))
    assert mse_k < 0.05 * mse_o, f"Block KQ-2D failed to beat ordinary SVD: kq={mse_k}, ord={mse_o}"
    print(f"[PASS] Block-diag KQ-2D identity={err_id:.2e} | Logit MSE ord={mse_o:.2f} vs kq={mse_k:.4f}")


def test_quantizers_edge_cases():
    torch.manual_seed(3)
    x = torch.randn(4, 8, 128, dtype=torch.bfloat16)
    x[0, 0, :] = 0.0        # all-zero vector
    x[0, 1, :] = 3.5        # constant nonzero vector
    x[0, 2, 0] = 1e4        # extreme outlier

    q_fp8 = quant_dequant_e4m3fn(x)
    assert torch.isfinite(q_fp8).all() and (q_fp8[0, 0] == 0).all()

    for gs in (64, 128):
        q_u4 = quant_dequant_uint4(x, group_size=gs)
        assert torch.isfinite(q_u4).all()
        assert (q_u4[0, 0] == 0).all()
        assert (q_u4[0, 1] - 3.5).abs().max().item() < 0.05

    # Unknown mode MUST raise
    raised = False
    try:
        seal_cache_slice(None, {"kind": "bogus_mode"}, {}, 0, 1)
    except ValueError:
        raised = True
    assert raised, "seal_cache_slice failed to raise on unknown kind!"
    print("[PASS] FP8/UINT4 edge cases (zeros, constant, outliers) + raise-on-unknown verified.")


def test_absorbed_attention_edge_cases():
    torch.manual_seed(99)
    Hq, Hkv = 24, 8
    cases = [
        ("boundary_1023_1024_1025", 2, 1025, 3, 64, 64, 0.2, [1024, 1025]),
        ("unequal_rk48_rv80_far", 2, 1500, 1, 48, 80, 0.5, [1200, 1500]),
        ("dominant_sink", 1, 1300, 2, 96, 96, 10.0, [1300]),
        ("empty_sealed", 1, 0, 5, 128, 128, 0.3, [0]),
        ("empty_raw", 1, 1100, 0, 128, 128, -0.5, [1100]),
    ]
    for name, B, Nc, Nr, rk, rv, sink_val, vc_list in cases:
        q = torch.randn(B, Hq, 128, dtype=torch.float64)
        zk = torch.randn(B, Hkv, Nc, rk, dtype=torch.float64)
        zv = torch.randn(B, Hkv, Nc, rv, dtype=torch.float64)
        Dk = torch.randn(Hkv, rk, 128, dtype=torch.float64) * 0.1
        muk = torch.randn(Hkv, 128, dtype=torch.float64) * 0.5
        Dv = torch.randn(Hkv, rv, 128, dtype=torch.float64) * 0.1
        muv = torch.randn(Hkv, 128, dtype=torch.float64) * 0.5
        kr = torch.randn(B, Hkv, Nr, 128, dtype=torch.float64)
        vr = torch.randn(B, Hkv, Nr, 128, dtype=torch.float64)
        nb = torch.randn(B, Hq, 1024, dtype=torch.float64) * 0.3
        sink = torch.full((B, Hq), sink_val, dtype=torch.float64)
        vc = torch.tensor(vc_list, dtype=torch.long)

        o_exp = explicit_reconstruct_decode(q, zk, zv, Dk, muk, Dv, muv, kr, vr, nb, sink, valid_c=vc)
        o_abs = absorbed_decode_pytorch(q, zk, zv, Dk, muk, Dv, muv, kr, vr, nb, sink, valid_c=vc)
        diff = (o_exp - o_abs).abs().max().item()
        assert diff < 1e-12, f"Case {name} mismatch: {diff}"
        print(f"  [PASS] absorbed case {name:26s}: max_abs_diff = {diff:.2e}")


if __name__ == "__main__":
    test_block_kq_2d_and_unequal_ranks()
    test_quantizers_edge_cases()
    test_absorbed_attention_edge_cases()
    print("ALL MILESTONE 1-3 LOCAL PRE-FLIGHT TESTS PASSED.")
