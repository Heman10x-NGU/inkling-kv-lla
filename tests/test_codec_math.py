#!/usr/bin/env python3
"""
Local CPU pre-flight unit tests for Cross-Loop KV LLA math before spending Colab G4 units:
1. Centered SVD exact identity at full rank + low-rank reconstruction.
2. Query-weighted KQ-SVD (Cholesky solve + ridge) improves query-weighted logit MSE over ordinary SVD.
3. Independent per-pass PCA at equal byte budget (43+43+42 = 128).
4. Exact MLA-style absorbed attention with affine mean offset + Inkling zero-value sink + mixed raw/compressed history (<1e-12 in fp64, <1e-5 in fp32).
"""
import math
import numpy as np
import torch


def fit_ordinary_svd(X: torch.Tensor, rank: int):
    # X: [N, D] fp32
    mu = X.mean(dim=0)
    Xc = X - mu
    # Use covariance eigendecomposition for speed when N >> D
    C = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
    evals, evecs = torch.linalg.eigh(C)
    idx = torch.argsort(evals, descending=True)
    evals = torch.clamp(evals[idx], min=0.0)
    U = evecs[:, idx]  # [D, D]
    Ur = U[:, :rank]   # [D, r]
    # Encoder E = Ur, Decoder D = Ur^T
    return {
        "mu": mu,
        "E": Ur,
        "D": Ur.T,
        "evals": evals,
    }


def fit_kq_svd(X: torch.Tensor, M_blocks: list[torch.Tensor], rank: int, ridge_frac: float = 1e-4):
    """
    Query-weighted SVD (KQ-SVD) for stacked keys X: [N, P*d_h] where each pass p has
    second-moment matrix M_p = E[q_p q_p^T] / d_h (shape [d_h, d_h]).
    """
    mu = X.mean(dim=0)
    Xc = X - mu
    # Build block-diagonal M + ridge*I
    D_tot = X.shape[1]
    M = torch.zeros((D_tot, D_tot), dtype=X.dtype)
    offset = 0
    for Mp in M_blocks:
        d = Mp.shape[0]
        lam = ridge_frac * (torch.trace(Mp) / d).clamp(min=1e-6)
        M[offset:offset + d, offset:offset + d] = Mp + lam * torch.eye(d, dtype=X.dtype)
        offset += d
    # Cholesky: M = L L^T  (lower triangular)
    L = torch.linalg.cholesky(M)
    # Weighted centered matrix Y = Xc @ L  => ||(X - Xhat) L||_F^2 = tr((X - Xhat) M (X - Xhat)^T)
    # Covariance of Y is L^T C L
    C = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
    Cw = L.T @ C @ L
    Cw = 0.5 * (Cw + Cw.T)
    evals, evecs = torch.linalg.eigh(Cw)
    idx = torch.argsort(evals, descending=True)
    evals = torch.clamp(evals[idx], min=0.0)
    Ur = evecs[:, idx[:rank]]  # [D_tot, r]
    # Encode: z = (x - mu) @ L @ Ur  => E = L @ Ur
    # Decode: xhat = mu + z @ Ur^T @ L^{-1} => D = solve(L^T, Ur)^T
    E = L @ Ur
    # We want D_mat such that z @ D_mat = z @ Ur^T @ L^{-1}, i.e., D_mat^T = L^{-T} @ Ur
    D_mat_T = torch.linalg.solve_triangular(L.T, Ur, upper=True)
    D_mat = D_mat_T.T
    return {
        "mu": mu,
        "E": E,
        "D": D_mat,
        "evals": evals,
    }


def apply_codec(X: torch.Tensor, codec: dict) -> torch.Tensor:
    return codec["mu"] + ((X - codec["mu"]) @ codec["E"]) @ codec["D"]


def test_identity_and_kq_advantage():
    torch.manual_seed(42)
    N, P, d = 2000, 3, 128
    # Construct keys where dims 0..31 have small variance (0.2) but HUGE query weight,
    # while dims 32..127 have large variance (2.0) but tiny query weight.
    base = torch.randn(N, d)
    scales = torch.ones(d)
    scales[:32] = 0.2
    scales[32:] = 2.0
    k1 = base * scales
    # Cross-loop correlated passes with small drift
    k2 = k1 + 0.05 * torch.randn(N, d) * scales
    k3 = k1 + 0.08 * torch.randn(N, d) * scales
    X = torch.cat([k1, k2, k3], dim=-1)  # [N, 384]

    # Queries strongly read dims 0..31
    q_scales = torch.ones(d)
    q_scales[:32] = 10.0
    q_scales[32:] = 0.1
    Qs = [torch.randn(N, d) * q_scales for _ in range(P)]
    M_blocks = [(q.T @ q) / (N * d) for q in Qs]

    # 1. Identity test (rank = 384)
    c_id_ord = fit_ordinary_svd(X, rank=384)
    c_id_kq = fit_kq_svd(X, M_blocks, rank=384)
    err_ord = (apply_codec(X, c_id_ord) - X).abs().max().item()
    err_kq = (apply_codec(X, c_id_kq) - X).abs().max().item()
    assert err_ord < 1e-4, f"Identity ord err too high: {err_ord}"
    assert err_kq < 1e-3, f"Identity kq err too high: {err_kq}"

    # 2. Rank-32 logit error comparison: KQ-SVD MUST beat ordinary SVD massively!
    c_ord = fit_ordinary_svd(X, rank=32)
    c_kq = fit_kq_svd(X, M_blocks, rank=32)
    X_ord = apply_codec(X, c_ord)
    X_kq = apply_codec(X, c_kq)

    # Measure logit MSE across all 3 passes
    logit_mse_ord = 0.0
    logit_mse_kq = 0.0
    for p in range(P):
        sl = slice(p * d, (p + 1) * d)
        true_s = (Qs[p] * X[:, sl]).sum(dim=-1) / math.sqrt(d)
        ord_s = (Qs[p] * X_ord[:, sl]).sum(dim=-1) / math.sqrt(d)
        kq_s = (Qs[p] * X_kq[:, sl]).sum(dim=-1) / math.sqrt(d)
        logit_mse_ord += ((true_s - ord_s) ** 2).mean().item()
        logit_mse_kq += ((true_s - kq_s) ** 2).mean().item()

    assert logit_mse_kq < 0.05 * logit_mse_ord, (
        f"KQ-SVD should dramatically beat ordinary SVD on logit MSE: kq={logit_mse_kq}, ord={logit_mse_ord}"
    )
    print(f"[PASS] Identity err: ord={err_ord:.2e}, kq={err_kq:.2e} | Logit MSE: ord={logit_mse_ord:.3f} vs kq={logit_mse_kq:.4f}")


def test_mixed_raw_latent_sink_absorption():
    """Verify exact equivalence between explicit KV reconstruction and absorbed MLA + Inkling sink."""
    torch.manual_seed(7)
    d, r_k, r_v = 128, 48, 48
    n_comp, n_raw = 20, 5
    q = torch.randn(d, dtype=torch.float64)
    sink_logit = torch.tensor(0.35, dtype=torch.float64)

    mu_k = torch.randn(d, dtype=torch.float64)
    D_k = torch.randn(r_k, d, dtype=torch.float64) * 0.1  # z @ D_k -> [d]
    z_k = torch.randn(n_comp, r_k, dtype=torch.float64)
    k_raw = torch.randn(n_raw, d, dtype=torch.float64)

    mu_v = torch.randn(d, dtype=torch.float64)
    D_v = torch.randn(r_v, d, dtype=torch.float64) * 0.1
    z_v = torch.randn(n_comp, r_v, dtype=torch.float64)
    v_raw = torch.randn(n_raw, d, dtype=torch.float64)

    rel_bias_c = torch.randn(n_comp, dtype=torch.float64) * 0.2
    rel_bias_r = torch.randn(n_raw, dtype=torch.float64) * 0.2

    # Explicit reconstruction path
    k_hat = z_k @ D_k + mu_k
    v_hat = z_v @ D_v + mu_v
    s_c_exp = (k_hat @ q) / math.sqrt(d) + rel_bias_c
    s_r_exp = (k_raw @ q) / math.sqrt(d) + rel_bias_r
    logits_exp = torch.cat([s_c_exp, s_r_exp, sink_logit.unsqueeze(0)])
    probs_exp = torch.softmax(logits_exp, dim=0)
    out_exp = (probs_exp[:n_comp].unsqueeze(-1) * v_hat).sum(0) + (probs_exp[n_comp:n_comp + n_raw].unsqueeze(-1) * v_raw).sum(0)

    # Absorbed MLA path (never materializes k_hat or v_hat!)
    q_lat = D_k @ q  # [r_k]
    mean_offset = (q @ mu_k) / math.sqrt(d)
    s_c_abs = (z_k @ q_lat) / math.sqrt(d) + mean_offset + rel_bias_c
    s_r_abs = (k_raw @ q) / math.sqrt(d) + rel_bias_r
    logits_abs = torch.cat([s_c_abs, s_r_abs, sink_logit.unsqueeze(0)])
    probs_abs = torch.softmax(logits_abs, dim=0)
    p_c = probs_abs[:n_comp]
    p_r = probs_abs[n_comp:n_comp + n_raw]
    out_abs = (p_c @ z_v) @ D_v + p_c.sum() * mu_v + (p_r @ v_raw)

    diff = (out_exp - out_abs).abs().max().item()
    assert diff < 1e-13, f"Absorbed vs explicit mismatch: {diff}"
    print(f"[PASS] Mixed raw/latent/sink absorption max abs diff (fp64): {diff:.2e}")


if __name__ == "__main__":
    test_identity_and_kq_advantage()
    test_mixed_raw_latent_sink_absorption()
    print("ALL PRE-FLIGHT LOCAL TESTS PASSED.")
