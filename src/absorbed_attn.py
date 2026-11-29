"""
Exact Affine-Sink Absorbed Attention for Inkling 2 Mini (PyTorch Reference + Partitioned Far/Near/Raw).

Mathematical specification (single decode step at query position i):
  - Inkling FULL attention has GQA-3 (H_q=24, H_kv=8, d_h=128), NO RoPE, learned 1024-distance
    query-conditioned relative-position bias b_h(i, j) (exactly 0 for i - j >= 1024!), and one
    per-head zero-value attention sink logit t_h(i).
  - For sealed history positions j in C (split into C_far with i-j >= 1024 [zero bias] and
    C_near with 0 < i-j < 1024 [with bias]), and raw active positions j in R:
      s_j (j in C) = (q_lat . z^K_j + q . mu^K) / sqrt(128) + b_h(i, j)
      s_j (j in R) = (q . k_j) / sqrt(128) + b_h(i, j)
      normalize [s_C, s_R, t_h] together via one global softmax in FP32
      o_h = (sum_{j in C} p_j z^V_j) @ D^V + (sum_{j in C} p_j) * mu^V + sum_{j in R} p_j v_j
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

HEAD_DIM = 128
INV_SQRT_D = 1.0 / math.sqrt(HEAD_DIM)
REL_EXTENT = 1024


def explicit_reconstruct_decode(
    q: torch.Tensor,          # [B, Hq, 128]
    z_k: torch.Tensor,        # [B, Hkv, N_c, r_k]
    z_v: torch.Tensor,        # [B, Hkv, N_c, r_v]
    D_k: torch.Tensor,        # [Hkv, r_k, 128]
    mu_k: torch.Tensor,       # [Hkv, 128]
    D_v: torch.Tensor,        # [Hkv, r_v, 128]
    mu_v: torch.Tensor,       # [Hkv, 128]
    k_raw: torch.Tensor,      # [B, Hkv, N_r, 128]
    v_raw: torch.Tensor,      # [B, Hkv, N_r, 128]
    near_bias: torch.Tensor,  # [B, Hq, 1024] where near_bias[..., d] = bias for distance d (0..1023)
    sink: torch.Tensor,       # [B, Hq]
    valid_c: Optional[torch.Tensor] = None,  # [B] number of valid sealed tokens (<= N_c)
) -> torch.Tensor:
    """Ground-truth explicit reconstruction oracle (supports fp64 / fp32 / bf16)."""
    B, Hq, _ = q.shape
    Hkv = z_k.shape[1]
    gqa = Hq // Hkv
    N_c = z_k.shape[2]
    N_r = k_raw.shape[2]
    dtype = q.dtype
    device = q.device

    # Reconstruct K_hat, V_hat: [B, Hkv, N_c, 128]
    if N_c > 0:
        k_hat = torch.einsum("bhnr,hrd->bhnd", z_k, D_k) + mu_k[None, :, None, :]
        v_hat = torch.einsum("bhnr,hrd->bhnd", z_v, D_v) + mu_v[None, :, None, :]
        k_all = torch.cat([k_hat, k_raw], dim=2) if N_r > 0 else k_hat
        v_all = torch.cat([v_hat, v_raw], dim=2) if N_r > 0 else v_hat
    else:
        k_all = k_raw
        v_all = v_raw

    S = N_c + N_r
    k_rep = k_all.repeat_interleave(gqa, dim=1)  # [B, Hq, S, 128]
    v_rep = v_all.repeat_interleave(gqa, dim=1)
    scores = torch.einsum("bhd,bhsd->bhs", q, k_rep) * INV_SQRT_D

    # Distances: token index j in [0..S-1], current query position is S-1 (if N_r > 0) else N_c
    # Specifically, for each batch b, valid sealed positions are [0..vc-1], raw positions are [N_c .. N_c + N_r - 1]
    if valid_c is None:
        valid_c = torch.full((B,), N_c, dtype=torch.long, device=device)

    # Compute exact distance per position j
    out = torch.empty((B, Hq, HEAD_DIM), dtype=dtype, device=device)
    for b in range(B):
        vc = int(valid_c[b].item())
        total_len = vc + N_r
        # Active indices in k_all: [0..vc-1] followed by [N_c..N_c+N_r-1]
        if vc < N_c:
            idx = torch.cat([
                torch.arange(0, vc, device=device),
                torch.arange(N_c, N_c + N_r, device=device),
            ])
            sc = scores[b, :, idx]  # [Hq, total_len]
            vv = v_rep[b, :, idx, :]
        else:
            sc = scores[b]
            vv = v_rep[b]
        # Query position is total_len - 1 (last raw token) if N_r > 0 else total_len
        q_pos = (total_len - 1) if N_r > 0 else total_len
        pos_idx = torch.arange(total_len, device=device)
        dist = q_pos - pos_idx  # >= 0
        in_near = dist < REL_EXTENT
        if in_near.any():
            sc = sc.clone()
            sc[:, in_near] = sc[:, in_near] + near_bias[b][:, dist[in_near]]
        logits = torch.cat([sc, sink[b].unsqueeze(-1)], dim=-1)
        probs = F.softmax(logits.to(torch.float64 if dtype == torch.float64 else torch.float32), dim=-1).to(dtype)
        p_tok = probs[:, :-1]  # drop sink
        out[b] = torch.einsum("hs,hsd->hd", p_tok, vv)
    return out


def absorbed_decode_pytorch(
    q: torch.Tensor,          # [B, Hq, 128]
    z_k: torch.Tensor,        # [B, Hkv, N_c, r_k]
    z_v: torch.Tensor,        # [B, Hkv, N_c, r_v]
    D_k: torch.Tensor,        # [Hkv, r_k, 128]
    mu_k: torch.Tensor,       # [Hkv, 128]
    D_v: torch.Tensor,        # [Hkv, r_v, 128]
    mu_v: torch.Tensor,       # [Hkv, 128]
    k_raw: torch.Tensor,      # [B, Hkv, N_r, 128]
    v_raw: torch.Tensor,      # [B, Hkv, N_r, 128]
    near_bias: torch.Tensor,  # [B, Hq, 1024]
    sink: torch.Tensor,       # [B, Hq]
    valid_c: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Exact MLA-absorbed decode without materializing K_hat or V_hat, explicitly splitting
    sealed history into:
      - C_far  (distance >= 1024, ZERO relative-bias lookup)
      - C_near (distance < 1024, query-conditioned relative-bias lookup)
      - R      (raw active tokens, native dot product + bias)
    Merged with ONE global softmax + Inkling zero-value sink logit.
    """
    B, Hq, _ = q.shape
    Hkv = z_k.shape[1]
    gqa = Hq // Hkv
    N_c = z_k.shape[2]
    N_r = k_raw.shape[2]
    dtype = q.dtype
    acc_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    device = q.device

    if valid_c is None:
        valid_c = torch.full((B,), N_c, dtype=torch.long, device=device)

    # Absorb D_k and mu_k into Q once per step:
    # D_k_rep: [Hq, r_k, 128], mu_k_rep: [Hq, 128]
    D_k_rep = D_k.repeat_interleave(gqa, dim=0)
    mu_k_rep = mu_k.repeat_interleave(gqa, dim=0)
    D_v_rep = D_v.repeat_interleave(gqa, dim=0)
    mu_v_rep = mu_v.repeat_interleave(gqa, dim=0)

    q_lat = torch.einsum("bhd,hrd->bhr", q, D_k_rep)        # [B, Hq, r_k]
    mean_off = torch.einsum("bhd,hd->bh", q, mu_k_rep) * INV_SQRT_D  # [B, Hq]

    out = torch.empty((B, Hq, HEAD_DIM), dtype=dtype, device=device)
    for b in range(B):
        vc = int(valid_c[b].item())
        total_len = vc + N_r
        q_pos = (total_len - 1) if N_r > 0 else total_len

        # Partition sealed indices [0..vc-1] into far (q_pos - j >= 1024) and near (q_pos - j < 1024)
        far_end = max(0, min(vc, q_pos - REL_EXTENT + 1))

        # Accumulate global online softmax across (C_far, C_near, R, sink)
        m_max = sink[b].to(acc_dtype)  # [Hq]
        l_sum = torch.ones((Hq,), dtype=acc_dtype, device=device)  # exp(sink - sink) = 1
        acc_zv = torch.zeros((Hq, z_v.shape[-1]), dtype=acc_dtype, device=device)
        acc_pc_mass = torch.zeros((Hq,), dtype=acc_dtype, device=device)
        acc_raw_v = torch.zeros((Hq, HEAD_DIM), dtype=acc_dtype, device=device)

        # 1. C_far: [0 .. far_end) — ZERO bias!
        if far_end > 0:
            zk_far = z_k[b, :, :far_end, :].repeat_interleave(gqa, dim=0)  # [Hq, Nfar, r_k]
            zv_far = z_v[b, :, :far_end, :].repeat_interleave(gqa, dim=0)
            s_far = (torch.einsum("hr,hnr->hn", q_lat[b], zk_far) * INV_SQRT_D + mean_off[b].unsqueeze(-1)).to(acc_dtype)
            m_new = torch.maximum(m_max, s_far.amax(dim=-1))
            alpha = torch.exp(m_max - m_new)
            w = torch.exp(s_far - m_new.unsqueeze(-1))
            l_sum = l_sum * alpha + w.sum(dim=-1)
            acc_zv = acc_zv * alpha.unsqueeze(-1) + torch.einsum("hn,hnr->hr", w, zv_far.to(acc_dtype))
            acc_pc_mass = acc_pc_mass * alpha + w.sum(dim=-1)
            acc_raw_v = acc_raw_v * alpha.unsqueeze(-1)
            m_max = m_new

        # 2. C_near: [far_end .. vc) — WITH query-conditioned bias
        if vc > far_end:
            zk_near = z_k[b, :, far_end:vc, :].repeat_interleave(gqa, dim=0)
            zv_near = z_v[b, :, far_end:vc, :].repeat_interleave(gqa, dim=0)
            dists = q_pos - torch.arange(far_end, vc, device=device)
            b_near = near_bias[b][:, dists]  # [Hq, Nnear]
            s_near = (torch.einsum("hr,hnr->hn", q_lat[b], zk_near) * INV_SQRT_D + mean_off[b].unsqueeze(-1) + b_near).to(acc_dtype)
            m_new = torch.maximum(m_max, s_near.amax(dim=-1))
            alpha = torch.exp(m_max - m_new)
            w = torch.exp(s_near - m_new.unsqueeze(-1))
            l_sum = l_sum * alpha + w.sum(dim=-1)
            acc_zv = acc_zv * alpha.unsqueeze(-1) + torch.einsum("hn,hnr->hr", w, zv_near.to(acc_dtype))
            acc_pc_mass = acc_pc_mass * alpha + w.sum(dim=-1)
            acc_raw_v = acc_raw_v * alpha.unsqueeze(-1)
            m_max = m_new

        # 3. R (raw active tokens): native dot product + bias if dist < 1024
        if N_r > 0:
            kr = k_raw[b].repeat_interleave(gqa, dim=0)
            vr = v_raw[b].repeat_interleave(gqa, dim=0)
            dists_r = q_pos - torch.arange(vc, vc + N_r, device=device)
            s_raw = (torch.einsum("hd,hnd->hn", q[b], kr) * INV_SQRT_D).to(acc_dtype)
            in_near_r = dists_r < REL_EXTENT
            if in_near_r.any():
                s_raw[:, in_near_r] = s_raw[:, in_near_r] + near_bias[b][:, dists_r[in_near_r]].to(acc_dtype)
            m_new = torch.maximum(m_max, s_raw.amax(dim=-1))
            alpha = torch.exp(m_max - m_new)
            w = torch.exp(s_raw - m_new.unsqueeze(-1))
            l_sum = l_sum * alpha + w.sum(dim=-1)
            acc_zv = acc_zv * alpha.unsqueeze(-1)
            acc_pc_mass = acc_pc_mass * alpha
            acc_raw_v = acc_raw_v * alpha.unsqueeze(-1) + torch.einsum("hn,hnd->hd", w, vr.to(acc_dtype))
            m_max = m_new

        # Final normalized output: (acc_zv / l_sum) @ D_v + (acc_pc_mass / l_sum) * mu_v + (acc_raw_v / l_sum)
        z_v_weighted = acc_zv / l_sum.unsqueeze(-1)
        pc_mass = acc_pc_mass / l_sum
        raw_v_weighted = acc_raw_v / l_sum.unsqueeze(-1)
        o_b = (
            torch.einsum("hr,hrd->hd", z_v_weighted, D_v_rep.to(acc_dtype))
            + pc_mass.unsqueeze(-1) * mu_v_rep.to(acc_dtype)
            + raw_v_weighted
        )
        out[b] = o_b.to(dtype)
    return out
