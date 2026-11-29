"""
Unified Cross-Loop KV Codec & Quantization Library for Inkling 2 Mini.

Supports:
  - Per-head LLA-1D (ordinary SVD & query-weighted KQ-SVD), including unequal (r_k, r_v) splits
  - Joint Loop x Head LLA-2D (ordinary SVD & fast block-diagonal Cholesky KQ-LLA-2D)
  - Fair low-bit KV baselines:
      * E4M3FN FP8 (per-token per-head FP16 scale = amax / 448.0, saturating, all-zero safe)
      * Asymmetric UINT4 per-group (group_size=64 or 128, FP16 scale + uint8 zero-point, zero-inclusive)
  - Stacked quantized latents: LLA-1D r=128 + E4M3FN (12.0625 KiB/tok), LLA-1D r=128 + UINT4 (10.0938 KiB/tok)
  - Equal-byte controls: independent per-pass PCA, final-pass reuse
  - ONE unified sealing dispatcher for both prefix sealing and online single-token sealing
    (raises ValueError on any unknown mode; zero silent fallbacks).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch

TARGET_GROUPS: Dict[int, List[int]] = {
    11: [11, 29, 41],
    17: [17, 35, 47],
}
TARGET_SLOTS: List[int] = [11, 29, 41, 17, 35, 47]
ALL_FULL_SLOTS: List[int] = [5, 11, 17, 29, 35, 41, 47, 23]


# ---------------------------------------------------------------------------
# Fair Low-Bit Quantizers (Exact Byte Accounting)
# ---------------------------------------------------------------------------
def quant_dequant_e4m3fn(x: torch.Tensor) -> torch.Tensor:
    """
    Simulated E4M3FN per-vector quantization with 1 FP16 scale per last-dim vector:
      scale = amax / 448.0 (stored FP16; 0 -> 1.0 safe), saturating clamp to [-448, 448].
    Exact storage for a 128-vector: 128 * 1B + 2B (FP16 scale) = 130 bytes (1.97x vs 256B BF16).
    """
    orig_dtype = x.dtype
    xf = x.to(torch.float32)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    # All-zero safe scale, quantized to FP16 to match stored metadata precision
    scale_f32 = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax))
    scale = scale_f32.to(torch.float16).to(torch.float32).clamp(min=1e-7)
    scaled = (xf / scale).clamp(-448.0, 448.0)
    if hasattr(torch, "float8_e4m3fn"):
        q = scaled.to(torch.float8_e4m3fn).to(torch.float32)
    else:
        # Pure-PyTorch E4M3FN fallback if CPU build lacks float8_e4m3fn
        q = torch.round(scaled * 8.0) / 8.0
    out = torch.where(amax > 0, q * scale, torch.zeros_like(xf))
    return out.to(orig_dtype)


def quant_dequant_uint4(x: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """
    Asymmetric UINT4 per-group quantization:
      - Zero-inclusive calibrated [min, max] per group
      - Stored metadata per group: 1 FP16 scale (2B) + 1 uint8 zero-point (1B) = 3B
      - Codes in [0, 15] (4 bits each)
      - Exact storage per 128-vector:
          group_size=128 -> 64B + 3B = 67 bytes (3.82x vs 256B BF16)
          group_size=64  -> 64B + 6B = 70 bytes (3.66x vs 256B BF16)
    """
    orig_dtype = x.dtype
    orig_shape = x.shape
    D = orig_shape[-1]
    assert D % group_size == 0, f"Last dim {D} not divisible by group_size {group_size}"
    xf = x.to(torch.float32).reshape(*orig_shape[:-1], D // group_size, group_size)
    gmin = torch.minimum(xf.amin(dim=-1, keepdim=True), torch.zeros_like(xf[..., :1]))
    gmax = torch.maximum(xf.amax(dim=-1, keepdim=True), torch.zeros_like(xf[..., :1]))
    span = gmax - gmin
    is_const = span <= 1e-8
    scale = torch.where(is_const, torch.ones_like(span), span / 15.0)
    scale = scale.to(torch.float16).to(torch.float32).clamp(min=1e-7)
    zp = torch.round(-gmin / scale).clamp(0.0, 15.0)  # stored as uint8 in [0..15]
    codes = torch.round(xf / scale + zp).clamp(0.0, 15.0)
    deq = torch.where(is_const, gmin.expand_as(xf), (codes - zp) * scale)
    return deq.reshape(orig_shape).to(orig_dtype)


# ---------------------------------------------------------------------------
# Exact SVD, Per-Head KQ-SVD, and Fast Block-Diagonal Cholesky KQ-LLA-2D
# ---------------------------------------------------------------------------
def fit_svd_from_moments(count: int, sum_x: torch.Tensor, xtx: torch.Tensor, rank: int) -> dict:
    mu = (sum_x / count).to(torch.float64)
    C = (xtx.to(torch.float64) / count) - torch.outer(mu, mu)
    C = 0.5 * (C + C.T)
    evals, evecs = torch.linalg.eigh(C)
    idx = torch.argsort(evals, descending=True)
    evals = torch.clamp(evals[idx], min=0.0)
    Ur = evecs[:, idx[:rank]]
    return {
        "mu": mu.to(torch.float32),
        "E": Ur.to(torch.float32).contiguous(),
        "D": Ur.T.to(torch.float32).contiguous(),
        "evals": evals.to(torch.float32),
        "total_var": float(evals.sum().item()),
    }


def fit_block_kq_svd_from_moments(
    count: int,
    sum_x: torch.Tensor,
    xtx: torch.Tensor,
    M_blocks: List[torch.Tensor],
    rank: int,
    ridge_frac: float = 1e-4,
) -> dict:
    """
    Fast Block-Diagonal Query-Weighted SVD (works for BOTH 3-block KQ-LLA-1D [384]
    AND 24-block KQ-LLA-2D [3072]!).
    Each block b has size d (128), with M_b = E[q_b q_b^T]/d + lambda_b I = L_b L_b^T.
    Applies L_b blockwise to C (avoiding dense 3072x3072 Cholesky!) and solves block triangular L_b^{-T}.
    """
    mu = (sum_x / count).to(torch.float64)
    C = (xtx.to(torch.float64) / count) - torch.outer(mu, mu)
    C = 0.5 * (C + C.T)

    n_blocks = len(M_blocks)
    d = M_blocks[0].shape[0]
    D_tot = n_blocks * d
    assert mu.shape[0] == D_tot, f"Expected dim {D_tot}, got {mu.shape[0]}"

    L_blocks: List[torch.Tensor] = []
    conds: List[float] = []
    for Mp in M_blocks:
        Mp64 = Mp.to(torch.float64)
        Mp64 = 0.5 * (Mp64 + Mp64.T)
        lam = ridge_frac * max(float(torch.trace(Mp64).item()) / d, 1e-6)
        Mb = Mp64 + lam * torch.eye(d, dtype=torch.float64)
        Lb = torch.linalg.cholesky(Mb)
        L_blocks.append(Lb)
        ev = torch.linalg.eigvalsh(Mb)
        conds.append(float((ev[-1] / ev[0].clamp(min=1e-12)).item()))

    # Compute Cw = L^T C L blockwise: C_view is [n_blocks, d, n_blocks, d]
    # L_stack: [n_blocks, d, d]
    L_stack = torch.stack(L_blocks, dim=0)  # [B, d, d]
    C_blk = C.view(n_blocks, d, n_blocks, d)
    # Multiply left by L_a^T (dim 1) and right by L_b (dim 3)
    Cw_blk = torch.einsum("aji,ajbk,bkl->aibl", L_stack, C_blk, L_stack)
    Cw = Cw_blk.reshape(D_tot, D_tot)
    Cw = 0.5 * (Cw + Cw.T)

    evals, evecs = torch.linalg.eigh(Cw)
    idx = torch.argsort(evals, descending=True)
    evals = torch.clamp(evals[idx], min=0.0)
    Ur = evecs[:, idx[:rank]]  # [D_tot, r]

    # Encode E = L @ Ur (blockwise); Decode D^T = L^{-T} @ Ur (blockwise triangular solve)
    Ur_blk = Ur.view(n_blocks, d, rank)
    E_blk = torch.einsum("bij,bjr->bir", L_stack, Ur_blk)
    D_T_blk = torch.empty_like(Ur_blk)
    for b in range(n_blocks):
        D_T_blk[b] = torch.linalg.solve_triangular(L_blocks[b].T, Ur_blk[b], upper=True)

    E = E_blk.reshape(D_tot, rank)
    D_mat = D_T_blk.reshape(D_tot, rank).T  # [r, D_tot]

    return {
        "mu": mu.to(torch.float32),
        "E": E.to(torch.float32).contiguous(),
        "D": D_mat.to(torch.float32).contiguous(),
        "evals": evals.to(torch.float32),
        "total_var": float(evals.sum().item()),
        "max_block_cond": max(conds),
    }


def trunc_codec(c: dict, rank: int) -> dict:
    return {
        "mu": c["mu"],
        "E": c["E"][:, :rank].contiguous(),
        "D": c["D"][:rank, :].contiguous(),
    }


def apply_affine_codec(x: torch.Tensor, codec: dict, latent_quant: Optional[str] = None) -> torch.Tensor:
    """
    Encode x -> z = (x - mu) @ E, optionally quantize latent z (e4m3fn / uint4_g128 / uint4_g64),
    then decode xhat = mu + z_q @ D.
    """
    mu = codec["mu"].to(x.device)
    E = codec["E"].to(x.device)
    D = codec["D"].to(x.device)
    z = (x - mu) @ E
    if latent_quant == "e4m3fn":
        z = quant_dequant_e4m3fn(z)
    elif latent_quant == "uint4_g128":
        z = quant_dequant_uint4(z, group_size=min(128, z.shape[-1]))
    elif latent_quant == "uint4_g64":
        z = quant_dequant_uint4(z, group_size=min(64, z.shape[-1]))
    elif latent_quant is not None:
        raise ValueError(f"Unknown latent_quant: {latent_quant}")
    return mu + z @ D


# ---------------------------------------------------------------------------
# Unified Cache Access & Registry-Checked Sealing (Prefix + Online Single Token)
# ---------------------------------------------------------------------------
def get_cache_kv(cache, slot: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if hasattr(cache, "layers") and slot < len(cache.layers):
        layer = cache.layers[slot]
        if hasattr(layer, "keys") and hasattr(layer, "values"):
            return layer.keys, layer.values
        if hasattr(layer, "key_cache") and hasattr(layer, "value_cache"):
            return layer.key_cache, layer.value_cache
    if hasattr(cache, "key_cache") and slot < len(cache.key_cache):
        return cache.key_cache[slot], cache.value_cache[slot]
    raise RuntimeError(f"Unsupported cache structure: {type(cache)}")


def set_cache_kv(cache, slot: int, k: torch.Tensor, v: torch.Tensor) -> None:
    if hasattr(cache, "layers") and slot < len(cache.layers):
        layer = cache.layers[slot]
        if hasattr(layer, "keys") and hasattr(layer, "values"):
            layer.keys = k
            layer.values = v
            return
        if hasattr(layer, "key_cache") and hasattr(layer, "value_cache"):
            layer.key_cache = k
            layer.value_cache = v
            return
    if hasattr(cache, "key_cache") and slot < len(cache.key_cache):
        cache.key_cache[slot] = k
        cache.value_cache[slot] = v
        return
    raise RuntimeError(f"Cannot set cache kv for {type(cache)}")


def seal_cache_slice(
    cache,
    spec: dict,
    codecs_bank: dict,
    start: int,
    end: int,
    clone_tensors: bool = False,
) -> None:
    """
    Unified sealer for BOTH prefix ranges [0:P], chunk ranges [s:e], and single online tokens [pos:pos+1].
    `spec` is an explicit dict with required key `kind`:
      - {"kind": "stock"} / {"kind": "identity"}
      - {"kind": "final_pass_reuse"}
      - {"kind": "raw_fp8_all8"} / {"kind": "raw_fp8_6slot"}
      - {"kind": "raw_uint4_6slot", "group_size": 128}
      - {"kind": "indep_pass_pca", "codec_key": "..."}
      - {"kind": "lla_1d", "codec_key": "...", "latent_quant": None | "e4m3fn" | "uint4_g128"}
      - {"kind": "lla_2d", "codec_key": "...", "latent_quant": None | "e4m3fn"}
    Raises ValueError on any unknown kind or missing codec_key (zero silent fallbacks!).
    """
    VALID_KINDS = {
        "stock", "identity", "final_pass_reuse",
        "raw_fp8_all8", "raw_fp8_6slot", "raw_uint4_6slot",
        "indep_pass_pca", "lla_1d", "lla_2d",
    }
    kind = spec["kind"]
    if kind not in VALID_KINDS:
        raise ValueError(f"Unsupported sealing kind: {kind!r}")
    if kind in ("stock", "identity"):
        return

    if kind == "raw_fp8_all8":
        for s in ALL_FULL_SLOTS:
            k, v = get_cache_kv(cache, s)
            kn = k.clone() if clone_tensors else k
            vn = v.clone() if clone_tensors else v
            kn[:, :, start:end, :] = quant_dequant_e4m3fn(kn[:, :, start:end, :])
            vn[:, :, start:end, :] = quant_dequant_e4m3fn(vn[:, :, start:end, :])
            if clone_tensors:
                set_cache_kv(cache, s, kn, vn)
        return

    if kind == "raw_fp8_6slot":
        for s in TARGET_SLOTS:
            k, v = get_cache_kv(cache, s)
            kn = k.clone() if clone_tensors else k
            vn = v.clone() if clone_tensors else v
            kn[:, :, start:end, :] = quant_dequant_e4m3fn(kn[:, :, start:end, :])
            vn[:, :, start:end, :] = quant_dequant_e4m3fn(vn[:, :, start:end, :])
            if clone_tensors:
                set_cache_kv(cache, s, kn, vn)
        return

    if kind == "raw_uint4_6slot":
        gs = spec.get("group_size", 128)
        for s in TARGET_SLOTS:
            k, v = get_cache_kv(cache, s)
            kn = k.clone() if clone_tensors else k
            vn = v.clone() if clone_tensors else v
            kn[:, :, start:end, :] = quant_dequant_uint4(kn[:, :, start:end, :], group_size=gs)
            vn[:, :, start:end, :] = quant_dequant_uint4(vn[:, :, start:end, :], group_size=gs)
            if clone_tensors:
                set_cache_kv(cache, s, kn, vn)
        return

    T = end - start
    if T <= 0:
        return

    for phys, slots in TARGET_GROUPS.items():
        ks_orig = [get_cache_kv(cache, s)[0] for s in slots]
        vs_orig = [get_cache_kv(cache, s)[1] for s in slots]
        dtype = ks_orig[0].dtype

        if kind == "final_pass_reuse":
            k3 = ks_orig[2][:, :, start:end, :]
            v3 = vs_orig[2][:, :, start:end, :]
            for idx_s, s in enumerate(slots[:2]):
                kn = ks_orig[idx_s].clone() if clone_tensors else ks_orig[idx_s]
                vn = vs_orig[idx_s].clone() if clone_tensors else vs_orig[idx_s]
                kn[:, :, start:end, :] = k3
                vn[:, :, start:end, :] = v3
                if clone_tensors:
                    set_cache_kv(cache, s, kn, vn)
            continue

        ks_sl = [k[0, :, start:end, :].to(torch.float32) for k in ks_orig]  # [8, T, 128]
        vs_sl = [v[0, :, start:end, :].to(torch.float32) for v in vs_orig]
        rec_k = [k.clone() for k in ks_sl]
        rec_v = [v.clone() for v in vs_sl]

        if kind == "lla_1d":
            ckey = spec["codec_key"]
            lq = spec.get("latent_quant", None)
            if ckey not in codecs_bank:
                raise ValueError(f"Missing codec_key {ckey!r} in codecs_bank")
            ck_l = codecs_bank[ckey][phys]["k"]
            cv_l = codecs_bank[ckey][phys]["v"]
            for h in range(8):
                Xk = torch.cat([ks_sl[0][h], ks_sl[1][h], ks_sl[2][h]], dim=-1)  # [T, 384]
                Xv = torch.cat([vs_sl[0][h], vs_sl[1][h], vs_sl[2][h]], dim=-1)
                Xkh = apply_affine_codec(Xk, ck_l[h], latent_quant=lq)
                Xvh = apply_affine_codec(Xv, cv_l[h], latent_quant=lq)
                for p in range(3):
                    rec_k[p][h] = Xkh[:, p * 128:(p + 1) * 128]
                    rec_v[p][h] = Xvh[:, p * 128:(p + 1) * 128]

        elif kind == "lla_2d":
            ckey = spec["codec_key"]
            lq = spec.get("latent_quant", None)
            if ckey not in codecs_bank:
                raise ValueError(f"Missing codec_key {ckey!r} in codecs_bank")
            Xk = torch.cat([k.permute(1, 0, 2).reshape(T, 1024) for k in ks_sl], dim=-1)  # [T, 3072]
            Xv = torch.cat([v.permute(1, 0, 2).reshape(T, 1024) for v in vs_sl], dim=-1)
            Xkh = apply_affine_codec(Xk, codecs_bank[ckey][phys]["k"], latent_quant=lq)
            Xvh = apply_affine_codec(Xv, codecs_bank[ckey][phys]["v"], latent_quant=lq)
            for p in range(3):
                rec_k[p] = Xkh[:, p * 1024:(p + 1) * 1024].reshape(T, 8, 128).permute(1, 0, 2)
                rec_v[p] = Xvh[:, p * 1024:(p + 1) * 1024].reshape(T, 8, 128).permute(1, 0, 2)

        elif kind == "indep_pass_pca":
            ckey = spec["codec_key"]
            if ckey not in codecs_bank:
                raise ValueError(f"Missing codec_key {ckey!r} in codecs_bank")
            ck_l = codecs_bank[ckey][phys]["k"]
            cv_l = codecs_bank[ckey][phys]["v"]
            for h in range(8):
                for p in range(3):
                    rec_k[p][h] = apply_affine_codec(ks_sl[p][h], ck_l[h][p])
                    rec_v[p][h] = apply_affine_codec(vs_sl[p][h], cv_l[h][p])
        else:
            raise ValueError(f"Unsupported sealing kind: {kind!r}")

        for p, s in enumerate(slots):
            kn = ks_orig[p].clone() if clone_tensors else ks_orig[p]
            vn = vs_orig[p].clone() if clone_tensors else vs_orig[p]
            kn[0, :, start:end, :] = rec_k[p].to(device=kn.device, dtype=dtype)
            vn[0, :, start:end, :] = rec_v[p].to(device=vn.device, dtype=dtype)
            if clone_tensors:
                set_cache_kv(cache, s, kn, vn)
