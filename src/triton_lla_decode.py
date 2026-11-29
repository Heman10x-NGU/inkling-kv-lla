"""
Fused Triton Decode Kernels for Inkling 2 Mini (Apples-to-Apples Stock BF16 vs. Absorbed LLA):

1. `triton_stock_inkling_decode`:
   Equally tuned GQA-3 (24 Q / 8 KV, d=128) stock BF16 decode kernel with exact Inkling
   1,024-distance query-conditioned relative bias (zero beyond distance 1023!) and one
   per-head zero-value attention sink logit.

2. `triton_lla_absorbed_decode`:
   Fused MLA-absorbed LLA decode kernel sharing latent KV tiles across GQA-3 query heads:
   - Supports BF16 latents (r_k, r_v in {48, 64, 80, 96, 128}) AND E4M3FN FP8 latents (r=128 + FP16 scale)
   - Exploits Inkling's exact zero-bias boundary at distance >= 1024:
       * C_far  (dist >= 1024): pure dot product (q_lat . z_K) * inv_sqrt_128 + mean_off (ZERO bias loads!)
       * C_near (dist <  1024): adds query-conditioned near_bias[dist]
       * R      (raw active):   native (q . k_raw) * inv_sqrt_128 + near_bias[dist]
   - Merges all partitions in FP32 with ONE global Inkling zero-value sink logit t_h(i)
   - Accumulates `p_c_sum` in FP32 so caller adds `+ p_c_sum * mu_V` and maps `z_v_out @ D_V`
     (zero materialization of K_hat or V_hat!).
"""
from __future__ import annotations

import math
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

HEAD_DIM = 128
INV_SQRT_D = 1.0 / math.sqrt(HEAD_DIM)
REL_EXTENT = 1024


if HAS_TRITON:
    @triton.jit
    def _stock_inkling_decode_kernel(
        Q_ptr, K_ptr, V_ptr, BIAS_ptr, SINK_ptr, OUT_ptr, SEQ_LEN_ptr,
        stride_qb, stride_qh, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_bb, stride_bh, stride_bd,
        stride_sb, stride_sh,
        stride_ob, stride_oh, stride_od,
        INV_SQRT_D: tl.constexpr,
        GQA: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM_C: tl.constexpr,
    ):
        """
        Grid: (B, Hq) — one program per (batch, query_head).
        Loops over far tokens (dist >= 1024, no bias load) then near tokens (dist < 1024, with bias).
        """
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        kv_h = pid_h // GQA

        seq_len = tl.load(SEQ_LEN_ptr + pid_b)
        q_pos = seq_len - 1
        far_end = tl.maximum(0, q_pos - 1023)

        offs_d = tl.arange(0, HEAD_DIM_C)
        q = tl.load(Q_ptr + pid_b * stride_qb + pid_h * stride_qh + offs_d * stride_qd).to(tl.float32)
        sink = tl.load(SINK_ptr + pid_b * stride_sb + pid_h * stride_sh).to(tl.float32)

        m_i = sink
        l_i = 1.0
        acc = tl.zeros([HEAD_DIM_C], dtype=tl.float32)

        k_base = K_ptr + pid_b * stride_kb + kv_h * stride_kh
        v_base = V_ptr + pid_b * stride_vb + kv_h * stride_vh
        b_base = BIAS_ptr + pid_b * stride_bb + pid_h * stride_bh

        # Region 1: Far tokens [0 .. far_end) — ZERO bias loads
        n_start = 0
        while n_start < far_end:
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < far_end
            k_tile = tl.load(
                k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                mask=mask_n[:, None], other=0.0,
            ).to(tl.float32)
            v_tile = tl.load(
                v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                mask=mask_n[:, None], other=0.0,
            ).to(tl.float32)
            scores = tl.sum(k_tile * q[None, :], axis=1) * INV_SQRT_D
            scores = tl.where(mask_n, scores, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(scores, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.where(mask_n, tl.exp(scores - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_new
            n_start += BLOCK_N

        # Region 2: Near tokens [far_end .. seq_len) — WITH query-conditioned relative bias
        n_start = far_end
        while n_start < seq_len:
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seq_len
            dists = tl.where(mask_n, q_pos - offs_n, 0)
            bias = tl.load(b_base + dists * stride_bd, mask=mask_n, other=0.0).to(tl.float32)
            k_tile = tl.load(
                k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                mask=mask_n[:, None], other=0.0,
            ).to(tl.float32)
            v_tile = tl.load(
                v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                mask=mask_n[:, None], other=0.0,
            ).to(tl.float32)
            scores = tl.sum(k_tile * q[None, :], axis=1) * INV_SQRT_D + bias
            scores = tl.where(mask_n, scores, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(scores, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.where(mask_n, tl.exp(scores - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_new
            n_start += BLOCK_N

        out = acc / l_i
        tl.store(OUT_ptr + pid_b * stride_ob + pid_h * stride_oh + offs_d * stride_od, out)


    @triton.jit
    def _lla_absorbed_decode_kernel(
        Q_RAW_ptr, Q_LAT_ptr, MEAN_OFF_ptr,
        ZK_ptr, ZV_ptr, ZK_SCALE_ptr, ZV_SCALE_ptr,
        K_RAW_ptr, V_RAW_ptr, BIAS_ptr, SINK_ptr,
        VALID_C_ptr, N_R,
        OUT_ZV_ptr, OUT_PC_ptr, OUT_RAWV_ptr,
        stride_qrb, stride_qrh, stride_qrd,
        stride_qlb, stride_qlh, stride_qlr,
        stride_mob, stride_moh,
        stride_zkb, stride_zkh, stride_zkn, stride_zkr,
        stride_zvb, stride_zvh, stride_zvn, stride_zvr,
        stride_zksb, stride_zksh, stride_zksn,
        stride_zvsb, stride_zvsh, stride_zvsn,
        stride_krb, stride_krh, stride_krn, stride_krd,
        stride_vrb, stride_vrh, stride_vrn, stride_vrd,
        stride_bb, stride_bh, stride_bd,
        stride_sb, stride_sh,
        stride_ozb, stride_ozh, stride_ozr,
        stride_opb, stride_oph,
        stride_orb, stride_orh, stride_ord,
        INV_SQRT_D: tl.constexpr,
        GQA: tl.constexpr,
        BLOCK_N: tl.constexpr,
        RK_ACTUAL: tl.constexpr,
        RK_PAD: tl.constexpr,
        RV_ACTUAL: tl.constexpr,
        RV_PAD: tl.constexpr,
        HEAD_DIM_C: tl.constexpr,
        USE_FP8_LATENTS: tl.constexpr,
    ):
        """
        Fused Absorbed LLA Decode Kernel:
          - Streams C_far (zero bias!), C_near (with bias), and R (raw active tokens) in ONE launch.
          - Supports arbitrary latent ranks (r=48, 64, 80, 96, 128) via RK_PAD/RV_PAD masking.
          - Supports BF16 latents OR per-token E4M3FN FP8 latents (fused scale multiply inside reduction!).
          - Preserves exact Inkling zero-value sink logit & returns (z_v_weighted, pc_mass, raw_v_weighted).
        """
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        kv_h = pid_h // GQA

        vc = tl.load(VALID_C_ptr + pid_b)
        total_len = vc + N_R
        q_pos = tl.where(N_R > 0, total_len - 1, total_len)
        far_end = tl.maximum(0, tl.minimum(vc, q_pos - 1023))

        offs_rk = tl.arange(0, RK_PAD)
        mask_rk = offs_rk < RK_ACTUAL
        offs_rv = tl.arange(0, RV_PAD)
        mask_rv = offs_rv < RV_ACTUAL
        offs_d = tl.arange(0, HEAD_DIM_C)

        q_lat = tl.load(Q_LAT_ptr + pid_b * stride_qlb + pid_h * stride_qlh + offs_rk * stride_qlr, mask=mask_rk, other=0.0).to(tl.float32)
        mean_off = tl.load(MEAN_OFF_ptr + pid_b * stride_mob + pid_h * stride_moh).to(tl.float32)
        sink = tl.load(SINK_ptr + pid_b * stride_sb + pid_h * stride_sh).to(tl.float32)

        m_i = sink
        l_i = 1.0
        acc_zv = tl.zeros([RV_PAD], dtype=tl.float32)
        acc_pc = 0.0
        acc_raw = tl.zeros([HEAD_DIM_C], dtype=tl.float32)

        zk_base = ZK_ptr + pid_b * stride_zkb + kv_h * stride_zkh
        zv_base = ZV_ptr + pid_b * stride_zvb + kv_h * stride_zvh
        b_base = BIAS_ptr + pid_b * stride_bb + pid_h * stride_bh

        # 1. C_far: [0 .. far_end) — ZERO bias loads
        n_start = 0
        while n_start < far_end:
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < far_end
            zk = tl.load(
                zk_base + offs_n[:, None] * stride_zkn + offs_rk[None, :] * stride_zkr,
                mask=mask_n[:, None] & mask_rk[None, :], other=0.0,
            ).to(tl.float32)
            zv = tl.load(
                zv_base + offs_n[:, None] * stride_zvn + offs_rv[None, :] * stride_zvr,
                mask=mask_n[:, None] & mask_rv[None, :], other=0.0,
            ).to(tl.float32)
            if USE_FP8_LATENTS:
                sk = tl.load(ZK_SCALE_ptr + pid_b * stride_zksb + kv_h * stride_zksh + offs_n * stride_zksn, mask=mask_n, other=1.0).to(tl.float32)
                sv = tl.load(ZV_SCALE_ptr + pid_b * stride_zvsb + kv_h * stride_zvsh + offs_n * stride_zvsn, mask=mask_n, other=1.0).to(tl.float32)
                scores = tl.sum(zk * q_lat[None, :], axis=1) * sk * INV_SQRT_D + mean_off
                scores = tl.where(mask_n, scores, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(scores, axis=0))
                alpha = tl.exp(m_i - m_new)
                p = tl.where(mask_n, tl.exp(scores - m_new), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                acc_zv = acc_zv * alpha + tl.sum((p * sv)[:, None] * zv, axis=0)
                acc_pc = acc_pc * alpha + tl.sum(p, axis=0)
                acc_raw = acc_raw * alpha
                m_i = m_new
            else:
                scores = tl.sum(zk * q_lat[None, :], axis=1) * INV_SQRT_D + mean_off
                scores = tl.where(mask_n, scores, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(scores, axis=0))
                alpha = tl.exp(m_i - m_new)
                p = tl.where(mask_n, tl.exp(scores - m_new), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                acc_zv = acc_zv * alpha + tl.sum(p[:, None] * zv, axis=0)
                acc_pc = acc_pc * alpha + tl.sum(p, axis=0)
                acc_raw = acc_raw * alpha
                m_i = m_new
            n_start += BLOCK_N

        # 2. C_near: [far_end .. vc) — WITH relative bias
        n_start = far_end
        while n_start < vc:
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < vc
            dists = tl.where(mask_n, q_pos - offs_n, 0)
            bias = tl.load(b_base + dists * stride_bd, mask=mask_n, other=0.0).to(tl.float32)
            zk = tl.load(
                zk_base + offs_n[:, None] * stride_zkn + offs_rk[None, :] * stride_zkr,
                mask=mask_n[:, None] & mask_rk[None, :], other=0.0,
            ).to(tl.float32)
            zv = tl.load(
                zv_base + offs_n[:, None] * stride_zvn + offs_rv[None, :] * stride_zvr,
                mask=mask_n[:, None] & mask_rv[None, :], other=0.0,
            ).to(tl.float32)
            if USE_FP8_LATENTS:
                sk = tl.load(ZK_SCALE_ptr + pid_b * stride_zksb + kv_h * stride_zksh + offs_n * stride_zksn, mask=mask_n, other=1.0).to(tl.float32)
                sv = tl.load(ZV_SCALE_ptr + pid_b * stride_zvsb + kv_h * stride_zvsh + offs_n * stride_zvsn, mask=mask_n, other=1.0).to(tl.float32)
                scores = tl.sum(zk * q_lat[None, :], axis=1) * sk * INV_SQRT_D + mean_off + bias
                scores = tl.where(mask_n, scores, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(scores, axis=0))
                alpha = tl.exp(m_i - m_new)
                p = tl.where(mask_n, tl.exp(scores - m_new), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                acc_zv = acc_zv * alpha + tl.sum((p * sv)[:, None] * zv, axis=0)
                acc_pc = acc_pc * alpha + tl.sum(p, axis=0)
                acc_raw = acc_raw * alpha
                m_i = m_new
            else:
                scores = tl.sum(zk * q_lat[None, :], axis=1) * INV_SQRT_D + mean_off + bias
                scores = tl.where(mask_n, scores, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(scores, axis=0))
                alpha = tl.exp(m_i - m_new)
                p = tl.where(mask_n, tl.exp(scores - m_new), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                acc_zv = acc_zv * alpha + tl.sum(p[:, None] * zv, axis=0)
                acc_pc = acc_pc * alpha + tl.sum(p, axis=0)
                acc_raw = acc_raw * alpha
                m_i = m_new
            n_start += BLOCK_N

        # 3. R: raw active tokens [0 .. N_R)
        if N_R > 0:
            q_raw = tl.load(Q_RAW_ptr + pid_b * stride_qrb + pid_h * stride_qrh + offs_d * stride_qrd).to(tl.float32)
            kr_base = K_RAW_ptr + pid_b * stride_krb + kv_h * stride_krh
            vr_base = V_RAW_ptr + pid_b * stride_vrb + kv_h * stride_vrh
            n_start = 0
            while n_start < N_R:
                offs_n = n_start + tl.arange(0, BLOCK_N)
                mask_n = offs_n < N_R
                dists = tl.where(mask_n, q_pos - (vc + offs_n), 0)
                in_near = mask_n & (dists < 1024)
                bias = tl.load(b_base + tl.where(in_near, dists, 0) * stride_bd, mask=in_near, other=0.0).to(tl.float32)
                kr = tl.load(
                    kr_base + offs_n[:, None] * stride_krn + offs_d[None, :] * stride_krd,
                    mask=mask_n[:, None], other=0.0,
                ).to(tl.float32)
                vr = tl.load(
                    vr_base + offs_n[:, None] * stride_vrn + offs_d[None, :] * stride_vrd,
                    mask=mask_n[:, None], other=0.0,
                ).to(tl.float32)
                scores = tl.sum(kr * q_raw[None, :], axis=1) * INV_SQRT_D + bias
                scores = tl.where(mask_n, scores, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(scores, axis=0))
                alpha = tl.exp(m_i - m_new)
                p = tl.where(mask_n, tl.exp(scores - m_new), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                acc_zv = acc_zv * alpha
                acc_pc = acc_pc * alpha
                acc_raw = acc_raw * alpha + tl.sum(p[:, None] * vr, axis=0)
                m_i = m_new
                n_start += BLOCK_N

        inv_l = 1.0 / l_i
        tl.store(OUT_ZV_ptr + pid_b * stride_ozb + pid_h * stride_ozh + offs_rv * stride_ozr, acc_zv * inv_l, mask=mask_rv)
        tl.store(OUT_PC_ptr + pid_b * stride_opb + pid_h * stride_oph, acc_pc * inv_l)
        tl.store(OUT_RAWV_ptr + pid_b * stride_orb + pid_h * stride_orh + offs_d * stride_ord, acc_raw * inv_l)


def _next_pow2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def triton_stock_inkling_decode(
    q: torch.Tensor,          # [B, 24, 128]
    k: torch.Tensor,          # [B, 8, S, 128]
    v: torch.Tensor,          # [B, 8, S, 128]
    near_bias: torch.Tensor,  # [B, 24, 1024]
    sink: torch.Tensor,       # [B, 24]
    seq_lens: Optional[torch.Tensor] = None,
    block_n: int = 64,
) -> torch.Tensor:
    assert HAS_TRITON, "Triton required"
    B, Hq, D = q.shape
    Hkv = k.shape[1]
    S = k.shape[2]
    assert D == HEAD_DIM
    if seq_lens is None:
        seq_lens = torch.full((B,), S, dtype=torch.int32, device=q.device)
    else:
        seq_lens = seq_lens.to(dtype=torch.int32, device=q.device)
    out = torch.empty((B, Hq, D), dtype=torch.float32, device=q.device)
    _stock_inkling_decode_kernel[(B, Hq)](
        q, k, v, near_bias, sink, out, seq_lens,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        near_bias.stride(0), near_bias.stride(1), near_bias.stride(2),
        sink.stride(0), sink.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        INV_SQRT_D=INV_SQRT_D, GQA=Hq // Hkv, BLOCK_N=block_n, HEAD_DIM_C=HEAD_DIM,
    )
    return out.to(q.dtype)


def triton_lla_absorbed_decode(
    q: torch.Tensor,          # [B, 24, 128]
    z_k: torch.Tensor,        # [B, 8, N_c, r_k] (BF16 or float8_e4m3fn)
    z_v: torch.Tensor,        # [B, 8, N_c, r_v] (BF16 or float8_e4m3fn)
    D_k: torch.Tensor,        # [8, r_k, 128]
    mu_k: torch.Tensor,       # [8, 128]
    D_v: torch.Tensor,        # [8, r_v, 128]
    mu_v: torch.Tensor,       # [8, 128]
    k_raw: torch.Tensor,      # [B, 8, N_r, 128]
    v_raw: torch.Tensor,      # [B, 8, N_r, 128]
    near_bias: torch.Tensor,  # [B, 24, 1024]
    sink: torch.Tensor,       # [B, 24]
    valid_c: Optional[torch.Tensor] = None,
    zk_scale: Optional[torch.Tensor] = None,  # [B, 8, N_c] FP16/FP32 if FP8
    zv_scale: Optional[torch.Tensor] = None,  # [B, 8, N_c] FP16/FP32 if FP8
    block_n: int = 64,
) -> torch.Tensor:
    assert HAS_TRITON, "Triton required"
    B, Hq, D = q.shape
    Hkv = z_k.shape[1]
    gqa = Hq // Hkv
    N_c = z_k.shape[2]
    r_k = z_k.shape[3]
    r_v = z_v.shape[3]
    N_r = k_raw.shape[2]
    use_fp8 = zk_scale is not None

    if valid_c is None:
        valid_c = torch.full((B,), N_c, dtype=torch.int32, device=q.device)
    else:
        valid_c = valid_c.to(dtype=torch.int32, device=q.device)

    # Absorb D_k and mu_k into Q (FP32 for exact affine offset)
    D_k_rep = D_k.repeat_interleave(gqa, dim=0).to(torch.float32)
    mu_k_rep = mu_k.repeat_interleave(gqa, dim=0).to(torch.float32)
    qf = q.to(torch.float32)
    q_lat = torch.einsum("bhd,hrd->bhr", qf, D_k_rep).contiguous()
    mean_off = (torch.einsum("bhd,hd->bh", qf, mu_k_rep) * INV_SQRT_D).contiguous()

    out_zv = torch.empty((B, Hq, r_v), dtype=torch.float32, device=q.device)
    out_pc = torch.empty((B, Hq), dtype=torch.float32, device=q.device)
    out_rawv = torch.empty((B, Hq, D), dtype=torch.float32, device=q.device)

    dummy_scale = torch.empty((1, 1, 1), dtype=torch.float16, device=q.device)
    zks = zk_scale if use_fp8 else dummy_scale
    zvs = zv_scale if use_fp8 else dummy_scale

    _lla_absorbed_decode_kernel[(B, Hq)](
        q, q_lat, mean_off,
        z_k, z_v, zks, zvs,
        k_raw, v_raw, near_bias, sink,
        valid_c, N_r,
        out_zv, out_pc, out_rawv,
        q.stride(0), q.stride(1), q.stride(2),
        q_lat.stride(0), q_lat.stride(1), q_lat.stride(2),
        mean_off.stride(0), mean_off.stride(1),
        z_k.stride(0), z_k.stride(1), z_k.stride(2), z_k.stride(3),
        z_v.stride(0), z_v.stride(1), z_v.stride(2), z_v.stride(3),
        zks.stride(0), zks.stride(1), zks.stride(2),
        zvs.stride(0), zvs.stride(1), zvs.stride(2),
        k_raw.stride(0), k_raw.stride(1), k_raw.stride(2), k_raw.stride(3),
        v_raw.stride(0), v_raw.stride(1), v_raw.stride(2), v_raw.stride(3),
        near_bias.stride(0), near_bias.stride(1), near_bias.stride(2),
        sink.stride(0), sink.stride(1),
        out_zv.stride(0), out_zv.stride(1), out_zv.stride(2),
        out_pc.stride(0), out_pc.stride(1),
        out_rawv.stride(0), out_rawv.stride(1), out_rawv.stride(2),
        INV_SQRT_D=INV_SQRT_D, GQA=gqa, BLOCK_N=block_n,
        RK_ACTUAL=r_k, RK_PAD=_next_pow2(r_k),
        RV_ACTUAL=r_v, RV_PAD=_next_pow2(r_v),
        HEAD_DIM_C=HEAD_DIM, USE_FP8_LATENTS=use_fp8,
    )

    D_v_rep = D_v.repeat_interleave(gqa, dim=0).to(torch.float32)
    mu_v_rep = mu_v.repeat_interleave(gqa, dim=0).to(torch.float32)
    out = torch.einsum("bhr,hrd->bhd", out_zv, D_v_rep) + out_pc.unsqueeze(-1) * mu_v_rep.unsqueeze(0) + out_rawv
    return out.to(q.dtype)
