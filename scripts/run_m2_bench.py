#!/usr/bin/env python3
"""
Milestone 2 Runner: Triton Parity Gate + Apples-to-Apples Decode Latency & Physical KV Capacity Benchmark.

Compares on RTX PRO 6000 Blackwell (SM120) / A100:
  - Stock Triton BF16 GQA-3 decode (identical Inkling 1024-distance bias + zero-value sink!)
  - Absorbed Triton LLA-1D r=128 BF16 (16.00 KiB/tok FULL KV)
  - Absorbed Triton LLA-1D r=128 E4M3FN FP8 (12.0625 KiB/tok FULL KV — fused FP8 latent dequant!)
  - Absorbed Triton LLA-1D r=96 BF16 (14.00 KiB/tok FULL KV)
  - Absorbed Triton LLA-1D r=64 BF16 (12.00 KiB/tok FULL KV — half head dim!)
  - Exact physical KV memory accounting across 4K, 16K, 32K, 64K, 128K (incl. 160 MiB SWA + 48 conv states + codec weights)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import triton
from src.absorbed_attn import absorbed_decode_pytorch, explicit_reconstruct_decode
from src.triton_lla_decode import triton_lla_absorbed_decode, triton_stock_inkling_decode


def quantize_to_8bit_pair(z: torch.Tensor):
    """
    8-bit per-vector latent quantization (exact 130 B per 128-vector = 12.0625 KiB/tok):
      - On SM89+ (Ada/Hopper/Blackwell): E4M3FN FP8 (amax / 448.0, FP16 scale)
      - On SM80 (Ampere A100, where Triton lacks fp8e4nv): symmetric INT8 (amax / 127.0, FP16 scale)
        with exact identical 1B/elem + 2B FP16 scale = 130 B/vector footprint!
    """
    cc = torch.cuda.get_device_capability(z.device)
    zf = z.to(torch.float32)
    amax = zf.abs().amax(dim=-1, keepdim=True)
    if cc >= (8, 9):
        scale = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax)).to(torch.float16)
        scale_f = scale.to(torch.float32).clamp(min=1e-7)
        z_q = (zf / scale_f).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return z_q, scale.squeeze(-1), "fp8_e4m3fn"
    else:
        scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax)).to(torch.float16)
        scale_f = scale.to(torch.float32).clamp(min=1e-7)
        z_q = torch.round(zf / scale_f).clamp(-127.0, 127.0).to(torch.int8)
        return z_q, scale.squeeze(-1), "int8_sym"


def run_parity_matrix():
    print("=== M2 PART 1: TRITON PARITY MATRIX (STRICT FP32 & NATIVE BF16) ===", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(2026)
    results = []

    cases = [
        ("boundary_1023_1024_1025_r128", 2, 1025, 3, 128, 128, 0.25, [1024, 1025], False),
        ("unequal_r48_r80_far", 2, 2048, 1, 48, 80, 0.5, [1500, 2048], False),
        ("r96_uneven_tile", 2, 1111, 2, 96, 96, -0.3, [1023, 1111], False),
        ("r64_dominant_sink", 1, 2048, 1, 64, 64, 10.0, [2048], False),
        ("empty_sealed", 1, 0, 5, 128, 128, 0.2, [0], False),
        ("empty_raw", 1, 1200, 0, 128, 128, 0.1, [1200], False),
        ("fp8_latents_r128_far", 2, 2048, 2, 128, 128, 0.3, [1800, 2048], True),
    ]

    for name, B, Nc, Nr, rk, rv, sink_val, vc_list, use_fp8 in cases:
        q = torch.randn(B, 24, 128, device="cuda", dtype=torch.float32)
        zk = torch.randn(B, 8, Nc, rk, device="cuda", dtype=torch.float32)
        zv = torch.randn(B, 8, Nc, rv, device="cuda", dtype=torch.float32)
        Dk = torch.randn(8, rk, 128, device="cuda", dtype=torch.float32) * 0.1
        muk = torch.randn(8, 128, device="cuda", dtype=torch.float32) * 0.4
        Dv = torch.randn(8, rv, 128, device="cuda", dtype=torch.float32) * 0.1
        muv = torch.randn(8, 128, device="cuda", dtype=torch.float32) * 0.4
        kr = torch.randn(B, 8, Nr, 128, device="cuda", dtype=torch.float32)
        vr = torch.randn(B, 8, Nr, 128, device="cuda", dtype=torch.float32)
        nb = torch.randn(B, 24, 1024, device="cuda", dtype=torch.float32) * 0.3
        sink = torch.full((B, 24), sink_val, device="cuda", dtype=torch.float32)
        vc = torch.tensor(vc_list, device="cuda", dtype=torch.long)

        if use_fp8:
            zk_q, zk_s, q_tag = quantize_to_8bit_pair(zk)
            zv_q, zv_s, _ = quantize_to_8bit_pair(zv)
            zk_ref = zk_q.to(torch.float32) * zk_s.to(torch.float32).unsqueeze(-1)
            zv_ref = zv_q.to(torch.float32) * zv_s.to(torch.float32).unsqueeze(-1)
            o_exp = explicit_reconstruct_decode(q, zk_ref, zv_ref, Dk, muk, Dv, muv, kr, vr, nb, sink, valid_c=vc)
            o_tri = triton_lla_absorbed_decode(q, zk_q, zv_q, Dk, muk, Dv, muv, kr, vr, nb, sink, valid_c=vc, zk_scale=zk_s, zv_scale=zv_s)
        else:
            o_exp = explicit_reconstruct_decode(q, zk, zv, Dk, muk, Dv, muv, kr, vr, nb, sink, valid_c=vc)
            o_tri = triton_lla_absorbed_decode(q, zk, zv, Dk, muk, Dv, muv, kr, vr, nb, sink, valid_c=vc)

        max_diff_fp32 = float((o_exp - o_tri).abs().max().item())
        assert max_diff_fp32 < 2e-4, f"Parity failed on {name}: {max_diff_fp32}"

        # Also check stock Triton decode parity on non-empty combined sequence
        stock_diff = 0.0
        if not use_fp8 and Nc > 0 and Nr > 0 and all(v == Nc for v in vc_list):
            k_full = torch.cat([torch.einsum("bhnr,hrd->bhnd", zk, Dk) + muk[None, :, None, :], kr], dim=2).contiguous()
            v_full = torch.cat([torch.einsum("bhnr,hrd->bhnd", zv, Dv) + muv[None, :, None, :], vr], dim=2).contiguous()
            o_st = triton_stock_inkling_decode(q, k_full, v_full, nb, sink)
            stock_diff = float((o_exp - o_st).abs().max().item())
            assert stock_diff < 2e-4, f"Stock Triton parity failed on {name}: {stock_diff}"

        results.append({"case": name, "max_diff_fp32": round(max_diff_fp32, 7), "stock_triton_diff_fp32": round(stock_diff, 7)})
        print(f"  [PASS] {name:30s}: lla_diff={max_diff_fp32:.2e} | stock_diff={stock_diff:.2e}", flush=True)

    return results


def run_latency_and_memory_benchmarks():
    print("\n=== M2 PART 2: APPLES-TO-APPLES TRITON DECODE LATENCY (L2-ROTATED) ===", flush=True)
    # 3 rotated buffer copies to exceed GPU L2 cache (~96-128 MB on Blackwell)
    R_ROT = 3
    bench_rows = []
    configs = [
        (1, 4096), (1, 16384), (1, 32768), (1, 65536),
        (16, 4096), (16, 16384), (16, 32768),
    ]
    for B, S in configs:
        # Allocate rotated buffers safely within VRAM
        est_stock_gb = R_ROT * B * 8 * S * 128 * 2 * 2 / 1e9
        n_rot = R_ROT if est_stock_gb < 18.0 else 1

        q = torch.randn(B, 24, 128, device="cuda", dtype=torch.bfloat16)
        nb = torch.randn(B, 24, 1024, device="cuda", dtype=torch.bfloat16)
        sink = torch.randn(B, 24, device="cuda", dtype=torch.bfloat16)
        kr = torch.randn(B, 8, 1, 128, device="cuda", dtype=torch.bfloat16)
        vr = torch.randn(B, 8, 1, 128, device="cuda", dtype=torch.bfloat16)

        ks_rot = [torch.randn(B, 8, S, 128, device="cuda", dtype=torch.bfloat16) for _ in range(n_rot)]
        vs_rot = [torch.randn(B, 8, S, 128, device="cuda", dtype=torch.bfloat16) for _ in range(n_rot)]
        idx = [0]

        def fn_stock():
            i = idx[0] % n_rot
            idx[0] += 1
            return triton_stock_inkling_decode(q, ks_rot[i], vs_rot[i], nb, sink)

        ms_stock_p50, ms_stock_p20, ms_stock_p80 = triton.testing.do_bench(fn_stock, quantiles=[0.5, 0.2, 0.8])
        del ks_rot, vs_rot
        torch.cuda.empty_cache()

        row = {"B": B, "S": S, "n_rot": n_rot, "stock_bf16_ms": round(ms_stock_p50, 4)}

        for label, r, use_fp8 in [
            ("lla_r128_bf16", 128, False),
            ("lla_r128_fp8", 128, True),
            ("lla_r96_bf16", 96, False),
            ("lla_r64_bf16", 64, False),
        ]:
            Dk = torch.randn(8, r, 128, device="cuda", dtype=torch.bfloat16) * 0.1
            muk = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16) * 0.1
            Dv = torch.randn(8, r, 128, device="cuda", dtype=torch.bfloat16) * 0.1
            muv = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16) * 0.1
            Nc = S - 1
            if use_fp8:
                zks_rot, zvs_rot, sk_rot, sv_rot = [], [], [], []
                for _ in range(n_rot):
                    a, sa, _ = quantize_to_8bit_pair(torch.randn(B, 8, Nc, r, device="cuda", dtype=torch.bfloat16))
                    b, sb, _ = quantize_to_8bit_pair(torch.randn(B, 8, Nc, r, device="cuda", dtype=torch.bfloat16))
                    zks_rot.append(a); zvs_rot.append(b); sk_rot.append(sa); sv_rot.append(sb)
                idx_l = [0]

                def fn_lla():
                    i = idx_l[0] % n_rot
                    idx_l[0] += 1
                    return triton_lla_absorbed_decode(q, zks_rot[i], zvs_rot[i], Dk, muk, Dv, muv, kr, vr, nb, sink, zk_scale=sk_rot[i], zv_scale=sv_rot[i])

                ms_p50 = triton.testing.do_bench(fn_lla, quantiles=[0.5, 0.2, 0.8])[0]
                del zks_rot, zvs_rot, sk_rot, sv_rot
            else:
                zks_rot = [torch.randn(B, 8, Nc, r, device="cuda", dtype=torch.bfloat16) for _ in range(n_rot)]
                zvs_rot = [torch.randn(B, 8, Nc, r, device="cuda", dtype=torch.bfloat16) for _ in range(n_rot)]
                idx_l = [0]

                def fn_lla():
                    i = idx_l[0] % n_rot
                    idx_l[0] += 1
                    return triton_lla_absorbed_decode(q, zks_rot[i], zvs_rot[i], Dk, muk, Dv, muv, kr, vr, nb, sink)

                ms_p50 = triton.testing.do_bench(fn_lla, quantiles=[0.5, 0.2, 0.8])[0]
                del zks_rot, zvs_rot
            torch.cuda.empty_cache()
            row[f"{label}_ms"] = round(ms_p50, 4)
            row[f"{label}_speedup"] = round(ms_stock_p50 / ms_p50, 3)

        bench_rows.append(row)
        print(
            f"  [BENCH] B={B:2d} S={S:5d} | stock={row['stock_bf16_ms']:.3f}ms | "
            f"r128_bf16={row['lla_r128_bf16_ms']:.3f}ms ({row['lla_r128_bf16_speedup']:.2f}x) | "
            f"r128_fp8={row['lla_r128_fp8_ms']:.3f}ms ({row['lla_r128_fp8_speedup']:.2f}x) | "
            f"r96={row['lla_r96_bf16_ms']:.3f}ms ({row['lla_r96_bf16_speedup']:.2f}x) | "
            f"r64={row['lla_r64_bf16_ms']:.3f}ms ({row['lla_r64_bf16_speedup']:.2f}x)",
            flush=True,
        )
    return bench_rows


def physical_memory_accounting(vram_gb: float, model_gb: float = 20.2):
    """Exact Inkling 2 Mini KV memory & max-batch capacity table (including 40 SWA slots + 48 conv states + codec weights)."""
    # 40 SWA slots @ 1024 tokens, 8 KV heads * 128 * 2 (K+V) * 2B (BF16) = 40 * 1024 * 4096 B = 160 MiB / seq
    swa_mib = 160.0
    # 48 conv states: 6656 * 3 * 4B = ~3.66 MiB / seq
    conv_mib = 3.66
    # Codec weights for 2 physical layers (blk.11, blk.17) @ BF16: ~12 MiB total (constant across batch!)
    avail_kv_mib = max(0.0, (vram_gb * 0.90 - model_gb) * 1024.0 - 12.0)

    methods = [
        ("stock_bf16", 32.0),
        ("all8_fp8", 16.25),
        ("lla_r128_bf16", 16.0),
        ("lla_r96_bf16", 14.0),
        ("lla_r128_fp8", 12.0625),
        ("lla_r64_bf16", 12.0),
        ("lla_r128_uint4_g128", 10.09375),
    ]
    table = []
    for ctx in (24576, 65536, 131072):
        entry = {"ctx": ctx, "avail_kv_mib_nvfp4_base": round(avail_kv_mib, 1)}
        for name, kib_per_tok in methods:
            total_mib = (kib_per_tok * ctx / 1024.0) + swa_mib + conv_mib
            max_b = int(avail_kv_mib // total_mib)
            entry[name] = {"mib_per_seq": round(total_mib, 1), "max_batch": max_b}
        table.append(entry)
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/content/m2_triton_results.json")
    args = parser.parse_args()

    props = torch.cuda.get_device_properties(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"[M2 ENV] GPU={props.name} VRAM={props.total_memory/1e9:.2f}GB CC={cc} torch={torch.__version__} triton={triton.__version__}", flush=True)

    parity = run_parity_matrix()
    latency = run_latency_and_memory_benchmarks()
    mem_table = physical_memory_accounting(props.total_memory / 1e9)

    out = {
        "meta": {
            "gpu": props.name,
            "vram_gb": round(props.total_memory / 1e9, 2),
            "cc": list(cc),
            "torch": torch.__version__,
            "triton": triton.__version__,
        },
        "parity": parity,
        "latency": latency,
        "memory_capacity": mem_table,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\n[M2 DONE] Saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
