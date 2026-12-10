<div align="center">

# `inkling-kv-lla`

Zero-training cross-loop KV cache compression and exact affine-sink Triton decode for Thinking Machines Lab's `Inkling-2-Mini`.

Cut full-context KV cache from `32.00 KiB/tok` down to `10.09 KiB/tok` (`3.00x` concurrent batch capacity at 128K context), keep `31/32` (`96.9%`) free-running retrieval across `3K-24K` with zero regressions against stock, and decode up to `1.505x` faster in Triton. Zero model weights trained.

[![Model](https://img.shields.io/badge/Model-Inkling--2--Mini_(26.4B)-D45B38?style=flat-square&labelColor=2A2520)](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
[![Retrieval](https://img.shields.io/badge/3K--24K_Retrieval-31%2F32_(0_Regressions)-D45B38?style=flat-square&labelColor=2A2520)](./results/m1_retrieval_clean.json)
[![128K Batch](https://img.shields.io/badge/128K_Max_Batch-13_%E2%86%92_39_seqs_(3.00x)-D45B38?style=flat-square&labelColor=2A2520)](./results/m2_triton_results.json)
[![Triton](https://img.shields.io/badge/Triton_Decode-1.505x_(7%2F7_Parity)-6B6156?style=flat-square&labelColor=2A2520)](./results/m2_triton_results.json)
[![Training](https://img.shields.io/badge/Weights_Trained-0_%2F_26.4B-6B6156?style=flat-square&labelColor=2A2520)](./PROJECT_SPEC.md)

<br/>

<img src="assets/metrics-strip.svg" alt="Headline metrics: 3.00x 128K batch capacity, 31 of 32 exact 3K to 24K retrieval, 1.505x Triton absorbed decode, 0 of 26.4B weights trained" width="100%">

<br/>

<img src="assets/hero-architecture.svg" alt="Inkling-2-Mini cross-loop KQ-SVD KV sealing and exact affine-sink MLA-absorbed Triton decode" width="100%">

<br/>

**Leave a star if you like the repo.**

</div>

## Benchmarks on official `Inkling-2-Mini`

Every number below was measured on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`rev=c9d028302cd0f035fdf8e7e91f089a4ce94d2195`) on an NVIDIA A100-SXM4-80GB (`transformers==5.24.1`, `triton==3.8.0`). All raw JSON outputs live in [`results/`](./results/).

### 1. Free-running exact token-ID retrieval across `3K-24K`

We tested 32 locked prompts (8 each at `3,072`, `8,192`, `12,288`, and `24,576` tokens). Every target sits at least `1,536` tokens before the query, outside the 1,024-token sliding window, surrounded by identical-format distractors. Scoring checks exact free-running greedy token IDs ([`results/m1_retrieval_clean.json`](./results/m1_retrieval_clean.json)).

| Method | Total FULL KV (`KiB/tok`) | 3K | 8K | 12K | 24K (`tau>1`) | Total exact IDs | Regressions vs. stock | Chunk-by-chunk prefill seal (`3K-24K`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stock` (BF16) | 32.00 | 7/8 | 8/8 | 7/8 | 8/8 | 30/32 (93.8%) | - | - |
| `mask_6slots_neg_inf` (true `-inf` ablation) | 8.00 | 0/8 | 0/8 | 0/8 | 0/8 | 0/32 (0.0%) | 30 | - |
| `indep_pass_pca_3x` (no cross-loop sharing) | 16.00 | 2/8 | 0/8 | 0/8 | 1/8 | 3/32 (9.4%) | 27 | - |
| `all8_fp8` (E4M3FN) | 16.25 | 7/8 | 8/8 | 7/8 | 8/8 | 30/32 (93.8%) | 0 | - |
| `6slot_uint4_g128` (4-bit) | 14.28 | 7/8 | 8/8 | 7/8 | 8/8 | 30/32 (93.8%) | 0 | - |
| `lla_1d_kq_3x_bf16` | 16.00 | 7/8 | 8/8 | 8/8 | 8/8 | 31/32 (96.9%) | 0 | - |
| **`lla_1d_kq_3x_fp8` (LLA + FP8)** | **12.06** | **7/8** | **8/8** | **8/8** | **8/8** | **31/32 (96.9%)** | **0** | **8/8 (100%)** |
| **`lla_1d_kq_3x_uint4` (LLA + UINT4)** | **10.09** | **7/8** | **8/8** | **7/8** | **8/8** | **30/32 (93.8%)** | **1** | **8/8 (100%)** |

<p align="center">
  <img src="assets/retrieval-3k-24k.svg" alt="3K to 24K exact retrieval comparison and 8 of 8 deployed chunk-sealing check" width="100%">
</p>

Masking the 6 looped full-attention slots with `-inf` drops retrieval from `30/32` to `0/32`. The model depends on those slots for every answer. Compressing each pass independently at the same byte budget (`indep_pass_pca_3x`) collapses to `3/32`. Folding all 3 passes together with query-weighted `KQ-SVD` and quantizing the latent keeps `31/32` at `12.06 KiB/tok` with zero regressions against stock, and `30/32` at `10.09 KiB/tok`. Under deployed chunk-by-chunk prefill sealing, where each chunk is compressed before the next chunk runs, both sub-FP8 modes score `8/8` across `3K`, `8K`, `12K`, and `24K`.

### 2. Memory vs. 64-step online decode KL

All 16 modes were tested under 64-step online sealing, where every generated token is sealed right after Pass 3 completes ([`results/m1_eval_results.json`](./results/m1_eval_results.json), [`results/m3_distill_results.json`](./results/m3_distill_results.json)).

| Method | Total FULL KV (`KiB/tok`) | 6-slot ratio | 64-step online TF KL | Online TF Top-1 | 128K max batch (80 GB NVFP4) |
|---|---:|---:|---:|---:|---:|
| `stock` (BF16) | 32.00 | 1.00x | 0.00000 | 100.00% | 13 seqs (1.00x) |
| `all8_fp8` (E4M3FN) | 16.25 | 1.97x | 0.00073 | 98.44% | 25 seqs (1.92x) |
| `6slot_uint4_g128` (4-bit) | 14.28 | 3.82x | 0.00098 | 98.44% | 29 seqs (2.23x) |
| `indep_pass_pca_3x` (control) | 16.00 | 3.00x | 0.04930 | 91.41% | 26 seqs (2.00x) |
| `lla_2d_kq_3x_bf16` | 16.00 | 3.00x | 0.00415 | 98.44% | 26 seqs (2.00x) |
| **`lla_1d_kq_3x_fp8` (LLA + FP8)** | **12.06** | **5.91x** | **0.00722** | **97.66%** | **33 seqs (2.54x)** |
| **`lla_1d_kq_3x_uint4` (LLA + UINT4)** | **10.09** | **11.46x** | **0.00846** | **98.44%** | **39 seqs (3.00x)** |
| `lla_1d_kq_6x_80_48` + 12.2s M3 distill | 12.00 | 6.00x | 0.03259 -> 0.02724 | 92.19% -> 93.75% | 33 seqs (2.54x) |

<p align="center">
  <img src="assets/benchmark-pareto.svg" alt="Pareto frontier of 64-step online KL versus total full-context KV bytes per token" width="100%">
</p>

### 3. Exact affine-sink Triton decode speedup and 128K capacity

Both stock BF16 GQA-3 and fused MLA-absorbed LLA decode were written as matched Triton kernels ([`src/triton_lla_decode.py`](./src/triton_lla_decode.py)) and benchmarked with L2 cache rotation on A100-SXM4-80GB ([`results/m2_triton_results.json`](./results/m2_triton_results.json)). All 7 parity tests against explicit FP32 reconstruction pass within `4e-7`, including the exact `1023/1024/1025` relative-bias cutoff, unequal `r_K/r_V`, dominant zero-value sink, empty segments, and 8-bit latents.

| Workload (`blk.11` / `blk.17`, 3 passes) | Stock BF16 Triton | LLA `r=128` BF16 | LLA `r=96` BF16 | **LLA `r=64` BF16** |
|---|---:|---:|---:|---:|
| `B=1, 32K` | `1.226 ms` | `1.248 ms` (0.98x) | `1.166 ms` (1.05x) | **`0.966 ms` (1.27x)** |
| `B=1, 64K` | `2.432 ms` | `2.397 ms` (1.02x) | `2.240 ms` (1.09x) | **`1.856 ms` (1.31x)** |
| `B=16, 16K` | `0.977 ms` | `1.092 ms` (0.90x) | `1.041 ms` (0.94x) | **`0.814 ms` (1.20x)** |
| `B=16, 32K` | `1.980 ms` | `2.103 ms` (0.94x) | `1.990 ms` (1.00x) | **`1.316 ms` (1.505x)** |

<p align="center">
  <img src="assets/triton-speedup.svg" alt="Triton absorbed decode speedup up to 1.505x and 128K concurrent batch capacity rising from 13 to 39 sequences" width="100%">
</p>

## Why this works

`Inkling-2-Mini` runs 48 logical decoder visits per token, built from 24 physical layers where layers `6..17` loop 3 times. Out of those 48 visits, 40 use a 1,024-token sliding window whose KV cache stays flat at about `160 MiB`. Only 8 visits keep a full-context KV cache (`32.00 KiB/tok` in BF16), and 6 of those 8 slots come from just two physical layers (`blk.11` and `blk.17`) writing K and V three times per token.

Across 10,752 calibration tokens, keys from consecutive passes in `blk.11` and `blk.17` have cosine similarities of `0.76` to `0.89`. Even better, `Inkling-2-Mini` has no RoPE (`rope_type = NONE`). Position comes from a relative bias added after `Q * K`, and that bias is strictly zero at distances `>= 1024`. Because cached keys are unrotated, we seal `[K_1, K_2, K_3]` and `[V_1, V_2, V_3]` into one compact latent after Pass 3 using query-weighted `KQ-SVD`, evict the 3 raw pass slots, and absorb the decoder matrix `D_K` straight into `Q` with zero decoupled-RoPE overhead. Adding the exact affine mean term `q^T mu_K / sqrt(128)` only to compressed-key logits and weighting `mu_V` only by compressed-key attention mass keeps Inkling's zero-value attention sink exact to `4e-7`.

## Where it wins and where it does not

If your budget is `14-16 KiB/tok`, plain KV quantization (`all8_fp8` at `KL 0.00073`, `6slot_uint4_g128` at `KL 0.00098`) beats zero-training BF16 SVD (`KL 0.00415-0.00688`).

Cross-loop LLA pays off once you push past what raw FP8 can do. Stacking `r=128` cross-loop `KQ-SVD` with FP8 (`12.06 KiB/tok`, `KL 0.00722`) adds almost no error over BF16 `r=128` (`KL 0.00688`) while cutting KV memory by another 25% and beating equal-byte BF16 `r=64` (`KL 0.03279`) by `4.5x`. Stacking with `UINT4` reaches `10.09 KiB/tok` (`KL 0.00846`, `30/32` retrieval, `8/8` chunk-sealed) and triples 128K batch capacity from 13 to 39 sequences on an 80 GB NVFP4 server.

On A100 (SM80), two kernel limits remain in the prototype: at short context (`S=4K`), unfused Python `einsum` query and output projections add `~0.55 ms` overhead, and 8-bit latents run at `0.62x-0.70x` because SM80 lacks native FP8 tensor cores. Fusing those small projections and running on SM89/SM90/SM120 hardware removes both bottlenecks. Full details live in [`PROJECT_SPEC.md`](./PROJECT_SPEC.md).

## Quickstart

```bash
git clone https://github.com/Heman10x-NGU/inkling-kv-lla.git && cd inkling-kv-lla

# 1. Local CPU exact math tests (affine-sink MLA absorption <= 2.2e-16, KQ-SVD, 24-block KQ-2D, FP8/UINT4)
python3 tests/test_codec_math.py
python3 tests/test_codecs_and_absorbed.py

# 2. GPU Milestone 2: Triton parity (7 cases) + L2-rotated decode benchmark + 128K capacity
python3 scripts/run_m2_bench.py --out results/m2_triton_results.json

# 3. GPU Milestone 1: 18.4K calibration + 16-mode online-64 decode (requires >= 75 GB VRAM)
python3 scripts/run_m1_eval.py --out results/m1_eval_results.json --codecs-out /tmp/m1_codecs.pt

# 4. GPU clean-prompt 32-needle (3K-24K) free-running retrieval + chunk-by-chunk prefill sealing
python3 scripts/run_m1_retrieval_clean.py --out results/m1_retrieval_clean.json

# 5. GPU Milestone 3: 12.2-second frozen-weight on-policy codec distillation
python3 scripts/run_m3_distill.py --codecs-in /tmp/m1_codecs.pt --m1-results results/m1_eval_results.json --out results/m3_distill_results.json
```

## Where things live

| Path | Contents |
|---|---|
| [`PROJECT_SPEC.md`](./PROJECT_SPEC.md) | Full bottom-up engineering spec: architecture, all 12 bottlenecks and fixes, Gate 0 + M1-M3 + clean retrieval tables, and Gap-Round |
| [`PLAN.md`](./PLAN.md) | Pre-registered Milestones 1-3 plan |
| [`docs/ADVERSARIAL_REVIEW_M1_M3.md`](./docs/ADVERSARIAL_REVIEW_M1_M3.md) | Adversarial review notes before execution |
| [`src/codecs.py`](./src/codecs.py) | Unified `KQ-SVD`, 24-block `KQ-LLA-2D`, unequal K/V ranks, E4M3FN FP8 and UINT4 quantizers, stacked latents, raise-on-unknown sealer |
| [`src/absorbed_attn.py`](./src/absorbed_attn.py) | Exact affine-sink MLA-absorbed PyTorch reference (`C_far`, `C_near`, `R`, and zero-value sink) |
| [`src/triton_lla_decode.py`](./src/triton_lla_decode.py) | Matched Stock BF16 Triton GQA-3 and fused MLA-absorbed Triton decode kernels |
| [`scripts/`](./scripts/) | Reproducible runners for M1, clean `N=32` retrieval, M2 Triton bench, and M3 distillation |
| [`results/`](./results/) | Raw JSON logs (`gate0_a100_baseline.json`, `m1_eval_results.json`, `m1_retrieval_clean.json`, `m2_triton_results.json`, `m3_distill_results.json`) |
| [`assets/`](./assets/) | Beige-cream animated SVGs (`metrics-strip.svg`, `hero-architecture.svg`, `retrieval-3k-24k.svg`, `benchmark-pareto.svg`, `triton-speedup.svg`) |

<div align="center">

**Leave a star if you like the repo.**

</div>
