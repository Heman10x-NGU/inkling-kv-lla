<div align="center">

# `inkling-kv-lla`

**3.00× Long-Context Batch Capacity & 1.505× Faster Triton Decode for Thinking Machines Lab's `Inkling-2-Mini` — With Zero Model Weight Training.**

[![Target Model](https://img.shields.io/badge/Model-Inkling--2--Mini_(26.4B_Looped_MoE)-D45B38?style=flat-square&labelColor=2A2520)](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
[![3K-24K Retrieval](https://img.shields.io/badge/3K--24K_Retrieval-31%2F32_@12.06_KiB_(0_Regressions)-D45B38?style=flat-square&labelColor=2A2520)](./results/m1_retrieval_clean.json)
[![Triton Parity](https://img.shields.io/badge/Triton_Parity-7%2F7_%E2%89%A4_4e--7_FP32-6B6156?style=flat-square&labelColor=2A2520)](./results/m2_triton_results.json)
[![128K Capacity](https://img.shields.io/badge/128K_Max_Batch-13_%E2%86%92_39_seqs_(3.00x)-D45B38?style=flat-square&labelColor=2A2520)](./results/m2_triton_results.json)
[![Triton Decode](https://img.shields.io/badge/Triton_Speedup-1.505x_(r%3D64,_32K)-D45B38?style=flat-square&labelColor=2A2520)](./results/m2_triton_results.json)
[![Weights Updated](https://img.shields.io/badge/Model_Weights_Trained-0_%2F_26.4B-6B6156?style=flat-square&labelColor=2A2520)](./PROJECT_SPEC.md)

<br/>

<img src="assets/hero-architecture.svg" alt="Inkling-2-Mini Cross-Loop Latent KV Sealing and Affine-Sink MLA-Absorbed Triton Decode" width="100%">

<br/>

**Leave a star if you like the repo.**

</div>

---

## Why This Works (In 15 Seconds)

- **75% of Inkling 2 Mini's long-context KV cache comes from just 2 physical layers.** Out of 48 logical decoder visits, 40 use 1,024-token sliding-window attention (`~160 MiB` constant). Of the 8 full-context KV slots (`32.00 KiB/tok` BF16), **6 slots** are `blk.11` (`11, 29, 41`) and `blk.17` (`17, 35, 47`) looped 3 times (`cos = 0.76–0.89` across passes).
- **Zero RoPE unlocks clean MLA absorption.** Unlike Llama or Qwen, `Inkling-2-Mini` uses `rope_type = NONE` with a 1,024-distance relative-position bias (strictly zero for distance `≥ 1024`) and a per-head zero-value attention sink. Cached keys live in a pure, unrotated semantic space — so we fold all 3 looped passes into one shared latent `(z_K, z_V)` via query-weighted **Cross-Loop `KQ-SVD`** and absorb `D_K` directly into `Q` with zero decoupled-RoPE hacks.
- **Stacking Cross-Loop LLA + Quantization beats raw FP8 on memory and beats narrow BF16 SVD by 4.5× on KL.**

---

## Leading Verified Benchmarks (`NVIDIA A100-SXM4-80GB`)

All measurements run on official [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`rev=c9d028302cd0f035fdf8e7e91f089a4ce94d2195`, `transformers==5.24.1`, `triton==3.8.0`). Raw JSON logs are committed in [`results/`](./results/).

### 1. Memory vs. Online Decode Quality (64-Step Online Sealing, All 8 FULL Slots Accounted)

| Compression Method | Total FULL KV (`KiB/tok`) | 6-Slot Ratio | 64-Step Online TF KL ↓ | Online TF Top-1 ↑ | 128K Max Batch (80 GB NVFP4) |
|---|---:|---:|---:|---:|---:|
| `stock` (BF16 baseline) | 32.00 | 1.00× | 0.00000 | 100.00% | 13 seqs (`1.00×`) |
| `all8_fp8` (E4M3FN baseline) | 16.25 | 1.97× | **0.00073** | 98.44% | 25 seqs (`1.92×`) |
| `6slot_uint4_g128` (4-bit baseline) | 14.28 | 3.82× | **0.00098** | 98.44% | 29 seqs (`2.23×`) |
| `indep_pass_pca_3x` *(no cross-loop sharing)* | 16.00 | 3.00× | 0.04930 | 91.41% | 26 seqs (`2.00×`) |
| `lla_2d_kq_3x_bf16` | 16.00 | 3.00× | 0.00415 | 98.44% | 26 seqs (`2.00×`) |
| **`lla_1d_kq_3x_fp8` (Stacked LLA + FP8)** | **12.06** | **5.91×** | **0.00722** | **97.66%** | **33 seqs (`2.54×`)** |
| **`lla_1d_kq_3x_uint4` (Stacked LLA + UINT4)** | **10.09** | **11.46×** | **0.00846** | **98.44%** | **39 seqs (`3.00×`)** |
| `lla_1d_kq_6x_80_48` → **M3 Distilled (`12.2s`)** | 12.00 | 6.00× | 0.03259 → **0.02724** | 92.19% → **93.75%** | 33 seqs (`2.54×`) |

<p align="center">
  <img src="assets/benchmark-pareto.svg" alt="M1 and M3 Pareto Frontier: Online TF KL vs Total FULL-KV KiB per Token" width="100%">
</p>

> **Honest Trade-off Note:** At `~14–16 KiB/tok`, simple KV quantization (`all8_fp8`, `6slot_uint4_g128`) beats zero-training BF16 SVD by **5×–9×** on online KL. Cross-loop LLA's real win is **stacking orthogonally with quantization below 14 KiB/tok** (`12.06 KiB` FP8 / `10.09 KiB` UINT4) and **halving per-pass HBM decode reads** (`r=64` Triton speedup).

---

### 2. Free-Running Exact Token-ID Retrieval (`N=32` Needles across `3K, 8K, 12K, 24K`)

Locked 32-prompt suite (8 per exact length `3072 / 8192 / 12288 / 24576`, targets strictly `≥ 1,536` tokens before query, identical-format distractors, exact free-running greedy token-ID match, [`results/m1_retrieval_clean.json`](./results/m1_retrieval_clean.json)):

| Compression Method | FULL KV (`KiB/tok`) | 3K | 8K | 12K | 24K (`τ>1`) | Total Exact Token-ID ↑ | Paired Regressions vs. Stock ↓ | Deployed Chunk-Seal (`3K–24K`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stock` (BF16 baseline) | 32.00 | 7/8 | 8/8 | 7/8 | 8/8 | **30/32 (93.8%)** | — | — |
| `mask_6slots_neg_inf` *(true `-∞` ablation)* | 8.00 | 0/8 | 0/8 | 0/8 | 0/8 | **0/32 (0.0%)** | 30 | — |
| `indep_pass_pca_3x` *(no cross-loop)* | 16.00 | 2/8 | 0/8 | 0/8 | 1/8 | **3/32 (9.4%)** | 27 | — |
| `all8_fp8` (E4M3FN baseline) | 16.25 | 7/8 | 8/8 | 7/8 | 8/8 | 30/32 (93.8%) | 0 | — |
| `6slot_uint4_g128` (4-bit baseline) | 14.28 | 7/8 | 8/8 | 7/8 | 8/8 | 30/32 (93.8%) | 0 | — |
| `lla_1d_kq_3x_bf16` (`r=128` BF16) | 16.00 | 7/8 | 8/8 | 8/8 | 8/8 | **31/32 (96.9%)** | **0** | — |
| **`lla_1d_kq_3x_fp8` (Stacked LLA + FP8)** | **12.06** | **7/8** | **8/8** | **8/8** | **8/8** | **31/32 (96.9%)** | **0** | **8/8 (100%)** |
| **`lla_1d_kq_3x_uint4` (Stacked LLA + UINT4)** | **10.09** | **7/8** | **8/8** | **7/8** | **8/8** | **30/32 (93.8%)** | **1** | **8/8 (100%)** |

- True `-∞` ablation (`0/32`) proves the 6 looped FULL slots (`blk.11`, `blk.17`) are **100% indispensable** across `3K–24K`.
- Equal-byte `indep_pass_pca_3x` collapses to **`3/32 (9.4%)`**, proving cross-loop sharing is the active mechanism.
- Both sub-FP8 stacked finalists (`12.06 KiB` and `10.09 KiB`) score **`8/8 (100%)` exact token-ID match under true deployed chunk-by-chunk prefill sealing** across `3K, 8K, 12K, 24K`.

---

### 3. Exact Affine-Sink Triton Decode Speedup & 128K Capacity (L2-Rotated Cold Cache)

Equally tuned Stock BF16 Triton GQA-3 vs. fused MLA-absorbed Triton decode (`src/triton_lla_decode.py`), verified **7/7 exact parity (`≤ 4e-7` FP32)** across the `1023/1024/1025` bias boundary, unequal `r_K/r_V`, dominant zero-value sink, empty segments, and 8-bit latents:

| Workload (`blk.11/17`, 3 passes) | Stock BF16 Triton | LLA `r=128` BF16 | LLA `r=96` BF16 | **LLA `r=64` BF16** |
|---|---:|---:|---:|---:|
| `B=1, 32K` | `1.226 ms` | `1.248 ms` (`0.98×`) | `1.166 ms` (`1.05×`) | **`0.966 ms` (`1.27×`)** |
| `B=1, 64K` | `2.432 ms` | `2.397 ms` (`1.02×`) | `2.240 ms` (`1.09×`) | **`1.856 ms` (`1.31×`)** |
| `B=16, 16K` | `0.977 ms` | `1.092 ms` (`0.90×`) | `1.041 ms` (`0.94×`) | **`0.814 ms` (`1.20×`)** |
| `B=16, 32K` | `1.980 ms` | `2.103 ms` (`0.94×`) | `1.990 ms` (`1.00×`) | **`1.316 ms` (`1.505×`)** |

<p align="center">
  <img src="assets/triton-speedup.svg" alt="M2 Triton Absorbed Decode Speedup and 128K Concurrent Batch Capacity" width="100%">
</p>

*(At `S=4K`, unfused Python `einsum` projection launches add `~0.55 ms` overhead; on SM80 A100 without native FP8 tensor cores, software-dequant 8-bit latents run at `0.62×–0.70×`. Full bottleneck breakdown in [`PROJECT_SPEC.md`](./PROJECT_SPEC.md#62-apples-to-apples-l2-rotated-decode-latency-3-passes-combined-a100-80gb).)*

---

## 30-Second Quickstart & Reproduction

```bash
git clone <your-repo-url> inkling-kv-lla && cd inkling-kv-lla

# 1. Local CPU exact math tests (affine-sink MLA absorption <= 2.2e-16, KQ-SVD, 24-block KQ-2D, FP8/UINT4)
python3 tests/test_codec_math.py
python3 tests/test_codecs_and_absorbed.py

# 2. GPU Milestone 2: Triton parity (7 cases) + L2-rotated decode benchmark + VRAM capacity
python3 scripts/run_m2_bench.py --out results/m2_triton_results.json

# 3. GPU Milestone 1: 18.4K calibration + 16-mode online-64 decode + chunk-by-chunk sealing (requires >= 75 GB VRAM)
python3 scripts/run_m1_eval.py --out results/m1_eval_results.json --codecs-out /tmp/m1_codecs.pt

# 4. GPU Clean-Prompt 32-Needle (3K-24K) Free-Running Retrieval + Chunk-by-Chunk Prefill Sealing
python3 scripts/run_m1_retrieval_clean.py --out results/m1_retrieval_clean.json

# 5. GPU Milestone 3: 12.2-second frozen-weight on-policy codec distillation
python3 scripts/run_m3_distill.py --codecs-in /tmp/m1_codecs.pt --m1-results results/m1_eval_results.json --out results/m3_distill_results.json
```

---

## Repository Map

| Path | What It Contains |
|---|---|
| [`PROJECT_SPEC.md`](./PROJECT_SPEC.md) | Complete bottoms-up engineering spec: first-principles architecture, all 12 bottlenecks & fixes, Gate 0 + M1–M3 tables, and honest Gap-Round |
| [`PLAN.md`](./PLAN.md) | Pre-registered Milestones 1–3 execution plan (refined after adversarial review) |
| [`docs/CODEX_REVIEW_M1_M3.md`](./docs/CODEX_REVIEW_M1_M3.md) | Adversarial design & methodology review notes |
| [`src/codecs.py`](./src/codecs.py) | Unified `KQ-SVD`, 24-block Cholesky `KQ-LLA-2D`, unequal K/V ranks, E4M3FN FP8 / asymmetric UINT4 quantizers, stacked latents, raise-on-unknown sealer |
| [`src/absorbed_attn.py`](./src/absorbed_attn.py) | Exact affine-sink MLA-absorbed PyTorch reference (`C_far` / `C_near` / `R` + zero-value sink) |
| [`src/triton_lla_decode.py`](./src/triton_lla_decode.py) | Equally tuned Stock BF16 Triton GQA-3 + fused MLA-absorbed Triton decode kernels |
| [`scripts/`](./scripts/) | Reproducible runners for M1, M2, M3, and clean-prompt `N=32` (`3K–24K`) retrieval |
| [`results/`](./results/) | Raw verified JSON outputs (`gate0_a100_baseline.json`, `m1_eval_results.json`, `m1_retrieval_clean.json`, `m2_triton_results.json`, `m3_distill_results.json`) |
| [`assets/`](./assets/) | Beige-cream editorial animated SVGs (`hero-architecture.svg`, `benchmark-pareto.svg`, `triton-speedup.svg`) |

---

<div align="center">

**Leave a star if you like the repo.**

</div>
