# `inkling-kv-lla` Execution Plan v2 (Refined with GPT-6.2-Astra High Review)

**Status:** v2 Finalized — Ready for G4 Execution  
**Core Engineering Question:**  
> On official `thinkingmachines/Inkling-2-Mini` (`rev=c9d028302cd0f035fdf8e7e91f089a4ce94d2195`):
> 1. **At ~16 KiB/token of FULL KV:** Should you spend those bytes on **All-8-Slot FP8 (`16.25 KiB/tok`)** or on **6-Slot Cross-Loop LLA `r=128` BF16 (`16.00 KiB/tok`)**?
> 2. **At ~12 KiB/token of FULL KV:** Should you spend those bytes on **Wide FP8 Latents (`LLA r=128 + E4M3FN` = `12.06 KiB/tok`)** or on **Narrow BF16 Latents (`LLA r=64 BF16` = `12.00 KiB/tok`, half head dim)**?

---

## Exact Byte Accounting Table (Published With Actual Packing & Metadata)

| Method | Bytes / stored vector | 6-Slot Compression | All 8 FULL Slots (KiB/tok) |
|---|---:|---:|---:|
| **Stock BF16** | 256 B / 128-vec | 1.00× | **32.0000** |
| **All-8-Slot FP8 (E4M3FN)** *(1 FP16 scale/vec)* | 130 B / 128-vec | 1.97× (all 8) | **16.2500** |
| **6-Slot Raw FP8 (E4M3FN)** | 130 B / 128-vec | 1.97× | **20.1875** |
| **6-Slot Raw UINT4** *(g=128, FP16 scale + uint8 zp)* | 67 B / 128-vec | 3.82× | **14.2813** |
| **`LLA-1D r=128` BF16** *(shared across 3 passes)* | 256 B shared | 3.00× | **16.0000** |
| **`LLA-1D r=128 + FP8 (E4M3FN)`** *(wide quantized latent)* | 130 B shared | 5.91× | **12.0625** |
| **`LLA-1D r=128 + UINT4`** *(g=128)* | 67 B shared | 11.46× | **10.0938** |
| **`LLA-1D r=64` BF16** *(narrow BF16 latent, ½ head dim)* | 128 B shared | 6.00× | **12.0000** |
| **`LLA-2D r=1024` / `r=512` BF16** *(quality reference)* | 2048 B / 1024 B shared | 3.00× / 6.00× | **16.0000 / 12.0000** |

---

## Milestone 1 — Air-Tight Validation Suite (`src/codecs.py` + `scripts/run_m1_eval.py`)

### Fixes Incorporated From Review
1. **Honest Gate 0 Note & True Free-Running Greedy Retrieval:**
   - Gate 0's `8/8` was whitespace-stripped teacher-forced argmax. Milestone 1 runs **actual free-running greedy decode** on **32 frozen independent prompts** (8 each at exact prefix lengths `3072, 8192, 12288, 24576`), balanced across passkeys, identical-wording KV distractors (zero `"verified"` giveaway!), and multi-needle queries.
   - Assert `tokenizer(prompt)` is an exact token-ID prefix of `tokenizer(prompt + canonical_answer)`. Keep all stock failures on the locked set; report paired stock vs. codec hits per length.
2. **True `−∞` Prefix-Logit Ablation (`mask_6slots_neg_inf`):**
   - Instead of only zeroing K/V (which leaves prefix tokens in the softmax denominator), add `-inf` to sealed prefix attention logits **only in the 6 target slots** (`11, 29, 41, 17, 35, 47`) while leaving `blk.5`, `blk.23`, and all 40 SWA slots untouched.
3. **One Unified Codec Dispatcher (Zero Silent Fallbacks):**
   - `src/codecs.py` handles BOTH prefix sealing and single-token online sealing via one registry that raises `ValueError` on unknown modes.
   - Measure **online teacher-forced KL** on identical token IDs across all modes (`64` steps), plus separate **free-running greedy decode** for first-divergence step.
   - Also run the finalist with **chunk-by-chunk sealing during prefill** (chunk size 512, sealing each completed chunk before the next chunk runs!) vs. seal-after-prefill to verify deployed streaming parity!
4. **Long-Context Calibration & `KQ-LLA-2D` + Unequal K/V Rank Sweep:**
   - Include a 10K-token calibration document so calibration queries include `p >= 8192` (`tau(p) > 1`).
   - Implement fast **block-diagonal Cholesky `KQ-LLA-2D`** (24 independent `128×128` Choleskys + joint `3072×3072` eigensolve).
   - Sweep unequal K/V ranks at identical bytes on a dev split: per-head 6× (`48/80`, `64/64`, `80/48`) and joint 6× (`384/640`, `512/512`, `640/384`).
   - Run **All-8-Slot FP8 (`16.25 KiB`)**, **6-Slot Raw UINT4 (`14.28 KiB`)**, **`LLA r=128 BF16` (`16.00 KiB`)**, **`LLA r=128 + FP8` (`12.06 KiB`)**, **`LLA r=128 + UINT4` (`10.09 KiB`)**, **`LLA r=64 BF16` (`12.00 KiB`)**, and **`KQ-LLA-2D`** on the exact same locked 32-needle suite!

---

## Milestone 2 — Exact Affine-Sink Absorbed Attention + Apples-to-Apples Triton Benchmark (`src/triton_lla_decode.py`)

1. **Far/Near/Raw Partitioned Exact Attention (Exploiting `b_h(i, j) = 0` for `i - j >= 1024`):**
   - Precompute the 1,024 query-conditioned near-bias entries once per query head.
   - Stream `sealed_far` (`delta >= 1024`, **zero bias loads**!), `sealed_near` (`delta < 1024`, with bias), and `raw_active` tokens inside one fused Triton decode kernel (`GQA-3` shared latent tiles across the 3 query heads per KV head), normalizing all partitions together with **one** global Inkling sink logit `t_h(i)` in FP32, and tracking `sum_{j ∈ C} p_j` for exact `+ (sum p_c) * μ_V`!
2. **Strict Parity Test Matrix (`tests/test_triton_parity.py`):**
   - Test empty sealed/raw segments, distances `1023/1024/1025`, positions `8191/8192`, uneven tiles, nonzero `μ_K`/`μ_V`, dominant sink (`t_h = +10`), and varying batch sequence lengths against FP64 algebra oracle & strict FP32 (TF32 disabled) + native BF16 rounding tolerance.
3. **Apples-to-Apples Triton Benchmarks on RTX PRO 6000 Blackwell (SM120):**
   - Write an **equally tuned stock Triton BF16 GQA decode kernel** with identical Inkling relative-bias & sink semantics (NEVER compare Triton against slow HF eager Python!).
   - Benchmark `triton.testing.do_bench` (warmed up, interleaved, L2-rotated buffers, CUDA-event p50/p95) at `4K, 16K, 32K, 64K, 128K` for `B = 1` and serving batch `B = 16 / 32`:
     - Stock BF16 Triton (`d=128`) vs. All-8 FP8 Triton (`d=128`) vs. `LLA-1D r=128` BF16 vs. `LLA-1D r=128 + FP8` vs. `LLA-1D r=96` vs. `LLA-1D r=64` BF16!
   - Measure **real end-to-end physical KV VRAM bytes (including SWA, conv states, codec weights, staging)** and **maximum batch size completing prefill + decode** without OOM!

---

## Milestone 3 — Student-State Replay Codec Distillation (If Needed After M1 Unequal-Rank + FP8-Latent Sweep)

- **Decision Gate:** First inspect M1 results on **`LLA r=128 + FP8` (`12.06 KiB`)** vs. **`LLA r=64` (`12.00 KiB`, best `r_K/r_V` split)** and **`KQ-LLA-2D`**.
- **If narrow `r=64` BF16 (or `LLA-2D 6×`) trails `r=128 + FP8` on retrieval/KL:**
  - Run **1 round of on-policy student-state replay distillation** (freezing all 26.4B Inkling weights!):
    1. Run current SVD-initialized student (no grad) with deployed chunked sealing on calibration prompts; capture student Pass 1–3 `(Q, pre-compression K/V, bias features, sink)` for `blk.11` & `blk.17`.
    2. Train ONLY codec matrices `(E, D, μ)` on those student states to minimize exact **sink-inclusive attention-weight KL + attention-output MSE** (sampling query rows against full causal history — zero 24 GiB dense attention caches!).
    3. Re-evaluate on the locked 32-needle suite & online decode to measure exact gain!

---

## Hardware & Budget Guardrail
- Require **96 GB G4** (or **80 GB A100**). Do **not** run Milestones 1–3 on a 40 GB CPU-offloaded A100.
- Target total spend across Milestones 1–3 on G4: **≤ 8–12 CUs** (~45–70 min G4 total), auto-stopping VM immediately on finish or error.
