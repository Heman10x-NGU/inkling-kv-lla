# GPT-6.2-Astra High Review — `inkling-kv-lla` Milestones 1–3

**Date:** 2026-11-29  
**Provider / Model:** `codex_business_h` / `gpt-6.2-astra` (`reasoningEffort: high`, `serviceTier: priority`)  

## Key Refinements Adopted into `PLAN.md` v2

1. **Sharpest Publishable Deployment Question:**
   - **~16 KiB/tok FULL KV:** All-8-slot FP8 (`16.25 KiB/tok`) vs. 6-slot LLA `r=128` BF16 (`16.00 KiB/tok`).
   - **~12 KiB/tok FULL KV:** Wide FP8 latents (`LLA r=128 + E4M3FN` = `12.06 KiB/tok`) vs. Narrow BF16 latents (`LLA r=64` BF16 = `12.00 KiB/tok`).
2. **Gate 0 Methodological Corrections:**
   - Label Gate 0 `8/8` honestly as whitespace-stripped teacher-forced argmax; Milestone 1 uses true free-running greedy decode with exact token-prefix assertion and identical-wording distractors.
   - Upgrade `mask_6slots_control` to a true **`-inf` prefix-logit mask** (removing prefix tokens from the softmax denominator instead of zeroing K/V).
   - Unify prefix & single-token sealing into ONE dispatcher raising on unknown modes; separate **online teacher-forced KL** (identical history) from **free-running greedy divergence**.
   - Test **chunk-by-chunk sealing during prefill** on the finalist, not only retrospective seal-after-prefill.
3. **Triton Absorbed Kernel & Fair Benchmarking:**
   - Far/near/raw split exploiting `b_h(i, j) = 0` for `i - j >= 1024` is exact (keep one fused kernel / length-split loops, one global softmax with one sink logit, share latent tiles across GQA-3 query heads).
   - Benchmark against an **equally tuned stock Triton BF16 GQA kernel** with identical Inkling bias & sink semantics — never against slow HF eager Python.
   - Note that `r=128` still reads 128-wide latents per visit (capacity win ≠ automatic 3× decode speedup; measure real DRAM/latency and compare `r=128 + FP8` vs `r=64` BF16!).
4. **Distillation & Rank Allocation:**
   - Test unequal K/V ranks (`48/80`, `64/64`, `80/48` per-head; `384/640`, `512/512`, `640/384` joint) BEFORE distillation.
   - Use **block-diagonal Cholesky (`24 × 128×128`)** for `KQ-LLA-2D` + include >8K calibration queries so `tau(p) > 1` is represented.
   - In Stage A distillation, do 1 round of no-grad **student-state replay** under deployed sealing to eliminate teacher/student pass-2/3 shift, using sink-inclusive attention KL + output MSE on sampled query rows against full causal history.
