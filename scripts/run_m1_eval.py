#!/usr/bin/env python3
"""
Milestone 1 Runner (Colab G4 96GB / A100 80GB — 100% VRAM resident, zero CPU offload):
  1. Long-context calibration (~18K tokens incl. 10K contiguous doc exercising tau(p)>1)
  2. Fits LLA-1D (ord & KQ-SVD, 3x/4x/6x + unequal r_K/r_V splits), LLA-2D (ord & block-diag KQ-LLA-2D, 3x/6x + unequal),
     stacked quantized latents (r=128+FP8, r=128+UINT4), and fair low-bit KV baselines (All-8 FP8, 6-slot UINT4)
  3. True -inf prefix-logit ablation on the 6 target slots ONLY
  4. 32 frozen independent free-running greedy retrieval prompts (8 each at 3K, 8K, 12K, 24K) with identical-wording distractors
     and exact token-ID prefix assertion
  5. Online 64-step decode: BOTH teacher-forced online KL (identical IDs) AND free-running greedy divergence
  6. Deployed chunk-by-chunk prefill sealing verification on finalists
  7. Saves fitted codecs to /content/m1_codecs.pt for Milestone 3 distillation!
"""
import argparse
import copy
import inspect
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from src.codecs import (
    ALL_FULL_SLOTS,
    TARGET_GROUPS,
    TARGET_SLOTS,
    fit_block_kq_svd_from_moments,
    fit_svd_from_moments,
    get_cache_kv,
    seal_cache_slice,
    trunc_codec,
)

REPO_ID = "thinkingmachines/Inkling-2-Mini"
REVISION = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"


def build_m1_corpora(tokenizer):
    stdlib_dir = Path(inspect.getfile(os)).parent
    py_files = sorted(p for p in stdlib_dir.glob("*.py") if p.is_file() and 15_000 <= p.stat().st_size <= 95_000)
    assert len(py_files) >= 14, f"Need >=14 stdlib files, got {len(py_files)}"
    cal_code_files = py_files[0:6]
    eval_code_files = py_files[6:10]
    long_cal_files = py_files[10:14]

    doc_candidates = sorted(
        p for p in stdlib_dir.rglob("*.py")
        if p.is_file() and p not in set(py_files[:14]) and 20_000 <= p.stat().st_size <= 80_000
    )
    cal_prose_files = doc_candidates[0:4]
    eval_prose_files = doc_candidates[4:8]
    filler_files = doc_candidates[8:30]

    def read_text(paths):
        return "\n\n".join(f"# FILE: {p.name}\n" + p.read_text(errors="ignore") for p in paths)

    def make_math(seed: int, n_blocks: int) -> str:
        rng = random.Random(seed)
        out = []
        for i in range(n_blocks):
            a, b, c = rng.randint(13, 97), rng.randint(7, 89), rng.randint(3, 41)
            m = rng.randint(101, 997)
            val = a * (i + 3) ** 2 + b * (i + 3) + c
            out.append(
                f"Lemma {seed}.{i}: Consider p(x) = {a}x^2 + {b}x + {c} mod {m}. "
                f"At x = {i+3}, p(x) = {val} == {val % m} (mod {m}). "
                f"The discriminant is {b*b - 4*a*c}, trace is {a+b+c}, and det is {a*b*c}."
            )
        return "\n".join(out)

    def make_tool(seed: int, n_turns: int) -> str:
        rng = random.Random(seed)
        svcs = ["auth-gw", "kv-router", "sandbox-mgr", "billing-api", "scheduler", "blob-store"]
        regs = ["us-east-1", "us-west-2", "eu-central-1", "ap-south-1"]
        out = []
        for i in range(n_turns):
            out.append(json.dumps({
                "turn": i,
                "req": f"r_{seed}_{i:04d}_{rng.randint(1000,9999)}",
                "call": {"tool": "get_metrics", "svc": rng.choice(svcs), "region": rng.choice(regs)},
                "resp": {"p99_ms": round(rng.uniform(4.5, 420.0), 2), "err": round(rng.uniform(0, 0.08), 4), "pods": rng.randint(4, 128)},
            }))
        return "\n".join(out)

    def tok_slice(text: str, length: int):
        ids = tokenizer.encode(text, add_special_tokens=False)
        assert len(ids) >= length, f"Short text {len(ids)} < {length}"
        return ids[:length]

    cal_docs = {
        "cal_code": tok_slice(read_text(cal_code_files), 2560),
        "cal_math": tok_slice(make_math(101, 140), 2048),
        "cal_tool": tok_slice(make_tool(202, 120), 2048),
        "cal_prose": tok_slice(read_text(cal_prose_files), 2048),
        "cal_long_10k": tok_slice(read_text(long_cal_files), 9728),  # exercises tau(p)>1 past 8192!
    }
    eval_docs = {
        "eval_code": tok_slice(read_text(eval_code_files), 2560),     # 2048 prefix + 512 suffix
        "eval_math": tok_slice(make_math(303, 140), 2560),
        "eval_tool": tok_slice(make_tool(404, 120), 2560),
        "eval_prose": tok_slice(read_text(eval_prose_files), 2560),
    }

    # Build 32 frozen independent retrieval prompts: 8 each at exact prefix lengths 3072, 8192, 12288, 24576
    # Identical wording & identical codeword family for ALL targets and distractors (zero leakage!)
    filler_ids = tokenizer.encode(read_text(filler_files), add_special_tokens=False)
    while len(filler_ids) < 80_000:
        filler_ids = filler_ids + filler_ids

    words = ["KESTREL", "COBALT", "ORCHID", "QUARTZ", "FALCON", "BASALT", "CIPHER", "PRISM",
             "VERTEX", "VECTOR", "MARBLE", "ZENITH", "TITAN", "COPPER", "SOLAR", "NEXUS"]

    def make_retrieval_task(seed: int, prefix_len: int, depth_frac: float, kind: str):
        rng = random.Random(seed)
        tags = [f"ENTRY-{rng.randint(1000, 9999)}" for _ in range(4)]
        while len(set(tags)) < 4:
            tags = [f"ENTRY-{rng.randint(1000, 9999)}" for _ in range(4)]
        codes = [f"{rng.choice(words)}-{rng.randint(10000, 99999)}" for _ in range(4)]

        # Identical record wording for target and ALL distractors!
        rec_strs = [f"\n[LOG] {tags[k]} => {codes[k]}\n" for k in range(4)]
        rec_ids = [tokenizer.encode(s, add_special_tokens=False) for s in rec_strs]

        start = (seed * 1997) % (len(filler_ids) - prefix_len - 500)
        base = list(filler_ids[start:start + prefix_len])

        # Place target at depth_frac (always >= 1536 tokens before end!), distractors spread around
        fracs = sorted([
            max(0.04, min(0.82, depth_frac)),
            max(0.06, min(0.84, (depth_frac + 0.22) % 0.80 + 0.05)),
            max(0.06, min(0.84, (depth_frac + 0.45) % 0.80 + 0.05)),
            max(0.06, min(0.84, (depth_frac + 0.67) % 0.80 + 0.05)),
        ])
        # Assign target to exact depth_frac slot
        target_slot = min(range(4), key=lambda i: abs(fracs[i] - depth_frac))
        order = [1, 2, 3]
        order.insert(target_slot, 0)  # index 0 is target (and index 1 for multi-needle)

        prefix = []
        cursor = 0
        target_pos = 0
        for frac, rec_i in zip(fracs, order):
            p = int(prefix_len * frac)
            p = max(cursor, min(p, prefix_len - 1536))
            prefix.extend(base[cursor:p])
            if rec_i == 0:
                target_pos = len(prefix)
            prefix.extend(rec_ids[rec_i])
            cursor = p
        prefix.extend(base[cursor:])
        prefix = prefix[:prefix_len]

        # Clean delimiter with NO trailing space -> assert exact token-ID prefix!
        if kind == "multi":
            q_str = (
                f"\n\nLookup the two [LOG] records above and reply on one line as `CODE1 / CODE2` "
                f"for {tags[0]} and {tags[1]}.\nResponse:\n"
            )
            ans_str = f"{codes[0]} / {codes[1]}"
        else:
            q_str = (
                f"\n\nLookup the [LOG] record above and reply with only the exact code for {tags[0]}.\n"
                f"Response:\n"
            )
            ans_str = codes[0]

        q_ids = tokenizer.encode(q_str, add_special_tokens=False)
        qa_ids = tokenizer.encode(q_str + ans_str, add_special_tokens=False)
        assert qa_ids[:len(q_ids)] == q_ids, f"Prefix assertion failed for seed {seed}!"
        ans_ids = qa_ids[len(q_ids):]
        return {
            "name": f"ret_{prefix_len}_{kind}_s{seed}",
            "prefix_len": prefix_len,
            "kind": kind,
            "target_pos": target_pos,
            "target_dist": prefix_len - target_pos,
            "prefix_ids": prefix,
            "question_ids": q_ids,
            "answer_ids": ans_ids,
            "answer_str": ans_str,
        }

    retrieval_tasks = []
    depths = [0.10, 0.20, 0.30, 0.42, 0.55, 0.65, 0.15, 0.38]
    kinds = ["single", "single", "single", "single", "single", "single", "multi", "multi"]
    seed_base = 1000
    for plen in (3072, 8192, 12288, 24576):
        for i in range(8):
            retrieval_tasks.append(make_retrieval_task(seed_base, plen, depths[i], kinds[i]))
            seed_base += 1

    return cal_docs, eval_docs, retrieval_tasks


def run_calibration(model, cal_docs: dict, chunk_size: int = 512):
    lm = getattr(model, "model", model)
    if hasattr(lm, "language_model"):
        lm = lm.language_model
    layers = lm.layers

    q_mom = {slot: torch.zeros((8, 128, 128), dtype=torch.float64) for slot in TARGET_SLOTS}
    q_cnt = {slot: 0 for slot in TARGET_SLOTS}
    stats = {}
    for phys in (11, 17):
        stats[phys] = {
            "count": 0,
            "sum_k_1d": torch.zeros((8, 384), dtype=torch.float64),
            "xtx_k_1d": torch.zeros((8, 384, 384), dtype=torch.float64),
            "sum_v_1d": torch.zeros((8, 384), dtype=torch.float64),
            "xtx_v_1d": torch.zeros((8, 384, 384), dtype=torch.float64),
            "sum_k_2d": torch.zeros((3072,), dtype=torch.float64),
            "xtx_k_2d": torch.zeros((3072, 3072), dtype=torch.float64),
            "sum_v_2d": torch.zeros((3072,), dtype=torch.float64),
            "xtx_v_2d": torch.zeros((3072, 3072), dtype=torch.float64),
        }

    pass_cnt = {11: 0, 17: 0}
    handles = []

    def make_hook(phys_idx):
        slots = TARGET_GROUPS[phys_idx]

        def fn(mod, inp, out):
            p = pass_cnt[phys_idx] % 3
            slot = slots[p]
            pass_cnt[phys_idx] += 1
            q = out.detach().to(torch.float32)
            B, Hq, T, dh = q.shape
            qg = q.view(B, 8, Hq // 8, T, dh).permute(1, 0, 2, 3, 4).reshape(8, -1, dh)
            q_mom[slot] += torch.einsum("hni,hnj->hij", qg, qg).to(torch.float64).cpu() / dh
            q_cnt[slot] += qg.shape[1]

        return fn

    for phys in (11, 17):
        attn = getattr(layers[phys], "self_attn", getattr(layers[phys], "attn", None))
        handles.append(attn.q_proj.register_forward_hook(make_hook(phys)))

    try:
        for name, ids in cal_docs.items():
            t0 = time.time()
            past = None
            pass_cnt[11] = 0
            pass_cnt[17] = 0
            for s in range(0, len(ids), chunk_size):
                inp = torch.tensor([ids[s:s + chunk_size]], dtype=torch.long, device=model.device)
                with torch.no_grad():
                    out = model(input_ids=inp, past_key_values=past, use_cache=True, logits_to_keep=1)
                past = out.past_key_values
                del out

            for phys, slots in TARGET_GROUPS.items():
                ks = [get_cache_kv(past, sl)[0][0].detach().to(torch.float32) for sl in slots]
                vs = [get_cache_kv(past, sl)[1][0].detach().to(torch.float32) for sl in slots]
                N = ks[0].shape[1]
                k_1d = torch.cat(ks, dim=-1).to(torch.float64)
                v_1d = torch.cat(vs, dim=-1).to(torch.float64)
                stats[phys]["sum_k_1d"] += k_1d.sum(dim=1).cpu()
                stats[phys]["xtx_k_1d"] += torch.einsum("hni,hnj->hij", k_1d, k_1d).cpu()
                stats[phys]["sum_v_1d"] += v_1d.sum(dim=1).cpu()
                stats[phys]["xtx_v_1d"] += torch.einsum("hni,hnj->hij", v_1d, v_1d).cpu()
                k_2d = torch.cat([k.permute(1, 0, 2).reshape(N, 1024) for k in ks], dim=-1).to(torch.float64)
                v_2d = torch.cat([v.permute(1, 0, 2).reshape(N, 1024) for v in vs], dim=-1).to(torch.float64)
                stats[phys]["sum_k_2d"] += k_2d.sum(dim=0).cpu()
                stats[phys]["xtx_k_2d"] += (k_2d.T @ k_2d).cpu()
                stats[phys]["sum_v_2d"] += v_2d.sum(dim=0).cpu()
                stats[phys]["xtx_v_2d"] += (v_2d.T @ v_2d).cpu()
                stats[phys]["count"] += N
            del past
            torch.cuda.empty_cache()
            print(f"[CAL] {name}: {len(ids)} tok in {time.time() - t0:.1f}s", flush=True)
    finally:
        for h in handles:
            h.remove()

    q_moments = {sl: q_mom[sl] / q_cnt[sl] for sl in TARGET_SLOTS}
    return stats, q_moments


def fit_all_codecs(stats, q_moments):
    bank = {
        "indep_3x": {},
        "lla_1d_ord_3x": {},
        "lla_1d_kq_3x": {},
        "lla_1d_kq_4x": {},
        "lla_1d_kq_6x_64_64": {},
        "lla_1d_kq_6x_48_80": {},
        "lla_1d_kq_6x_80_48": {},
        "lla_2d_ord_3x": {},
        "lla_2d_kq_3x": {},
        "lla_2d_ord_6x_512_512": {},
        "lla_2d_kq_6x_512_512": {},
        "lla_2d_kq_6x_384_640": {},
        "lla_2d_kq_6x_640_384": {},
    }
    cond_diag = {}
    for phys, slots in TARGET_GROUPS.items():
        st = stats[phys]
        N = st["count"]
        ck_ord, cv_ord, ck_kq, kp_ind, vp_ind = [], [], [], [], []
        for h in range(8):
            ck_ord.append(fit_svd_from_moments(N, st["sum_k_1d"][h], st["xtx_k_1d"][h], rank=128))
            cv_ord.append(fit_svd_from_moments(N, st["sum_v_1d"][h], st["xtx_v_1d"][h], rank=128))
            ck_kq.append(fit_block_kq_svd_from_moments(N, st["sum_k_1d"][h], st["xtx_k_1d"][h], [q_moments[s][h] for s in slots], rank=128))
            kp_h, vp_h = [], []
            for p_idx, pr in enumerate([43, 43, 42]):
                sl = slice(p_idx * 128, (p_idx + 1) * 128)
                kp_h.append(fit_svd_from_moments(N, st["sum_k_1d"][h, sl], st["xtx_k_1d"][h, sl, sl], rank=pr))
                vp_h.append(fit_svd_from_moments(N, st["sum_v_1d"][h, sl], st["xtx_v_1d"][h, sl, sl], rank=pr))
            kp_ind.append(kp_h)
            vp_ind.append(vp_h)

        # 24-block KQ-LLA-2D (ordered pass-major: [p0_h0..7, p1_h0..7, p2_h0..7])
        M_24 = [q_moments[s][h] for s in slots for h in range(8)]
        ck2_ord = fit_svd_from_moments(N, st["sum_k_2d"], st["xtx_k_2d"], rank=1024)
        cv2_ord = fit_svd_from_moments(N, st["sum_v_2d"], st["xtx_v_2d"], rank=1024)
        ck2_kq = fit_block_kq_svd_from_moments(N, st["sum_k_2d"], st["xtx_k_2d"], M_24, rank=1024)
        cond_diag[str(phys)] = {"kq_2d_max_block_cond": round(ck2_kq["max_block_cond"], 2)}

        bank["indep_3x"][phys] = {"k": kp_ind, "v": vp_ind}
        bank["lla_1d_ord_3x"][phys] = {"k": [trunc_codec(c, 128) for c in ck_ord], "v": [trunc_codec(c, 128) for c in cv_ord]}
        bank["lla_1d_kq_3x"][phys] = {"k": [trunc_codec(c, 128) for c in ck_kq], "v": [trunc_codec(c, 128) for c in cv_ord]}
        bank["lla_1d_kq_4x"][phys] = {"k": [trunc_codec(c, 96) for c in ck_kq], "v": [trunc_codec(c, 96) for c in cv_ord]}
        bank["lla_1d_kq_6x_64_64"][phys] = {"k": [trunc_codec(c, 64) for c in ck_kq], "v": [trunc_codec(c, 64) for c in cv_ord]}
        bank["lla_1d_kq_6x_48_80"][phys] = {"k": [trunc_codec(c, 48) for c in ck_kq], "v": [trunc_codec(c, 80) for c in cv_ord]}
        bank["lla_1d_kq_6x_80_48"][phys] = {"k": [trunc_codec(c, 80) for c in ck_kq], "v": [trunc_codec(c, 48) for c in cv_ord]}
        bank["lla_2d_ord_3x"][phys] = {"k": trunc_codec(ck2_ord, 1024), "v": trunc_codec(cv2_ord, 1024)}
        bank["lla_2d_kq_3x"][phys] = {"k": trunc_codec(ck2_kq, 1024), "v": trunc_codec(cv2_ord, 1024)}
        bank["lla_2d_ord_6x_512_512"][phys] = {"k": trunc_codec(ck2_ord, 512), "v": trunc_codec(cv2_ord, 512)}
        bank["lla_2d_kq_6x_512_512"][phys] = {"k": trunc_codec(ck2_kq, 512), "v": trunc_codec(cv2_ord, 512)}
        bank["lla_2d_kq_6x_384_640"][phys] = {"k": trunc_codec(ck2_kq, 384), "v": trunc_codec(cv2_ord, 640)}
        bank["lla_2d_kq_6x_640_384"][phys] = {"k": trunc_codec(ck2_kq, 640), "v": trunc_codec(cv2_ord, 384)}

    return bank, cond_diag


class NegInfPrefixMaskContext:
    """True -inf prefix-logit ablation ONLY on the 6 target FULL slots (11, 29, 41, 17, 35, 47)."""
    def __init__(self, model, prefix_len: int):
        self.model = model
        self.prefix_len = prefix_len
        self.handles = []

    def __enter__(self):
        lm = getattr(self.model, "model", self.model)
        if hasattr(lm, "language_model"):
            lm = lm.language_model
        layers = lm.layers

        def pre_hook(mod, args, kwargs):
            # Inkling2LoopFullAttention.forward(hidden_states, key_hidden_states, value_hidden_states, attention_mask, relative_distance, ...)
            hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
            rel_dist = kwargs.get("relative_distance", args[4] if len(args) > 4 else None)
            mask = kwargs.get("attention_mask", args[3] if len(args) > 3 else None)
            if mask is not None:
                m = mask.clone()
                m[..., :self.prefix_len] = torch.finfo(m.dtype).min
            elif hs is not None and rel_dist is not None:
                # Single-token decode passes attention_mask=None -> synthesize exact [B, 1, q_len, kv_len] mask!
                B = hs.shape[0]
                q_len, kv_len = rel_dist.shape[-2], rel_dist.shape[-1]
                m = torch.zeros((B, 1, q_len, kv_len), dtype=hs.dtype, device=hs.device)
                m[..., :self.prefix_len] = torch.finfo(m.dtype).min
            else:
                return args, kwargs
            if "attention_mask" in kwargs or len(args) <= 3:
                kwargs["attention_mask"] = m
            else:
                args = list(args)
                args[3] = m
                args = tuple(args)
            return args, kwargs

        for phys in (11, 17):
            attn = getattr(layers[phys], "self_attn", getattr(layers[phys], "attn", None))
            self.handles.append(attn.register_forward_pre_hook(pre_hook, with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()


def prefill_chunked(model, ids, chunk_size=512, online_seal_spec=None, bank=None):
    """If online_seal_spec is given, seals each completed chunk BEFORE running the next chunk!"""
    past = None
    for s in range(0, len(ids), chunk_size):
        e = min(len(ids), s + chunk_size)
        inp = torch.tensor([ids[s:e]], dtype=torch.long, device=model.device)
        with torch.no_grad():
            out = model(input_ids=inp, past_key_values=past, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        del out
        if online_seal_spec is not None:
            seal_cache_slice(past, online_seal_spec, bank, s, e, clone_tensors=False)
    return past


def greedy_retrieve(model, tokenizer, base_cache, task: dict, spec: dict, bank: dict, use_neg_inf: bool = False):
    """True free-running greedy decode after sealing prefix."""
    cache = copy.deepcopy(base_cache)
    plen = len(task["prefix_ids"])
    if not use_neg_inf:
        seal_cache_slice(cache, spec, bank, 0, plen, clone_tensors=False)

    ctx = NegInfPrefixMaskContext(model, plen) if use_neg_inf else None
    if ctx:
        ctx.__enter__()
    try:
        q_inp = torch.tensor([task["question_ids"]], dtype=torch.long, device=model.device)
        with torch.no_grad():
            out = model(input_ids=q_inp, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        nxt = int(out.logits[0, -1].argmax().item())
        gen_ids = [nxt]
        max_steps = len(task["answer_ids"]) + 3
        for _ in range(max_steps - 1):
            if nxt == tokenizer.eos_token_id:
                break
            with torch.no_grad():
                out = model(
                    input_ids=torch.tensor([[nxt]], dtype=torch.long, device=model.device),
                    past_key_values=cache, use_cache=True, logits_to_keep=1,
                )
            cache = out.past_key_values
            nxt = int(out.logits[0, -1].argmax().item())
            gen_ids.append(nxt)
    finally:
        if ctx:
            ctx.__exit__(None, None, None)
        del cache

    exact_id_match = (gen_ids[:len(task["answer_ids"])] == task["answer_ids"])
    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).splitlines()[0].strip()
    exact_str_match = (gen_text == task["answer_str"])
    return {
        "exact_id_match": exact_id_match,
        "exact_str_match": exact_str_match,
        "generated": gen_text[:64],
        "expected": task["answer_str"],
    }


def eval_online_protocol_c(model, base_cache, prefix_len: int, suffix_ids: list[int], spec: dict, bank: dict, stock_tf_logits=None, stock_free_ids=None):
    """
    Separates:
      1) Teacher-forced online KL (feeding IDENTICAL suffix_ids token-by-token, sealing each token after Pass 3!)
      2) Free-running greedy decode (feeding model's own argmax, sealing each token after Pass 3 -> first divergence!)
    """
    n_steps = len(suffix_ids) - 1
    # 1. Teacher-forced online
    c_tf = copy.deepcopy(base_cache)
    seal_cache_slice(c_tf, spec, bank, 0, prefix_len, clone_tensors=False)
    tf_logits = []
    cur_pos = prefix_len
    for i in range(n_steps):
        inp = torch.tensor([[suffix_ids[i]]], dtype=torch.long, device=model.device)
        with torch.no_grad():
            out = model(input_ids=inp, past_key_values=c_tf, use_cache=True, logits_to_keep=1)
        c_tf = out.past_key_values
        seal_cache_slice(c_tf, spec, bank, cur_pos, cur_pos + 1, clone_tensors=False)
        cur_pos += 1
        tf_logits.append(out.logits[0, -1].detach().to(torch.float32).cpu())
        del out
    tf_logits = torch.stack(tf_logits, dim=0)
    del c_tf

    # 2. Free-running greedy online
    c_fr = copy.deepcopy(base_cache)
    seal_cache_slice(c_fr, spec, bank, 0, prefix_len, clone_tensors=False)
    tok = suffix_ids[0]
    free_ids = []
    cur_pos = prefix_len
    for _ in range(n_steps):
        inp = torch.tensor([[tok]], dtype=torch.long, device=model.device)
        with torch.no_grad():
            out = model(input_ids=inp, past_key_values=c_fr, use_cache=True, logits_to_keep=1)
        c_fr = out.past_key_values
        seal_cache_slice(c_fr, spec, bank, cur_pos, cur_pos + 1, clone_tensors=False)
        cur_pos += 1
        tok = int(out.logits[0, -1].argmax().item())
        free_ids.append(tok)
        del out
    del c_fr

    metrics = {}
    if stock_tf_logits is not None:
        p_log = F.log_softmax(stock_tf_logits, dim=-1)
        q_log = F.log_softmax(tf_logits, dim=-1)
        kl = (p_log.exp() * (p_log - q_log)).sum(dim=-1)
        targets = torch.tensor(suffix_ids[1:], dtype=torch.long)
        nll_s = F.nll_loss(p_log, targets).item()
        nll_t = F.nll_loss(q_log, targets).item()
        first_diff = next((i for i, (a, b) in enumerate(zip(stock_free_ids, free_ids)) if a != b), n_steps)
        metrics = {
            "online_tf_kl_mean": round(float(kl.mean().item()), 5),
            "online_tf_kl_p95": round(float(torch.quantile(kl, 0.95).item()), 5),
            "online_tf_ppl_stock": round(math.exp(nll_s), 4),
            "online_tf_ppl_test": round(math.exp(nll_t), 4),
            "online_tf_top1": round(float((stock_tf_logits.argmax(-1) == tf_logits.argmax(-1)).float().mean().item()), 4),
            "free_first_diff": first_diff,
            "free_steps": n_steps,
        }
    return metrics, tf_logits, free_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/content/m1_eval_results.json")
    parser.add_argument("--codecs-out", default="/content/m1_codecs.pt")
    parser.add_argument("--chunk-size", type=int, default=512)
    args = parser.parse_args()

    t0 = time.time()
    import transformers
    from transformers import AutoTokenizer, Inkling2LoopForConditionalGeneration

    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / 1e9
    assert vram_gb >= 75.0, f"M1 requires >=75 GB VRAM (G4 96GB or A100 80GB) to avoid CPU offload! Got {vram_gb:.1f} GB"
    print(f"[M1 ENV] GPU={props.name} VRAM={vram_gb:.2f}GB torch={torch.__version__} transformers={transformers.__version__}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(REPO_ID, revision=REVISION)
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        REPO_ID, revision=REVISION, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="eager",
    ).eval()
    load_sec = time.time() - t0
    print(f"[LOAD] {load_sec:.1f}s | peak_alloc={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    cal_docs, eval_docs, retrieval_tasks = build_m1_corpora(tokenizer)

    # 1. Calibration + Fit All Codecs
    print("\n=== M1 PHASE 1: LONG-CONTEXT CALIBRATION (~18.4K TOKENS) ===", flush=True)
    stats, q_moments = run_calibration(model, cal_docs, chunk_size=args.chunk_size)
    bank, cond_diag = fit_all_codecs(stats, q_moments)
    torch.save({"bank": bank, "cond_diag": cond_diag}, args.codecs_out)
    print(f"[CODECS] Saved {len(bank)} codecs to {args.codecs_out} | cond={cond_diag}", flush=True)

    # Define the full mode registry (with exact KiB/tok FULL KV!)
    mode_specs = {
        "stock":                 ({"kind": "stock"}, 32.0000),
        "identity":              ({"kind": "identity"}, 32.0000),
        "mask_6slots_neg_inf":   ({"kind": "stock"}, 8.0000),
        "all8_fp8":              ({"kind": "raw_fp8_all8"}, 16.2500),
        "6slot_uint4_g128":      ({"kind": "raw_uint4_6slot", "group_size": 128}, 14.2813),
        "indep_pass_pca_3x":     ({"kind": "indep_pass_pca", "codec_key": "indep_3x"}, 16.0000),
        "final_pass_reuse":      ({"kind": "final_pass_reuse"}, 16.0000),
        "lla_1d_kq_3x_bf16":     ({"kind": "lla_1d", "codec_key": "lla_1d_kq_3x", "latent_quant": None}, 16.0000),
        "lla_1d_kq_4x_bf16":     ({"kind": "lla_1d", "codec_key": "lla_1d_kq_4x", "latent_quant": None}, 14.0000),
        "lla_1d_kq_3x_fp8":      ({"kind": "lla_1d", "codec_key": "lla_1d_kq_3x", "latent_quant": "e4m3fn"}, 12.0625),
        "lla_1d_kq_3x_uint4":    ({"kind": "lla_1d", "codec_key": "lla_1d_kq_3x", "latent_quant": "uint4_g128"}, 10.0938),
        "lla_1d_kq_6x_64_64":    ({"kind": "lla_1d", "codec_key": "lla_1d_kq_6x_64_64", "latent_quant": None}, 12.0000),
        "lla_1d_kq_6x_48_80":    ({"kind": "lla_1d", "codec_key": "lla_1d_kq_6x_48_80", "latent_quant": None}, 12.0000),
        "lla_1d_kq_6x_80_48":    ({"kind": "lla_1d", "codec_key": "lla_1d_kq_6x_80_48", "latent_quant": None}, 12.0000),
        "lla_2d_kq_3x_bf16":     ({"kind": "lla_2d", "codec_key": "lla_2d_kq_3x", "latent_quant": None}, 16.0000),
        "lla_2d_kq_6x_512_512":  ({"kind": "lla_2d", "codec_key": "lla_2d_kq_6x_512_512", "latent_quant": None}, 12.0000),
        "lla_2d_kq_6x_384_640":  ({"kind": "lla_2d", "codec_key": "lla_2d_kq_6x_384_640", "latent_quant": None}, 12.0000),
        "lla_2d_kq_6x_640_384":  ({"kind": "lla_2d", "codec_key": "lla_2d_kq_6x_640_384", "latent_quant": None}, 12.0000),
    }

    # 2. Protocol C: Online 64-Step Decode (eval_code + eval_math)
    print("\n=== M1 PHASE 2: PROTOCOL C (64-STEP ONLINE DECODE: TF KL + FREE GREEDY) ===", flush=True)
    online_summary = {}
    online_modes = [m for m in mode_specs if m not in ("stock", "mask_6slots_neg_inf")]
    for m in online_modes:
        online_summary[m] = {"kib_full": mode_specs[m][1], "tf_kls": [], "tf_p95s": [], "top1s": [], "first_diffs": []}

    for dname in ("eval_code", "eval_math"):
        ids = eval_docs[dname]
        pref, suff = ids[:2048], ids[2048:2113]  # 64 steps
        base_c = prefill_chunked(model, pref, chunk_size=args.chunk_size)
        _, st_tf_lg, st_free = eval_online_protocol_c(model, base_c, len(pref), suff, {"kind": "stock"}, bank)
        for m in online_modes:
            met, _, _ = eval_online_protocol_c(model, base_c, len(pref), suff, mode_specs[m][0], bank, st_tf_lg, st_free)
            online_summary[m]["tf_kls"].append(met["online_tf_kl_mean"])
            online_summary[m]["tf_p95s"].append(met["online_tf_kl_p95"])
            online_summary[m]["top1s"].append(met["online_tf_top1"])
            online_summary[m]["first_diffs"].append(met["free_first_diff"])
        del base_c
        torch.cuda.empty_cache()

    online_table = {}
    for m in online_modes:
        d = online_summary[m]
        online_table[m] = {
            "kib_full": d["kib_full"],
            "tf_kl_mean": round(float(np.mean(d["tf_kls"])), 5),
            "tf_kl_p95": round(float(np.mean(d["tf_p95s"])), 5),
            "tf_top1": round(float(np.mean(d["top1s"])), 4),
            "free_first_diff_min": min(d["first_diffs"]),
            "free_first_diff_mean": round(float(np.mean(d["first_diffs"])), 1),
        }
        r = online_table[m]
        print(f"  [ONLINE-64] {m:22s} ({r['kib_full']:7.3f} KiB) | KL={r['tf_kl_mean']:.5f} p95={r['tf_kl_p95']:.5f} | Top1={r['tf_top1']*100:.2f}% | first_diff={r['free_first_diff_mean']}/64", flush=True)

    # 3. 32-Needle Free-Running Greedy Retrieval (3K, 8K, 12K, 24K)
    print("\n=== M1 PHASE 3: 32-NEEDLE FREE-RUNNING GREEDY RETRIEVAL (3K, 8K, 12K, 24K) ===", flush=True)
    # Pick best unequal split at 6x from online KL before running 32-needle suite
    best_1d6 = min(["lla_1d_kq_6x_64_64", "lla_1d_kq_6x_48_80", "lla_1d_kq_6x_80_48"], key=lambda m: online_table[m]["tf_kl_mean"])
    best_2d6 = min(["lla_2d_kq_6x_512_512", "lla_2d_kq_6x_384_640", "lla_2d_kq_6x_640_384"], key=lambda m: online_table[m]["tf_kl_mean"])
    print(f"  [BEST 6x SPLITS BY ONLINE KL] 1D={best_1d6} | 2D={best_2d6}", flush=True)

    ret_modes = [
        "stock", "mask_6slots_neg_inf", "all8_fp8", "6slot_uint4_g128",
        "indep_pass_pca_3x", "final_pass_reuse",
        "lla_1d_kq_3x_bf16", "lla_1d_kq_4x_bf16", "lla_1d_kq_3x_fp8", "lla_1d_kq_3x_uint4",
        best_1d6, "lla_2d_kq_3x_bf16", best_2d6,
    ]
    ret_by_mode = {m: {"kib_full": mode_specs[m][1], "by_len": {str(l): [0, 0] for l in (3072, 8192, 12288, 24576)}, "tasks": []} for m in ret_modes}

    for idx_t, task in enumerate(retrieval_tasks):
        tp = time.time()
        plen = task["prefix_len"]
        # Use chunk_size=256 for 24K to keep eager attention peak memory well below 96 GB!
        cs = 256 if plen >= 24576 else args.chunk_size
        base_c = prefill_chunked(model, task["prefix_ids"], chunk_size=cs)
        for m in ret_modes:
            r = greedy_retrieve(model, tokenizer, base_c, task, mode_specs[m][0], bank, use_neg_inf=(m == "mask_6slots_neg_inf"))
            ret_by_mode[m]["tasks"].append({"name": task["name"], "plen": plen, "kind": task["kind"], **r})
            ret_by_mode[m]["by_len"][str(plen)][1] += 1
            ret_by_mode[m]["by_len"][str(plen)][0] += int(r["exact_str_match"])
        del base_c
        torch.cuda.empty_cache()
        if (idx_t + 1) % 4 == 0 or plen >= 24576:
            st_hit = ret_by_mode["stock"]["tasks"][-1]["exact_str_match"]
            print(f"  [RET {idx_t+1:2d}/32] {task['name']} ({time.time()-tp:.1f}s) | stock={st_hit} | peak_gb={torch.cuda.max_memory_allocated()/1e9:.1f}", flush=True)

    ret_summary = {}
    for m in ret_modes:
        bl = ret_by_mode[m]["by_len"]
        tot_h = sum(v[0] for v in bl.values())
        tot_n = sum(v[1] for v in bl.values())
        ret_summary[m] = {
            "kib_full": ret_by_mode[m]["kib_full"],
            "3072": f"{bl['3072'][0]}/{bl['3072'][1]}",
            "8192": f"{bl['8192'][0]}/{bl['8192'][1]}",
            "12288": f"{bl['12288'][0]}/{bl['12288'][1]}",
            "24576": f"{bl['24576'][0]}/{bl['24576'][1]}",
            "total": f"{tot_h}/{tot_n}",
            "pct": round(100.0 * tot_h / max(1, tot_n), 1),
        }
        s = ret_summary[m]
        print(f"  [SUMMARY] {m:22s} ({s['kib_full']:7.3f} KiB) | 3K={s['3072']} 8K={s['8192']} 12K={s['12288']} 24K={s['24576']} | TOTAL={s['total']} ({s['pct']}%)", flush=True)

    # 4. Deployed Chunk-by-Chunk Prefill Sealing Check on Top 3 Finalists (subset: 8 tasks across 3K/8K/12K/24K)
    print("\n=== M1 PHASE 4: CHUNK-BY-CHUNK PREFILL SEALING CHECK (FINALISTS) ===", flush=True)
    finalists = ["lla_1d_kq_3x_bf16", "lla_1d_kq_3x_fp8", best_2d6]
    chunk_tasks = [retrieval_tasks[i] for i in (0, 6, 8, 14, 16, 22, 24, 30)]  # 2 per length (1 single + 1 multi)
    chunk_check = {m: {"hits": 0, "total": len(chunk_tasks), "details": []} for m in finalists}
    for m in finalists:
        spec = mode_specs[m][0]
        for task in chunk_tasks:
            cs = 256 if task["prefix_len"] >= 24576 else args.chunk_size
            c_stream = prefill_chunked(model, task["prefix_ids"], chunk_size=cs, online_seal_spec=spec, bank=bank)
            r = greedy_retrieve(model, tokenizer, c_stream, task, {"kind": "stock"}, bank)  # already sealed!
            chunk_check[m]["hits"] += int(r["exact_str_match"])
            chunk_check[m]["details"].append({"name": task["name"], **r})
            del c_stream
            torch.cuda.empty_cache()
        print(f"  [CHUNK-SEAL] {m:22s}: {chunk_check[m]['hits']}/{chunk_check[m]['total']} exact", flush=True)

    elapsed = time.time() - t0
    out = {
        "meta": {
            "repo": REPO_ID, "revision": REVISION, "gpu": props.name,
            "vram_gb": round(vram_gb, 2), "torch": torch.__version__,
            "transformers": transformers.__version__, "load_sec": round(load_sec, 1),
            "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "elapsed_sec": round(elapsed, 1),
        },
        "cond_diag": cond_diag,
        "best_6x_splits": {"1d": best_1d6, "2d": best_2d6},
        "online_table": online_table,
        "retrieval_summary": ret_summary,
        "chunk_seal_check": chunk_check,
        "retrieval_detail": {m: ret_by_mode[m]["tasks"] for m in ret_modes},
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\n[M1 DONE] Saved {args.out} in {elapsed:.1f}s ({elapsed/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
