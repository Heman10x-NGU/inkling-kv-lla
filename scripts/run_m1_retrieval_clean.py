#!/usr/bin/env python3
"""
Milestone 1 Clean-Prompt Free-Running Retrieval Verification (N=32 across 3K, 8K, 12K, 24K).

Fixes the M1 Phase 3 raw-completion prompt failure (where stock scored 1/32 due to echoing
'[LOG] ENTRY-XXXX =>' or continuing Python stdlib code):
  1. Uses a 1-shot format anchor (ENTRY-0000 / ENTRY-0001 embedded in the same [LOG] format
     near the top of the document, queried at the bottom to lock exact output formatting with
     ZERO target leakage).
  2. Runs a 2-prompt stock-only dev smoke test (seeds 900, 901 at 3072 tokens, strictly disjoint
     from locked eval seeds 1000..1031) and asserts stock hits 2/2 before running the 32-task sweep!
  3. Evaluates 8 decisive modes on the locked 32-prompt suite (3072, 8192, 12288, 24576):
       stock, mask_6slots_neg_inf, indep_pass_pca_3x, all8_fp8, 6slot_uint4_g128,
       lla_1d_kq_3x_bf16, lla_1d_kq_3x_fp8, lla_1d_kq_3x_uint4
     plus deployed chunk-by-chunk prefill sealing on the two sub-FP8 finalists
     (lla_1d_kq_3x_fp8 at 12.06 KiB/tok and lla_1d_kq_3x_uint4 at 10.09 KiB/tok) across all 4 lengths.
"""
import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.codecs import (
    full_kv_kib_per_token,
    seal_cache_slice,
)
from scripts.run_m1_eval import (
    REPO_ID,
    REVISION,
    NegInfPrefixMaskContext,
    build_m1_corpora,
    prefill_chunked,
    run_calibration,
)


def build_clean_retrieval_tasks(tokenizer, filler_ids: list[int], seeds_by_len: list[tuple[int, int, float, str]], use_chat: bool = False):
    """
    Build retrieval tasks with 1-shot format anchor (zero target leakage, identical wording &
    codeword distribution for target and all distractors, target strictly >= 1536 tokens before query).
    """
    words = [
        "KESTREL", "COBALT", "ORCHID", "QUARTZ", "FALCON", "BASALT", "CIPHER", "PRISM",
        "VERTEX", "VECTOR", "MARBLE", "ZENITH", "TITAN", "COPPER", "SOLAR", "NEXUS",
    ]
    anchor_str = "\n[LOG] ENTRY-0000 => ALPHA-00000\n[LOG] ENTRY-0001 => BETA-11111\n"
    anchor_ids = tokenizer.encode(anchor_str, add_special_tokens=False)

    tasks = []
    for seed, prefix_len, depth_frac, kind in seeds_by_len:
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

        fracs = sorted([
            max(0.08, min(0.80, depth_frac)),
            max(0.08, min(0.82, (depth_frac + 0.22) % 0.74 + 0.08)),
            max(0.08, min(0.82, (depth_frac + 0.45) % 0.74 + 0.08)),
            max(0.08, min(0.82, (depth_frac + 0.67) % 0.74 + 0.08)),
        ])
        target_slot = min(range(4), key=lambda i: abs(fracs[i] - depth_frac))
        order = [1, 2, 3]
        order.insert(target_slot, 0)

        # Place the 1-shot format anchor at token ~64 so it is strictly outside SWA-1024 too
        prefix = list(base[:64]) + list(anchor_ids)
        cursor = 64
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

        if kind == "multi":
            q_str = (
                "\n\n### Exact [LOG] Lookup\n"
                "Query: ENTRY-0000 & ENTRY-0001 -> ALPHA-00000 / BETA-11111\n"
                f"Query: {tags[0]} & {tags[1]} ->"
            )
            ans_str = f" {codes[0]} / {codes[1]}"
        else:
            q_str = (
                "\n\n### Exact [LOG] Lookup\n"
                "Query: ENTRY-0000 -> ALPHA-00000\n"
                f"Query: {tags[0]} ->"
            )
            ans_str = f" {codes[0]}"

        q_ids = tokenizer.encode(q_str, add_special_tokens=False)
        qa_ids = tokenizer.encode(q_str + ans_str, add_special_tokens=False)
        assert qa_ids[:len(q_ids)] == q_ids, f"Prefix assertion failed for seed {seed}: {q_str!r}"
        ans_ids = qa_ids[len(q_ids):]

        tasks.append({
            "name": f"ret_{prefix_len}_{kind}_s{seed}",
            "prefix_len": prefix_len,
            "kind": kind,
            "target_pos": target_pos,
            "target_dist": prefix_len - target_pos,
            "prefix_ids": prefix,
            "question_ids": q_ids,
            "answer_ids": ans_ids,
            "answer_str": ans_str.strip(),
        })
    return tasks


def greedy_retrieve_fast(model, tokenizer, base_cache, task: dict, spec: dict, bank: dict, use_neg_inf: bool = False):
    """True free-running greedy decode after sealing prefix, stopping early at newline or EOS."""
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
            tok_txt = tokenizer.decode([nxt], skip_special_tokens=False)
            if "\n" in tok_txt and len(gen_ids) >= len(task["answer_ids"]):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/content/m1_retrieval_clean.json")
    args = parser.parse_args()

    t0 = time.time()
    from transformers import AutoTokenizer, Inkling2LoopForConditionalGeneration

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[HW] {gpu_name} | {vram_gb:.1f} GB VRAM", flush=True)
    assert vram_gb >= 75.0, f"Need >=75 GB VRAM to avoid CPU offload, got {vram_gb:.1f} GB"

    tokenizer = AutoTokenizer.from_pretrained(REPO_ID, revision=REVISION)
    t_load = time.time()
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        REPO_ID, revision=REVISION, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="eager",
    ).eval()
    load_sec = round(time.time() - t_load, 1)
    print(f"[LOAD] {load_sec}s | peak_alloc={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)

    # Reuse exact same calibration docs and filler corpus as M1!
    cal_docs, _, _ = build_m1_corpora(tokenizer)
    stdlib_dir = Path(os.__file__).parent
    filler_files = [stdlib_dir / f for f in ("asyncio/base_events.py", "urllib/request.py", "email/message.py", "configparser.py", "logging/__init__.py", "http/server.py") if (stdlib_dir / f).exists()]
    filler_text = "\n\n".join(p.read_text(errors="ignore") for p in filler_files)
    filler_ids = tokenizer.encode(filler_text, add_special_tokens=False)
    while len(filler_ids) < 80_000:
        filler_ids = filler_ids + filler_ids

    # 1. Fast 2-prompt DEV SMOKE TEST on stock BEFORE calibrating or running all 32 prompts!
    print("\n=== SMOKE TEST (2 DEV SEEDS @ 3072 ON STOCK) ===", flush=True)
    dev_specs = [(900, 3072, 0.25, "single"), (901, 3072, 0.35, "multi")]
    dev_tasks = build_clean_retrieval_tasks(tokenizer, filler_ids, dev_specs)
    dev_hits = 0
    for dt in dev_tasks:
        bc = prefill_chunked(model, dt["prefix_ids"], chunk_size=1024)
        r = greedy_retrieve_fast(model, tokenizer, bc, dt, {"kind": "stock"}, {})
        del bc
        print(f"  [SMOKE] {dt['name']}: exact_str={r['exact_str_match']} exact_id={r['exact_id_match']} | gen={r['generated']!r} | exp={r['expected']!r}", flush=True)
        dev_hits += int(r["exact_str_match"])
    if dev_hits < 2:
        raise RuntimeError(f"Stock failed dev smoke test ({dev_hits}/2)! Aborting before wasting GPU time.")
    print("  [SMOKE PASS] Stock hit 2/2 on dev seeds -> proceeding to calibration + locked 32-needle eval!", flush=True)

    # 2. Calibrate codecs on the exact same 18.4K M1 calibration corpus
    print("\n=== CALIBRATING CODECS (~18.4K TOKENS) ===", flush=True)
    bank, cond_diag = run_calibration(model, cal_docs, chunk_size=512)

    # 3. Build frozen 32-task retrieval suite (seeds 1000..1031, 8 per length at 3K, 8K, 12K, 24K)
    depths = [0.10, 0.20, 0.30, 0.42, 0.55, 0.65, 0.15, 0.38]
    kinds = ["single", "single", "single", "single", "single", "single", "multi", "multi"]
    eval_specs = []
    seed_base = 1000
    for plen in (3072, 8192, 12288, 24576):
        for i in range(8):
            eval_specs.append((seed_base, plen, depths[i], kinds[i]))
            seed_base += 1
    retrieval_tasks = build_clean_retrieval_tasks(tokenizer, filler_ids, eval_specs)

    modes = [
        ("stock",              {"kind": "stock"},                                                   32.000),
        ("mask_6slots_neg_inf",{"kind": "mask_neg_inf"},                                             8.000),
        ("indep_pass_pca_3x",  {"kind": "indep_pca", "codec_key": "indep_pass_pca_3x"},             16.000),
        ("all8_fp8",           {"kind": "all8_fp8"},                                                full_kv_kib_per_token("all8_fp8")),
        ("6slot_uint4_g128",   {"kind": "6slot_uint4"},                                             full_kv_kib_per_token("6slot_uint4")),
        ("lla_1d_kq_3x_bf16",  {"kind": "lla_1d", "codec_key": "lla_1d_kq_3x", "latent_quant": None},    full_kv_kib_per_token("lla_1d", 128, 128, None)),
        ("lla_1d_kq_3x_fp8",   {"kind": "lla_1d", "codec_key": "lla_1d_kq_3x", "latent_quant": "fp8"},   full_kv_kib_per_token("lla_1d", 128, 128, "fp8")),
        ("lla_1d_kq_3x_uint4", {"kind": "lla_1d", "codec_key": "lla_1d_kq_3x", "latent_quant": "uint4"}, full_kv_kib_per_token("lla_1d", 128, 128, "uint4")),
    ]

    print(f"\n=== LOCKED 32-NEEDLE FREE-RUNNING RETRIEVAL ({len(modes)} MODES x 32 TASKS) ===", flush=True)
    ret_results = {name: [] for name, _, _ in modes}
    for ti, task in enumerate(retrieval_tasks):
        t_task = time.time()
        cs = 256 if task["prefix_len"] >= 24576 else 1024
        base_cache = prefill_chunked(model, task["prefix_ids"], chunk_size=cs)
        for name, spec, _ in modes:
            res = greedy_retrieve_fast(
                model, tokenizer, base_cache, task, spec, bank,
                use_neg_inf=(spec["kind"] == "mask_neg_inf"),
            )
            ret_results[name].append({"name": task["name"], "plen": task["prefix_len"], "kind": task["kind"], "target_dist": task["target_dist"], **res})
        del base_cache
        torch.cuda.empty_cache()
        dt = time.time() - t_task
        s_ok = ret_results["stock"][-1]["exact_str_match"]
        fp8_ok = ret_results["lla_1d_kq_3x_fp8"][-1]["exact_str_match"]
        u4_ok = ret_results["lla_1d_kq_3x_uint4"][-1]["exact_str_match"]
        neg_ok = ret_results["mask_6slots_neg_inf"][-1]["exact_str_match"]
        print(
            f"  [RET {ti+1:2d}/32] {task['name']:24s} ({dt:4.1f}s) | stock={int(s_ok)} lla_fp8={int(fp8_ok)} lla_u4={int(u4_ok)} neg_inf={int(neg_ok)}",
            flush=True,
        )

    ret_summary = {}
    for name, _, kib in modes:
        rows = ret_results[name]
        by_len = {}
        for plen in (3072, 8192, 12288, 24576):
            sub = [r for r in rows if r["plen"] == plen]
            by_len[str(plen)] = f"{sum(r['exact_str_match'] for r in sub)}/{len(sub)}"
        tot_str = sum(r["exact_str_match"] for r in rows)
        tot_id = sum(r["exact_id_match"] for r in rows)
        ret_summary[name] = {
            "kib_full": round(kib, 4),
            **by_len,
            "total": f"{tot_str}/{len(rows)}",
            "exact_id_total": f"{tot_id}/{len(rows)}",
            "pct": round(100.0 * tot_str / len(rows), 1),
        }
        print(
            f"  [SUMMARY] {name:20s} ({kib:6.3f} KiB) | 3K={by_len['3072']} 8K={by_len['8192']} 12K={by_len['12288']} 24K={by_len['24576']} | TOTAL={tot_str}/{len(rows)} ({ret_summary[name]['pct']:.1f}%) exact_id={tot_id}/{len(rows)}",
            flush=True,
        )

    # 4. Deployed chunk-by-chunk prefill sealing on the 2 sub-FP8 finalists across all 4 lengths (8 prompts)
    print("\n=== CHUNK-BY-CHUNK PREFILL SEALING CHECK (SUB-FP8 FINALISTS, 8 TASKS) ===", flush=True)
    chunk_tasks = [retrieval_tasks[i] for i in (0, 6, 8, 14, 16, 22, 24, 30)]  # 1 single + 1 multi at each of 3K, 8K, 12K, 24K
    chunk_finalists = [
        ("lla_1d_kq_3x_fp8",   {"kind": "lla_1d", "codec_key": "lla_1d_kq_3x", "latent_quant": "fp8"}),
        ("lla_1d_kq_3x_uint4", {"kind": "lla_1d", "codec_key": "lla_1d_kq_3x", "latent_quant": "uint4"}),
    ]
    chunk_check = {}
    for fname, fspec in chunk_finalists:
        hits = 0
        id_hits = 0
        details = []
        for task in chunk_tasks:
            cs = 256 if task["prefix_len"] >= 24576 else 512
            sealed_cache = prefill_chunked(model, task["prefix_ids"], chunk_size=cs, online_seal_spec=fspec, bank=bank)
            res = greedy_retrieve_fast(model, tokenizer, sealed_cache, task, {"kind": "stock"}, bank)
            del sealed_cache
            torch.cuda.empty_cache()
            hits += int(res["exact_str_match"])
            id_hits += int(res["exact_id_match"])
            details.append({"name": task["name"], "plen": task["prefix_len"], "kind": task["kind"], **res})
        chunk_check[fname] = {"hits": hits, "exact_id_hits": id_hits, "total": len(chunk_tasks), "details": details}
        print(f"  [CHUNK-SEAL] {fname:20s}: {hits}/{len(chunk_tasks)} exact_str ({id_hits}/{len(chunk_tasks)} exact_id)", flush=True)

    out_obj = {
        "meta": {
            "repo": REPO_ID,
            "revision": REVISION,
            "gpu": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "torch": torch.__version__,
            "prompt_format": "1-shot [LOG] ENTRY-0000 anchor + Query: ENTRY-XXXX ->",
            "smoke_test_stock": f"{dev_hits}/2",
            "load_sec": load_sec,
            "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "cond_diag": cond_diag,
        "retrieval_summary": ret_summary,
        "chunk_seal_check": chunk_check,
        "retrieval_detail": ret_results,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    print(f"\n[CLEAN RETRIEVAL DONE] Saved {args.out} in {out_obj['meta']['elapsed_sec']}s ({out_obj['meta']['elapsed_sec']/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
