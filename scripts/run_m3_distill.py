#!/usr/bin/env python3
"""
Milestone 3 Runner: On-Policy Student-State Replay Codec Distillation (Zero Model Weights Updated!)

Freezes 100% of Inkling 2 Mini (26.4B params). Trains ONLY the tiny codec matrices (E, D, mu)
for blk.11 and blk.17 initialized from SVD/KQ-SVD at 6x compression:
  - Target A: Per-head LLA-1D 6x (r_K + r_V = 128, e.g. 64/64 — half head dim!)
  - Target B: Joint LLA-2D 6x (r_K + r_V = 1024, e.g. 512/512)

Anti-distribution-shift protocol (from GPT-6.2-Astra High review):
  1. Run SVD-initialized student (no grad) with deployed chunked sealing on calibration prompts;
     capture student Pass 1..3 (Q, pre-compression K/V, near-bias features, sink) for blk.11 & blk.17.
  2. Optimize ONLY (E_K, D_K, mu_K, E_V, D_V, mu_V) for 400 AdamW steps on sampled query rows against
     their FULL causal history using sink-inclusive attention-weight KL + attention-output MSE
     against the uncompressed local attention target on those exact student states.
  3. Re-evaluate the distilled codecs on the locked Milestone 1 32-needle suite & 64-step online decode!
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.codecs import TARGET_GROUPS, TARGET_SLOTS, get_cache_kv, seal_cache_slice
from scripts.run_m1_eval import (
    REPO_ID, REVISION, build_m1_corpora, eval_online_protocol_c, greedy_retrieve, prefill_chunked,
)

INV_SQRT_D = 1.0 / math.sqrt(128.0)


def capture_student_states(model, docs: dict, seal_spec: dict, bank: dict, chunk_size: int = 512):
    """
    Runs the student model (no grad) with deployed chunked sealing to capture on-policy
    (Q, raw K_1..3, raw V_1..3, sink) for blk.11 and blk.17 across calibration docs.
    """
    lm = getattr(model, "model", model)
    if hasattr(lm, "language_model"):
        lm = lm.language_model
    layers = lm.layers

    # Store per physical layer a list of doc bundles (kept compact in BF16 on CPU)
    captured = {11: [], 17: []}

    for dname, ids in docs.items():
        if len(ids) > 4096:
            ids = ids[:3072]  # keep fast & bounded for distillation replay
        doc_q = {s: [] for s in TARGET_SLOTS}
        doc_sink = {s: [] for s in TARGET_SLOTS}
        doc_k_raw = {s: [] for s in TARGET_SLOTS}
        doc_v_raw = {s: [] for s in TARGET_SLOTS}
        pass_cnt = {11: 0, 17: 0}
        handles = []

        def make_q_hook(phys):
            slots = TARGET_GROUPS[phys]
            def fn(m, i, o):
                s = slots[pass_cnt[phys] % 3]
                doc_q[s].append(o.detach().to(torch.bfloat16).cpu())
            return fn

        def make_sink_hook(phys):
            slots = TARGET_GROUPS[phys]
            def fn(m, i, o):
                s = slots[pass_cnt[phys] % 3]
                # sink_proj returns [B, T, 24] -> [B, 24, T]
                doc_sink[s].append(o.detach().transpose(1, 2).to(torch.bfloat16).cpu())
            return fn

        def make_kv_hook(phys, store):
            slots = TARGET_GROUPS[phys]
            def fn(m, i, o):
                s = slots[pass_cnt[phys] % 3]
                store[s].append(o.detach().to(torch.bfloat16).cpu())
            return fn

        def make_post_attn_hook(phys):
            def fn(m, i, o):
                pass_cnt[phys] += 1
            return fn

        for phys in (11, 17):
            attn = getattr(layers[phys], "self_attn", getattr(layers[phys], "attn", None))
            handles.append(attn.q_proj.register_forward_hook(make_q_hook(phys)))
            handles.append(attn.sink_proj.register_forward_hook(make_sink_hook(phys)))
            handles.append(attn.k_proj.register_forward_hook(make_kv_hook(phys, doc_k_raw)))
            handles.append(attn.v_proj.register_forward_hook(make_kv_hook(phys, doc_v_raw)))
            handles.append(attn.register_forward_hook(make_post_attn_hook(phys)))

        try:
            past = prefill_chunked(model, ids, chunk_size=chunk_size, online_seal_spec=seal_spec, bank=bank)
            del past
        finally:
            for h in handles:
                h.remove()

        for phys, slots in TARGET_GROUPS.items():
            captured[phys].append({
                "name": dname,
                "Q": [torch.cat(doc_q[s], dim=2)[0] for s in slots],        # 3x [24, N, 128]
                "sink": [torch.cat(doc_sink[s], dim=2)[0] for s in slots],  # 3x [24, N]
                "K": [torch.cat(doc_k_raw[s], dim=2)[0] for s in slots],    # 3x [8, N, 128]
                "V": [torch.cat(doc_v_raw[s], dim=2)[0] for s in slots],    # 3x [8, N, 128]
            })
        torch.cuda.empty_cache()

    return captured


def distill_1d_layer_codec(init_codec_phys: dict, bundles: list, steps: int = 350, lr: float = 2e-3, q_sample: int = 192):
    """
    Distill per-head (E_k, D_k, mu_k, E_v, D_v, mu_v) for one physical layer (8 KV heads)
    against exact sink-inclusive local attention KL + attention-output MSE on sampled query rows.
    """
    device = "cuda"
    # Pack 8 heads into batched Parameters: E_k [8, 384, rk], D_k [8, rk, 384], mu_k [8, 384]
    Ek = nn.Parameter(torch.stack([c["E"] for c in init_codec_phys["k"]], dim=0).to(device))
    Dk = nn.Parameter(torch.stack([c["D"] for c in init_codec_phys["k"]], dim=0).to(device))
    muk = nn.Parameter(torch.stack([c["mu"] for c in init_codec_phys["k"]], dim=0).to(device))
    Ev = nn.Parameter(torch.stack([c["E"] for c in init_codec_phys["v"]], dim=0).to(device))
    Dv = nn.Parameter(torch.stack([c["D"] for c in init_codec_phys["v"]], dim=0).to(device))
    muv = nn.Parameter(torch.stack([c["mu"] for c in init_codec_phys["v"]], dim=0).to(device))

    opt = torch.optim.AdamW([Ek, Dk, muk, Ev, Dv, muv], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    # Pre-move compact bundles to GPU (4 docs * 2.5K tokens is tiny: <150 MB!)
    gpu_bundles = []
    for b in bundles:
        K_stack = torch.cat([k.to(device=device, dtype=torch.float32) for k in b["K"]], dim=-1)  # [8, N, 384]
        V_stack = torch.cat([v.to(device=device, dtype=torch.float32) for v in b["V"]], dim=-1)
        Qs = [q.to(device=device, dtype=torch.float32).view(8, 3, -1, 128) for q in b["Q"]]  # 3x [8, 3, N, 128]
        sinks = [s.to(device=device, dtype=torch.float32).view(8, 3, -1) for s in b["sink"]]  # 3x [8, 3, N]
        gpu_bundles.append({"K_stack": K_stack, "V_stack": V_stack, "Qs": Qs, "sinks": sinks, "N": K_stack.shape[1]})

    rng = torch.Generator(device=device).manual_seed(42)
    loss_start, loss_end = None, None

    for step in range(steps):
        opt.zero_grad()
        b = gpu_bundles[step % len(gpu_bundles)]
        N = b["N"]
        # Sample query positions biased toward longer history (>256)
        q_idx = torch.randint(256, N, (q_sample,), generator=rng, device=device)
        causal_mask = torch.arange(N, device=device)[None, :] > q_idx[:, None]  # [Q, N] True = masked

        # Reconstruct K_hat, V_hat across all 8 heads simultaneously: [8, N, 384]
        K_hat = muk[:, None, :] + torch.bmm(torch.bmm(b["K_stack"] - muk[:, None, :], Ek), Dk)
        V_hat = muv[:, None, :] + torch.bmm(torch.bmm(b["V_stack"] - muv[:, None, :], Ev), Dv)

        total_loss = 0.0
        for p in range(3):
            sl = slice(p * 128, (p + 1) * 128)
            Kp_true = b["K_stack"][:, :, sl]    # [8, N, 128]
            Vp_true = b["V_stack"][:, :, sl]
            Kp_hat = K_hat[:, :, sl]
            Vp_hat = V_hat[:, :, sl]
            Qp = b["Qs"][p][:, :, q_idx, :]     # [8, 3, Q, 128]
            Sp = b["sinks"][p][:, :, q_idx]     # [8, 3, Q]

            # Exact teacher vs student logits with sink
            sc_t = torch.einsum("hgqd,hnd->hgqn", Qp, Kp_true) * INV_SQRT_D
            sc_s = torch.einsum("hgqd,hnd->hgqn", Qp, Kp_hat) * INV_SQRT_D
            sc_t = sc_t.masked_fill(causal_mask[None, None, :, :], -1e9)
            sc_s = sc_s.masked_fill(causal_mask[None, None, :, :], -1e9)
            lg_t = torch.cat([sc_t, Sp.unsqueeze(-1)], dim=-1)
            lg_s = torch.cat([sc_s, Sp.unsqueeze(-1)], dim=-1)

            logp_t = F.log_softmax(lg_t, dim=-1)
            logp_s = F.log_softmax(lg_s, dim=-1)
            p_t = logp_t.exp()
            p_s = logp_s.exp()

            kl_attn = (p_t * (logp_t - logp_s)).sum(dim=-1).mean()
            out_t = torch.einsum("hgqn,hnd->hgqd", p_t[..., :-1], Vp_true)
            out_s = torch.einsum("hgqn,hnd->hgqd", p_s[..., :-1], Vp_hat)
            mse_out = F.mse_loss(out_s, out_t)
            total_loss = total_loss + kl_attn + 2.0 * mse_out

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_([Ek, Dk, muk, Ev, Dv, muv], 1.0)
        opt.step()
        sched.step()
        if step == 0:
            loss_start = float(total_loss.item())
        loss_end = float(total_loss.item())

    out_k, out_v = [], []
    for h in range(8):
        out_k.append({"mu": muk[h].detach().cpu(), "E": Ek[h].detach().cpu(), "D": Dk[h].detach().cpu()})
        out_v.append({"mu": muv[h].detach().cpu(), "E": Ev[h].detach().cpu(), "D": Dv[h].detach().cpu()})
    return {"k": out_k, "v": out_v}, {"loss_start": round(loss_start, 5), "loss_end": round(loss_end, 5)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--codecs-in", default="/content/m1_codecs.pt")
    parser.add_argument("--m1-results", default="/content/m1_eval_results.json")
    parser.add_argument("--out", default="/content/m3_distill_results.json")
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()

    t0 = time.time()
    from transformers import AutoTokenizer, Inkling2LoopForConditionalGeneration
    m1 = json.loads(Path(args.m1_results).read_text())
    saved = torch.load(args.codecs_in, weights_only=False)
    bank = saved["bank"]
    best_1d6 = m1["best_6x_splits"]["1d"]

    tokenizer = AutoTokenizer.from_pretrained(REPO_ID, revision=REVISION)
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        REPO_ID, revision=REVISION, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="eager",
    ).eval()
    cal_docs, eval_docs, retrieval_tasks = build_m1_corpora(tokenizer)

    # On-policy student-state replay for best 1D 6x codec (r_K + r_V = 128, 12.00 KiB/tok!)
    print(f"\n=== M3: STUDENT-STATE REPLAY DISTILLATION FOR {best_1d6} ({args.steps} steps) ===", flush=True)
    init_spec = {"kind": "lla_1d", "codec_key": best_1d6, "latent_quant": None}
    bundles = capture_student_states(model, cal_docs, init_spec, bank, chunk_size=512)

    distilled_key = f"{best_1d6}_distilled"
    bank[distilled_key] = {}
    train_log = {}
    for phys in (11, 17):
        t_l = time.time()
        c_new, lg = distill_1d_layer_codec(bank[best_1d6][phys], bundles[phys], steps=args.steps)
        bank[distilled_key][phys] = c_new
        train_log[str(phys)] = {**lg, "sec": round(time.time() - t_l, 1)}
        print(f"  [DISTILL blk.{phys}] loss {lg['loss_start']:.5f} -> {lg['loss_end']:.5f} in {train_log[str(phys)]['sec']}s", flush=True)

    # Re-evaluate distilled codec on locked 64-step online decode + 32-needle free-running greedy retrieval!
    dist_spec = {"kind": "lla_1d", "codec_key": distilled_key, "latent_quant": None}
    online_kls, online_top1s, first_diffs = [], [], []
    for dname in ("eval_code", "eval_math"):
        ids = eval_docs[dname]
        pref, suff = ids[:2048], ids[2048:2113]
        base_c = prefill_chunked(model, pref, chunk_size=512)
        _, st_tf_lg, st_free = eval_online_protocol_c(model, base_c, len(pref), suff, {"kind": "stock"}, bank)
        met, _, _ = eval_online_protocol_c(model, base_c, len(pref), suff, dist_spec, bank, st_tf_lg, st_free)
        online_kls.append(met["online_tf_kl_mean"])
        online_top1s.append(met["online_tf_top1"])
        first_diffs.append(met["free_first_diff"])
        del base_c

    by_len = {str(l): [0, 0] for l in (3072, 8192, 12288, 24576)}
    tasks_out = []
    for task in retrieval_tasks:
        cs = 256 if task["prefix_len"] >= 24576 else 512
        base_c = prefill_chunked(model, task["prefix_ids"], chunk_size=cs)
        r = greedy_retrieve(model, tokenizer, base_c, task, dist_spec, bank)
        tasks_out.append({"name": task["name"], "plen": task["prefix_len"], **r})
        by_len[str(task["prefix_len"])][1] += 1
        by_len[str(task["prefix_len"])][0] += int(r["exact_str_match"])
        del base_c
        torch.cuda.empty_cache()

    tot_h = sum(v[0] for v in by_len.values())
    tot_n = sum(v[1] for v in by_len.values())
    res = {
        "target_codec": best_1d6,
        "distilled_key": distilled_key,
        "train_log": train_log,
        "online_64": {
            "tf_kl_mean": round(float(np.mean(online_kls)), 5),
            "tf_top1": round(float(np.mean(online_top1s)), 4),
            "free_first_diff_mean": round(float(np.mean(first_diffs)), 1),
        },
        "retrieval": {
            "3072": f"{by_len['3072'][0]}/{by_len['3072'][1]}",
            "8192": f"{by_len['8192'][0]}/{by_len['8192'][1]}",
            "12288": f"{by_len['12288'][0]}/{by_len['12288'][1]}",
            "24576": f"{by_len['24576'][0]}/{by_len['24576'][1]}",
            "total": f"{tot_h}/{tot_n}",
            "pct": round(100.0 * tot_h / max(1, tot_n), 1),
        },
        "elapsed_sec": round(time.time() - t0, 1),
        "tasks": tasks_out,
    }
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"[M3 DONE] {distilled_key}: online_KL={res['online_64']['tf_kl_mean']} | retrieval={res['retrieval']} in {res['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
