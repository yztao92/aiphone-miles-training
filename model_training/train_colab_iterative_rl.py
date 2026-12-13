#!/usr/bin/env python3
"""
Colab Single-GPU Time-Sliced Full-Dataset Iterative GRPO Trainer (SGLang + BF16 LoRA)
=====================================================================================

Designed to sweep ALL 70,504 `miles_global_v3/rl_train.jsonl` prompts on a single
80GB GPU (e.g., Colab H100) without ever sharing VRAM between rollout and training:

  Each Round k in 1..N (default N=5 rounds, ~14,100 stratified prompts/round):
    Phase A (`--mode rollout`, runs in isolated SGLang Python subprocess):
      - Loads current BF16 model exclusively on GPU via SGLang (RadixAttention +
        fused MoE kernels + continuous batching).
      - Generates G=4 trajectories per prompt via exact `input_ids` (100% token
        parity with `apply_chat_ids`), scores every trajectory with
        `model_training/miles_reward.py`, filters zero/tiny-variance groups,
        and writes compact `active_rollouts.jsonl`.
      - Process exits -> OS reclaims 100% of GPU VRAM.

    Phase B (`--mode train`, runs in system PyTorch/PEFT subprocess):
      - Loads current BF16 model + fresh LoRA adapter (zero-initialized B ->
        exact identity at step 0, so ref_lp == old_lp in a single no-grad pass).
      - Trains Large-Batch DAPO-Clipped GRPO (`prompts_per_step=32` active
        prompts = 128 trajectories per AdamW step, Schulman unbiased k3 KL
        regularization, constant ~50.7 GB VRAM via 1-seq micro-backward).
      - Saves compact LoRA adapter and merges losslessly into BF16 on CPU RAM.
      - Process exits -> OS reclaims 100% of GPU VRAM.

    Phase C (`--mode eval`, runs in SGLang subprocess):
      - Greedy-evaluates BOTH the exact 64-task `rl_smoke_128.jsonl` benchmark
        (apples-to-apples vs Base/SFT/DPO) AND a stratified 512-task `rl_val.jsonl`
        validation set.
      - Strict non-degrading hill-climbing: promotes candidate only if primary
        validation reward >= best_score; frees unused 45 GB candidate weights
        immediately to keep disk usage safe on Colab.
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model_training.train_colab_miles_v3 import (
    _cosine_lr,
    append_jsonl,
    clean_generated_completion,
    completion_token_logprobs,
    discover_lora_target_modules,
    encode_grpo_prompt_row,
    gpu_mem_gb,
    load_jsonl,
    merge_and_export_bf16,
    save_lora_checkpoint,
    score_grpo_completion,
    stratified_sample_rl_rows,
)

LOG = logging.getLogger("colab_iter_rl")


# ---------------------------------------------------------------------------
# Pure-Python Offline-Testable Helpers
# ---------------------------------------------------------------------------


def partition_rl_rows_stratified(
    rows: Sequence[Dict[str, Any]],
    num_rounds: int,
    seed: int = 42,
) -> List[List[Dict[str, Any]]]:
    """
    Deterministically partitions ALL `rows` into `num_rounds` disjoint shards while
    preserving exact `bucket::subtype` ratios across every round.
    Union of all shards == all input rows (zero drops, zero overlap).
    """
    if num_rounds <= 0:
        raise ValueError(f"num_rounds must be >= 1, got {num_rounds}")
    if num_rounds == 1:
        out = list(rows)
        random.Random(seed).shuffle(out)
        return [out]

    rng = random.Random(seed)
    by_key: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        meta = r.get("metadata") or {}
        key = f"{meta.get('bucket', 'unk')}::{meta.get('subtype', 'unk')}"
        by_key[key].append(r)

    shards: List[List[Dict[str, Any]]] = [[] for _ in range(num_rounds)]
    rr_offset = 0
    for key in sorted(by_key.keys()):
        pool = list(by_key[key])
        rng.shuffle(pool)
        for item in pool:
            shards[rr_offset % num_rounds].append(item)
            rr_offset += 1

    for i, shard in enumerate(shards):
        random.Random(seed + 1009 + i).shuffle(shard)
    return shards


def compute_clean_group_advantages(
    rewards: Sequence[float],
    min_spread: float = 0.05,
    std_floor: float = 0.15,
    adv_clip: float = 4.0,
) -> Tuple[List[float], bool]:
    """
    Dr. GRPO / DAPO-style clean group advantage normalization:
      - Drops zero/tiny-spread groups (`max(r) - min(r) < min_spread`) so ties
        never inject noisy updates.
      - Floors std denominator at `std_floor` so small reward gaps do not explode
        gradients.
      - Clamps normalized advantages to `[-adv_clip, adv_clip]`.
    """
    n = len(rewards)
    if n < 2:
        return [0.0] * n, False
    r_max = max(rewards)
    r_min = min(rewards)
    if (r_max - r_min) < min_spread:
        return [0.0] * n, False
    mean_r = sum(rewards) / float(n)
    var = sum((r - mean_r) ** 2 for r in rewards) / float(n)
    denom = max(math.sqrt(var), std_floor)
    advs = [max(-adv_clip, min(adv_clip, (r - mean_r) / denom)) for r in rewards]
    return advs, True


def extract_completion_token_ids(
    gen_out: Dict[str, Any],
    tokenizer: Any,
    eos_id: Optional[int],
    pad_id: Optional[int],
) -> Tuple[List[int], str]:
    """
    Extracts exact completion token IDs and cleaned text from an SGLang output dict.
    Prefers exact `output_ids` when returned by SGLang; otherwise re-encodes raw
    `text` with `add_special_tokens=False` and restores trailing EOS if stopped.
    """
    raw_text = str(gen_out.get("text") or "")
    meta = gen_out.get("meta_info") or {}
    out_ids = gen_out.get("output_ids")
    if out_ids is None:
        out_ids = meta.get("output_ids")

    if isinstance(out_ids, list) and len(out_ids) > 0:
        comp_ids = [int(t) for t in out_ids]
    else:
        comp_ids = [int(t) for t in tokenizer.encode(raw_text, add_special_tokens=False)]
        finish = meta.get("finish_reason")
        finish_type = finish.get("type") if isinstance(finish, dict) else str(finish or "")
        if eos_id is not None and finish_type == "stop":
            if not comp_ids or comp_ids[-1] != eos_id:
                comp_ids.append(int(eos_id))

    if not comp_ids:
        fallback_tok = eos_id if eos_id is not None else (pad_id if pad_id is not None else 0)
        comp_ids = [int(fallback_tok)]

    clean_text = clean_generated_completion(raw_text, tokenizer)
    return comp_ids, clean_text


def build_active_group_records(
    prompt_items: Sequence[Dict[str, Any]],
    grouped_outputs: Sequence[Sequence[Dict[str, Any]]],
    tokenizer: Any,
    min_spread: float = 0.05,
    std_floor: float = 0.15,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Scores all rollout groups via `miles_reward.py` (`score_grpo_completion`),
    computes clean advantages, and returns `(active_records, stats)`.
    """
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)

    active_records: List[Dict[str, Any]] = []
    all_rewards: List[float] = []
    bucket_rewards: Dict[str, List[float]] = collections.defaultdict(list)
    bucket_active: Dict[str, int] = collections.Counter()
    bucket_total: Dict[str, int] = collections.Counter()

    for item, grp_outs in zip(prompt_items, grouped_outputs):
        bucket = item["bucket"]
        bucket_total[bucket] += 1
        grp_comp_ids: List[List[int]] = []
        grp_rewards: List[float] = []
        for out in grp_outs:
            c_ids, clean_txt = extract_completion_token_ids(out, tokenizer, eos_id, pad_id)
            sc = score_grpo_completion(clean_txt, item)
            grp_comp_ids.append(c_ids)
            grp_rewards.append(sc)
            all_rewards.append(sc)
            bucket_rewards[bucket].append(sc)

        advs, has_var = compute_clean_group_advantages(
            grp_rewards, min_spread=min_spread, std_floor=std_floor
        )
        if has_var:
            bucket_active[bucket] += 1
            active_records.append(
                {
                    "prompt_ids": item["prompt_ids"],
                    "bucket": bucket,
                    "subtype": item.get("subtype", "unknown"),
                    "trajectories": [
                        {
                            "comp_ids": c_ids,
                            "adv": round(float(adv), 6),
                            "reward": round(float(r), 4),
                        }
                        for c_ids, adv, r in zip(grp_comp_ids, advs, grp_rewards)
                    ],
                }
            )

    n_prompts = len(prompt_items)
    stats: Dict[str, Any] = {
        "total_prompts": n_prompts,
        "active_groups": len(active_records),
        "active_rate": round(len(active_records) / max(1, n_prompts), 4),
        "total_trajectories": len(all_rewards),
        "active_trajectories": sum(len(rec["trajectories"]) for rec in active_records),
        "mean_reward": round(sum(all_rewards) / max(1, len(all_rewards)), 4),
        "bucket_mean_reward": {
            b: round(sum(arr) / max(1, len(arr)), 4)
            for b, arr in sorted(bucket_rewards.items())
        },
        "bucket_active_groups": dict(sorted(bucket_active.items())),
        "bucket_total_prompts": dict(sorted(bucket_total.items())),
    }
    return active_records, stats


def compute_grpo_loss_terms(
    new_lp: Any,
    old_lp: Any,
    ref_lp: Any,
    adv: float,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    kl_coef: float = 0.04,
) -> Tuple[Any, Any, Any, float]:
    """
    DAPO asymmetric clipped policy-gradient loss + unbiased Schulman k3 KL penalty.
    Returns `(total_loss, pg_loss, kl_val, clip_frac)`.
    """
    import torch

    log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    surr1 = ratio * float(adv)
    surr2 = clipped_ratio * float(adv)
    pg_loss = -torch.minimum(surr1, surr2).mean()

    clipped_mask = ((ratio < (1.0 - eps_low)) & (adv < 0.0)) | (
        (ratio > (1.0 + eps_high)) & (adv > 0.0)
    )
    clip_frac = float(clipped_mask.float().mean().item())

    if kl_coef > 0.0 and ref_lp is not None:
        delta = (ref_lp - new_lp).clamp(-20.0, 20.0)
        kl = (torch.exp(delta) - delta - 1.0).mean()
        total_loss = pg_loss + float(kl_coef) * kl
    else:
        kl = torch.zeros((), dtype=new_lp.dtype, device=new_lp.device)
        total_loss = pg_loss

    return total_loss, pg_loss, kl, clip_frac


# ---------------------------------------------------------------------------
# Phase A & Phase C: SGLang Offline High-Throughput Rollout & Eval
# ---------------------------------------------------------------------------


def _boot_sglang_engine(model_path: Path, mem_fraction: float, context_len: int) -> Any:
    import sglang as sgl

    LOG.info(
        "[sglang] Booting Engine(model=%s, bf16, mem_frac=%.2f, ctx=%d)...",
        model_path,
        mem_fraction,
        context_len,
    )
    t0 = time.time()
    engine = sgl.Engine(
        model_path=str(model_path),
        dtype="bfloat16",
        mem_fraction_static=mem_fraction,
        context_length=context_len,
        disable_cuda_graph=False,
    )
    LOG.info("[sglang] Engine ready in %.1fs", time.time() - t0)
    return engine


def _sglang_eval_items(
    engine: Any,
    tokenizer: Any,
    eval_items: Sequence[Dict[str, Any]],
    max_new_tokens: int,
    chunk_size: int = 256,
) -> Dict[str, Any]:
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    scores_all: List[float] = []
    by_bucket: Dict[str, List[float]] = collections.defaultdict(list)
    sampling_params = {
        "temperature": 0.0,
        "max_new_tokens": max_new_tokens,
        "skip_special_tokens": False,
    }
    t0 = time.time()
    for start in range(0, len(eval_items), chunk_size):
        chunk = eval_items[start : start + chunk_size]
        outs = engine.generate(
            input_ids=[x["prompt_ids"] for x in chunk],
            sampling_params=sampling_params,
        )
        for item, out in zip(chunk, outs):
            _, clean_txt = extract_completion_token_ids(out, tokenizer, eos_id, pad_id)
            sc = score_grpo_completion(clean_txt, item)
            scores_all.append(sc)
            by_bucket[item["bucket"]].append(sc)
    dt = time.time() - t0
    res: Dict[str, Any] = {
        "eval_n": len(scores_all),
        "mean_reward": round(sum(scores_all) / max(1, len(scores_all)), 4),
        "elapsed_s": round(dt, 2),
    }
    for b, arr in sorted(by_bucket.items()):
        res[f"reward_{b}"] = round(sum(arr) / max(1, len(arr)), 4)
    return res


def run_mode_eval(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path))
    raw_64 = load_jsonl(
        args.data_dir / "rl_smoke_128.jsonl",
        limit=16 if args.dry_run_smoke else args.eval_smoke_samples,
    )
    items_64 = [
        x
        for r in raw_64
        if (x := encode_grpo_prompt_row(r, tokenizer, max_prompt_len=args.max_prompt_len)) is not None
    ]

    items_val: List[Dict[str, Any]] = []
    val_path = args.data_dir / "rl_val.jsonl"
    if val_path.exists() and args.eval_val_samples > 0:
        raw_val = load_jsonl(val_path)
        sub_val = stratified_sample_rl_rows(
            raw_val,
            max_samples=24 if args.dry_run_smoke else args.eval_val_samples,
            seed=args.seed + 777,
        )
        items_val = [
            x
            for r in sub_val
            if (x := encode_grpo_prompt_row(r, tokenizer, max_prompt_len=args.max_prompt_len))
            is not None
        ]

    engine = _boot_sglang_engine(args.model_path, args.sglang_mem_fraction, args.sglang_context_len)
    try:
        ev64 = _sglang_eval_items(engine, tokenizer, items_64, args.max_new_tokens)
        LOG.info("[eval] smoke64=%s", ev64)
        ev_val = (
            _sglang_eval_items(engine, tokenizer, items_val, args.max_new_tokens)
            if items_val
            else None
        )
        if ev_val is not None:
            LOG.info("[eval] val512=%s", ev_val)
    finally:
        engine.shutdown()

    payload = {
        "model_path": str(args.model_path),
        "eval64": ev64,
        "eval_val": ev_val,
        "primary_reward": (ev_val["mean_reward"] if ev_val is not None else ev64["mean_reward"]),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    args.eval_out.parent.mkdir(parents=True, exist_ok=True)
    args.eval_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    LOG.info("[eval] Saved eval results to %s", args.eval_out)
    return 0


def run_mode_rollout(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    round_dir = args.round_dir
    round_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path))

    if args.dry_run_smoke:
        raw_rows = load_jsonl(args.data_dir / "rl_smoke_128.jsonl", limit=32)
        shard_rows = partition_rl_rows_stratified(raw_rows, args.num_rounds, seed=args.seed)[
            args.round_idx - 1
        ]
    else:
        raw_rows = load_jsonl(args.data_dir / "rl_train.jsonl")
        shards = partition_rl_rows_stratified(raw_rows, args.num_rounds, seed=args.seed)
        shard_rows = shards[args.round_idx - 1]
        if args.max_prompts_per_round is not None and args.max_prompts_per_round > 0:
            shard_rows = shard_rows[: args.max_prompts_per_round]

    t_enc = time.time()
    prompt_items: List[Dict[str, Any]] = []
    skipped_long = 0
    for r in shard_rows:
        item = encode_grpo_prompt_row(r, tokenizer, max_prompt_len=args.max_prompt_len)
        if item is None:
            skipped_long += 1
        else:
            prompt_items.append(item)
    LOG.info(
        "[rollout r%d/%d] Encoded %d prompts (skipped_over_%d=%d) in %.1fs",
        args.round_idx,
        args.num_rounds,
        len(prompt_items),
        args.max_prompt_len,
        skipped_long,
        time.time() - t_enc,
    )
    if not prompt_items:
        raise RuntimeError(f"Round {args.round_idx} has 0 valid prompts after encoding.")

    G = args.group_size
    chunk_prompts = 16 if args.dry_run_smoke else args.rollout_chunk_prompts
    sampling_params = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "skip_special_tokens": False,
    }

    rollout_file = round_dir / "active_rollouts.jsonl"
    if rollout_file.exists():
        rollout_file.unlink()

    engine = _boot_sglang_engine(args.model_path, args.sglang_mem_fraction, args.sglang_context_len)
    total_active = 0
    total_active_trajs = 0
    all_rewards_sum = 0.0
    all_rewards_n = 0
    bucket_rewards_sum: Dict[str, float] = collections.defaultdict(float)
    bucket_rewards_n: Dict[str, int] = collections.defaultdict(int)
    bucket_active: Dict[str, int] = collections.Counter()
    bucket_total: Dict[str, int] = collections.Counter()
    t_gen_start = time.time()

    try:
        n_total = len(prompt_items)
        with rollout_file.open("w", encoding="utf-8") as fout:
            for start in range(0, n_total, chunk_prompts):
                chunk = prompt_items[start : start + chunk_prompts]
                # Repeat each prompt G times consecutively so SGLang RadixAttention
                # shares the prompt KV cache across all G samples.
                expanded_ids = [item["prompt_ids"] for item in chunk for _ in range(G)]
                t_c = time.time()
                raw_outs = engine.generate(input_ids=expanded_ids, sampling_params=sampling_params)
                dt_c = time.time() - t_c

                grouped_outs = [raw_outs[i * G : (i + 1) * G] for i in range(len(chunk))]
                active_recs, c_stats = build_active_group_records(
                    chunk,
                    grouped_outs,
                    tokenizer,
                    min_spread=args.min_reward_spread,
                    std_floor=args.std_floor,
                )
                for rec in active_recs:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()

                total_active += c_stats["active_groups"]
                total_active_trajs += c_stats["active_trajectories"]
                n_r = c_stats["total_trajectories"]
                all_rewards_sum += c_stats["mean_reward"] * n_r
                all_rewards_n += n_r
                for b, cnt in c_stats["bucket_total_prompts"].items():
                    bucket_total[b] += cnt
                    bucket_active[b] += c_stats["bucket_active_groups"].get(b, 0)
                    b_trajs = cnt * G
                    bucket_rewards_sum[b] += c_stats["bucket_mean_reward"].get(b, 0.0) * b_trajs
                    bucket_rewards_n[b] += b_trajs

                done = start + len(chunk)
                elapsed = time.time() - t_gen_start
                pps = done / max(elapsed, 1e-6)
                eta_m = (n_total - done) / max(pps, 1e-6) / 60.0
                LOG.info(
                    "[rollout r%d/%d] %d/%d prompts | chunk=%.1fs (%.1f p/s, %.1f seq/s) | "
                    "active=%d/%d (%.1f%%) | mean_r=%.4f | ETA %.1fm",
                    args.round_idx,
                    args.num_rounds,
                    done,
                    n_total,
                    dt_c,
                    len(chunk) / max(dt_c, 1e-6),
                    len(expanded_ids) / max(dt_c, 1e-6),
                    total_active,
                    done,
                    100.0 * total_active / max(1, done),
                    all_rewards_sum / max(1, all_rewards_n),
                    eta_m,
                )
    finally:
        engine.shutdown()

    total_elapsed = time.time() - t_gen_start
    stats = {
        "round_idx": args.round_idx,
        "num_rounds": args.num_rounds,
        "model_path": str(args.model_path),
        "total_prompts": len(prompt_items),
        "skipped_long": skipped_long,
        "group_size": G,
        "active_groups": total_active,
        "active_rate": round(total_active / max(1, len(prompt_items)), 4),
        "active_trajectories": total_active_trajs,
        "mean_reward": round(all_rewards_sum / max(1, all_rewards_n), 4),
        "bucket_mean_reward": {
            b: round(bucket_rewards_sum[b] / max(1, bucket_rewards_n[b]), 4)
            for b in sorted(bucket_total.keys())
        },
        "bucket_active_groups": dict(sorted(bucket_active.items())),
        "bucket_total_prompts": dict(sorted(bucket_total.items())),
        "elapsed_s": round(total_elapsed, 1),
        "prompts_per_s": round(len(prompt_items) / max(total_elapsed, 1e-6), 2),
    }
    (round_dir / "rollout_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    LOG.info("[rollout r%d/%d] DONE: %s", args.round_idx, args.num_rounds, stats)
    return 0


# ---------------------------------------------------------------------------
# Phase B: Large-Batch Clipped GRPO LoRA Training + CPU BF16 Merge
# ---------------------------------------------------------------------------


def run_mode_train(args: argparse.Namespace) -> int:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    round_dir = args.round_dir
    rollout_file = round_dir / "active_rollouts.jsonl"
    active_groups = load_jsonl(rollout_file)
    if args.max_active_groups is not None and args.max_active_groups > 0:
        active_groups = active_groups[: args.max_active_groups]

    LOG.info(
        "[train r%d/%d] Loaded %d active groups (%d trajectories) from %s",
        args.round_idx,
        args.num_rounds,
        len(active_groups),
        sum(len(g["trajectories"]) for g in active_groups),
        rollout_file,
    )
    if not active_groups:
        raise RuntimeError(f"Round {args.round_idx} has 0 active groups to train on.")

    torch.manual_seed(args.seed + args.round_idx)
    random.seed(args.seed + args.round_idx)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    LOG.info("[train r%d/%d] Loading BF16 model: %s", args.round_idx, args.num_rounds, args.model_path)
    base_model = AutoModelForCausalLM.from_pretrained(
        str(args.model_path),
        dtype=torch.bfloat16,
        device_map={"": 0} if device.type == "cuda" else "cpu",
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    target_modules = discover_lora_target_modules(base_model)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(base_model, lora_cfg)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    LOG.info(
        "[train r%d/%d] Fresh LoRA r=%d alpha=%d on %s | trainable=%s | %s",
        args.round_idx,
        args.num_rounds,
        args.lora_r,
        args.lora_alpha,
        target_modules,
        f"{sum(p.numel() for p in trainable_params):,}",
        gpu_mem_gb(),
    )

    # Phase B1: Single no-grad forward pass on step-0 identity model caches BOTH ref_lp AND old_lp!
    # Store compact float16 1D tensors on CPU to keep GPU memory flat.
    model.eval()
    model.config.use_cache = False
    ref_lps: List[List[torch.Tensor]] = []
    t_ref = time.time()
    n_trajs_done = 0
    n_trajs_total = sum(len(g["trajectories"]) for g in active_groups)
    with torch.no_grad():
        for g_idx, grp in enumerate(active_groups):
            p_ids = grp["prompt_ids"]
            plen = len(p_ids)
            grp_lps: List[torch.Tensor] = []
            for tr in grp["trajectories"]:
                seq_t = torch.tensor([p_ids + tr["comp_ids"]], dtype=torch.long, device=device)
                lp = completion_token_logprobs(model, seq_t, plen).detach().to(device="cpu", dtype=torch.float16)
                grp_lps.append(lp)
                n_trajs_done += 1
            ref_lps.append(grp_lps)
            if (g_idx + 1) % 500 == 0 or (g_idx + 1) == len(active_groups):
                dt_r = time.time() - t_ref
                LOG.info(
                    "[train r%d/%d] ref/old logprob cache %d/%d groups (%d/%d trajs, %.1fs, %.1f traj/s)",
                    args.round_idx,
                    args.num_rounds,
                    g_idx + 1,
                    len(active_groups),
                    n_trajs_done,
                    n_trajs_total,
                    dt_r,
                    n_trajs_done / max(dt_r, 1e-6),
                )

    # Phase B2: Large-Batch DAPO-Clipped GRPO updates
    P = 2 if args.dry_run_smoke else max(1, min(args.prompts_per_step, len(active_groups)))
    order = list(range(len(active_groups)))
    random.Random(args.seed + args.round_idx * 31).shuffle(order)

    total_steps = max(1, math.ceil(len(order) / P))
    if args.max_train_steps is not None and args.max_train_steps > 0:
        total_steps = min(total_steps, args.max_train_steps)

    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))

    LOG.info(
        "[train r%d/%d] Starting Large-Batch GRPO: steps=%d, active_prompts/step=%d, lr=%.2e, kl=%.3f",
        args.round_idx,
        args.num_rounds,
        total_steps,
        P,
        args.lr,
        args.kl_coef,
    )

    t_train_start = time.time()
    metrics_path = args.out_dir / "metrics.jsonl"
    pg_hist: List[float] = []
    kl_hist: List[float] = []
    clip_hist: List[float] = []

    for step in range(1, total_steps + 1):
        t_step = time.time()
        lr_now = _cosine_lr(step - 1, total_steps, args.lr, warmup_ratio=0.10, min_ratio=0.10)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        batch_indices = order[(step - 1) * P : step * P]
        n_batch_trajs = sum(len(active_groups[idx]["trajectories"]) for idx in batch_indices)
        inv_n = 1.0 / float(max(1, n_batch_trajs))

        optimizer.zero_grad(set_to_none=True)
        step_pg = 0.0
        step_kl = 0.0
        step_clip = 0.0

        for idx in batch_indices:
            grp = active_groups[idx]
            p_ids = grp["prompt_ids"]
            plen = len(p_ids)
            for tr, ref_lp_cpu in zip(grp["trajectories"], ref_lps[idx]):
                seq_t = torch.tensor([p_ids + tr["comp_ids"]], dtype=torch.long, device=device)
                new_lp = completion_token_logprobs(model, seq_t, plen)
                ref_lp = ref_lp_cpu.to(device=device, dtype=new_lp.dtype)
                loss, pg_loss, kl_val, clip_f = compute_grpo_loss_terms(
                    new_lp=new_lp,
                    old_lp=ref_lp,
                    ref_lp=ref_lp,
                    adv=float(tr["adv"]),
                    eps_low=args.eps_low,
                    eps_high=args.eps_high,
                    kl_coef=args.kl_coef,
                )
                (loss * inv_n).backward()
                step_pg += float(pg_loss.item()) * inv_n
                step_kl += float(kl_val.item()) * inv_n
                step_clip += clip_f * inv_n

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        optimizer.step()
        dt = time.time() - t_step

        pg_hist.append(step_pg)
        kl_hist.append(step_kl)
        clip_hist.append(step_clip)

        if step == 1 or step % args.log_every == 0 or step == total_steps:
            elapsed = time.time() - t_train_start
            eta_m = (elapsed / step) * (total_steps - step) / 60.0
            LOG.info(
                "[train r%d/%d] step %d/%d | pg=%.4f | kl=%.4f | clip=%.2f%% | gnorm=%.2f | lr=%.2e | %.1fs/step | ETA %.1fm | %s",
                args.round_idx,
                args.num_rounds,
                step,
                total_steps,
                step_pg,
                step_kl,
                100.0 * step_clip,
                grad_norm,
                lr_now,
                dt,
                eta_m,
                gpu_mem_gb(),
            )
            append_jsonl(
                metrics_path,
                {
                    "stage": f"iter_grpo_r{args.round_idx}",
                    "step": step,
                    "total_steps": total_steps,
                    "pg_loss": round(step_pg, 5),
                    "kl": round(step_kl, 5),
                    "clip_frac": round(step_clip, 4),
                    "grad_norm": round(grad_norm, 3),
                    "lr": lr_now,
                },
            )

    lora_dir = round_dir / "lora_adapter"
    train_stats = {
        "round_idx": args.round_idx,
        "active_groups": len(active_groups),
        "total_steps": total_steps,
        "prompts_per_step": P,
        "lr": args.lr,
        "kl_coef": args.kl_coef,
        "mean_pg_loss": round(sum(pg_hist) / max(1, len(pg_hist)), 5),
        "mean_kl": round(sum(kl_hist) / max(1, len(kl_hist)), 5),
        "final_kl": round(kl_hist[-1], 5),
        "mean_clip_frac": round(sum(clip_hist) / max(1, len(clip_hist)), 4),
        "elapsed_s": round(time.time() - t_train_start, 1),
    }
    save_lora_checkpoint(model, tokenizer, lora_dir, train_stats)
    (round_dir / "train_stats.json").write_text(
        json.dumps(train_stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Free GPU memory completely before lossless CPU BF16 merge
    del optimizer, model, base_model, ref_lps
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cand_dir = round_dir / "candidate_merged_bf16"
    merge_and_export_bf16(str(args.model_path), lora_dir, cand_dir, tokenizer)
    LOG.info("[train r%d/%d] DONE. Candidate merged BF16 saved at %s", args.round_idx, args.num_rounds, cand_dir)
    return 0


# ---------------------------------------------------------------------------
# Top-Level Crash-Resumable Orchestrator
# ---------------------------------------------------------------------------


def _run_subprocess(cmd: List[str], phase_label: str, log_file: Path) -> None:
    LOG.info("[orchestrator] >>> Launching %s: %s", phase_label, " ".join(cmd))
    env = os.environ.copy()
    bin_dir = str(Path(cmd[0]).resolve().parent)
    env["PATH"] = f"{env.get('PATH', '')}:{bin_dir}"
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, check=False)
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Phase '{phase_label}' failed with exit code {proc.returncode} after {dt:.1f}s. "
            f"Check {log_file}."
        )
    LOG.info("[orchestrator] <<< Finished %s in %.1fs", phase_label, dt)


def run_mode_orchestrate(args: argparse.Namespace) -> int:
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"
    metrics_path = out_dir / "metrics.jsonl"
    log_file = out_dir / "train.log"
    script_path = str(Path(__file__).resolve())

    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        LOG.info("[orchestrator] Resuming from existing state: %s", state)
    else:
        state = {
            "init_model": str(args.init_model),
            "active_model": str(args.init_model),
            "best_model": str(args.init_model),
            "best_primary_reward": None,
            "best_eval64": None,
            "best_eval_val": None,
            "current_lr": args.lr,
            "completed_rounds": [],
            "rounds": {},
        }

    # Round 0 Baseline Eval (64-task + 512-task)
    r0_eval_path = out_dir / "round_0_eval.json"
    if not r0_eval_path.exists():
        cmd_eval0 = [
            args.sglang_python,
            script_path,
            "--mode", "eval",
            "--model-path", str(args.init_model),
            "--data-dir", str(args.data_dir),
            "--out-dir", str(out_dir),
            "--eval-out", str(r0_eval_path),
            "--max-prompt-len", str(args.max_prompt_len),
            "--max-new-tokens", str(args.max_new_tokens),
            "--eval-smoke-samples", str(args.eval_smoke_samples),
            "--eval-val-samples", str(args.eval_val_samples),
            "--sglang-mem-fraction", str(args.sglang_mem_fraction),
            "--sglang-context-len", str(args.sglang_context_len),
            "--seed", str(args.seed),
        ]
        if args.dry_run_smoke:
            cmd_eval0.append("--dry-run-smoke")
        _run_subprocess(cmd_eval0, "round_0_eval", log_file)

    r0_eval = json.loads(r0_eval_path.read_text(encoding="utf-8"))
    if state["best_primary_reward"] is None:
        state["best_primary_reward"] = float(r0_eval["primary_reward"])
        state["best_eval64"] = r0_eval["eval64"]
        state["best_eval_val"] = r0_eval["eval_val"]
        state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        append_jsonl(
            metrics_path,
            {
                "stage": "iter_grpo_eval",
                "round": 0,
                "primary_reward": r0_eval["primary_reward"],
                "eval64": r0_eval["eval64"],
                "eval_val": r0_eval["eval_val"],
            },
        )
    LOG.info(
        "[orchestrator] Round 0 baseline | primary=%.4f | eval64=%s | eval_val=%s",
        state["best_primary_reward"],
        r0_eval["eval64"],
        r0_eval["eval_val"],
    )

    best_merged_dir = out_dir / "best_merged_bf16"

    for r_idx in range(1, args.num_rounds + 1):
        if r_idx in state["completed_rounds"]:
            LOG.info("[orchestrator] Skipping already-completed Round %d/%d", r_idx, args.num_rounds)
            continue

        round_dir = out_dir / f"round_{r_idx}"
        round_dir.mkdir(parents=True, exist_ok=True)
        active_model = Path(state["active_model"])
        round_lr = float(state["current_lr"])

        LOG.info(
            "================ [Round %d/%d] active_model=%s | lr=%.2e | best=%.4f ================",
            r_idx,
            args.num_rounds,
            active_model,
            round_lr,
            state["best_primary_reward"],
        )

        # Phase A: SGLang Rollout
        rollout_stats_path = round_dir / "rollout_stats.json"
        if not rollout_stats_path.exists():
            cmd_roll = [
                args.sglang_python,
                script_path,
                "--mode", "rollout",
                "--model-path", str(active_model),
                "--data-dir", str(args.data_dir),
                "--out-dir", str(out_dir),
                "--round-dir", str(round_dir),
                "--round-idx", str(r_idx),
                "--num-rounds", str(args.num_rounds),
                "--group-size", str(args.group_size),
                "--temperature", str(args.temperature),
                "--top-p", str(args.top_p),
                "--max-prompt-len", str(args.max_prompt_len),
                "--max-new-tokens", str(args.max_new_tokens),
                "--min-reward-spread", str(args.min_reward_spread),
                "--std-floor", str(args.std_floor),
                "--rollout-chunk-prompts", str(args.rollout_chunk_prompts),
                "--sglang-mem-fraction", str(args.sglang_mem_fraction),
                "--sglang-context-len", str(args.sglang_context_len),
                "--seed", str(args.seed),
            ]
            if args.max_prompts_per_round is not None:
                cmd_roll += ["--max-prompts-per-round", str(args.max_prompts_per_round)]
            if args.dry_run_smoke:
                cmd_roll.append("--dry-run-smoke")
            _run_subprocess(cmd_roll, f"round_{r_idx}_rollout", log_file)

        rollout_stats = json.loads(rollout_stats_path.read_text(encoding="utf-8"))
        append_jsonl(metrics_path, {"stage": "iter_grpo_rollout", **rollout_stats})

        # Phase B: Large-Batch GRPO LoRA Training + CPU BF16 Merge
        cand_dir = round_dir / "candidate_merged_bf16"
        train_stats_path = round_dir / "train_stats.json"
        if not (cand_dir / "config.json").exists():
            cmd_train = [
                args.train_python,
                script_path,
                "--mode", "train",
                "--model-path", str(active_model),
                "--data-dir", str(args.data_dir),
                "--out-dir", str(out_dir),
                "--round-dir", str(round_dir),
                "--round-idx", str(r_idx),
                "--num-rounds", str(args.num_rounds),
                "--lora-r", str(args.lora_r),
                "--lora-alpha", str(args.lora_alpha),
                "--lora-dropout", str(args.lora_dropout),
                "--prompts-per-step", str(args.prompts_per_step),
                "--lr", str(round_lr),
                "--kl-coef", str(args.kl_coef),
                "--eps-low", str(args.eps_low),
                "--eps-high", str(args.eps_high),
                "--log-every", str(args.log_every),
                "--seed", str(args.seed),
            ]
            if args.max_active_groups is not None:
                cmd_train += ["--max-active-groups", str(args.max_active_groups)]
            if args.max_train_steps is not None:
                cmd_train += ["--max-train-steps", str(args.max_train_steps)]
            if args.dry_run_smoke:
                cmd_train.append("--dry-run-smoke")
            _run_subprocess(cmd_train, f"round_{r_idx}_train", log_file)

        train_stats = json.loads(train_stats_path.read_text(encoding="utf-8"))

        # Phase C: Candidate Eval via SGLang
        cand_eval_path = round_dir / "eval.json"
        if not cand_eval_path.exists():
            cmd_eval = [
                args.sglang_python,
                script_path,
                "--mode", "eval",
                "--model-path", str(cand_dir),
                "--data-dir", str(args.data_dir),
                "--out-dir", str(out_dir),
                "--eval-out", str(cand_eval_path),
                "--max-prompt-len", str(args.max_prompt_len),
                "--max-new-tokens", str(args.max_new_tokens),
                "--eval-smoke-samples", str(args.eval_smoke_samples),
                "--eval-val-samples", str(args.eval_val_samples),
                "--sglang-mem-fraction", str(args.sglang_mem_fraction),
                "--sglang-context-len", str(args.sglang_context_len),
                "--seed", str(args.seed),
            ]
            if args.dry_run_smoke:
                cmd_eval.append("--dry-run-smoke")
            _run_subprocess(cmd_eval, f"round_{r_idx}_eval", log_file)

        cand_eval = json.loads(cand_eval_path.read_text(encoding="utf-8"))
        cand_primary = float(cand_eval["primary_reward"])
        prev_best = float(state["best_primary_reward"])
        promoted = cand_primary >= prev_best

        if promoted:
            LOG.info(
                "[orchestrator] Round %d PROMOTED! primary %.4f -> %.4f (eval64=%s, eval_val=%s)",
                r_idx,
                prev_best,
                cand_primary,
                cand_eval["eval64"],
                cand_eval["eval_val"],
            )
            # Disk-safe atomic replacement of best_merged_bf16 (never keep > 2 x 45GB copies)
            if best_merged_dir.exists():
                shutil.rmtree(best_merged_dir)
            shutil.move(str(cand_dir), str(best_merged_dir))
            state["active_model"] = str(best_merged_dir)
            state["best_model"] = str(best_merged_dir)
            state["best_primary_reward"] = cand_primary
            state["best_eval64"] = cand_eval["eval64"]
            state["best_eval_val"] = cand_eval["eval_val"]
        else:
            next_lr = max(round_lr * 0.5, 1.0e-6)
            LOG.info(
                "[orchestrator] Round %d NOT promoted (cand %.4f < best %.4f). "
                "Keeping best_model=%s, halving LR %.2e -> %.2e, freeing candidate_merged_bf16.",
                r_idx,
                cand_primary,
                prev_best,
                state["best_model"],
                round_lr,
                next_lr,
            )
            if cand_dir.exists():
                shutil.rmtree(cand_dir)
            state["current_lr"] = next_lr

        # Compact disk cleanup: remove raw active_rollouts.jsonl once round is scored & done?
        # Keep rollout_stats.json + train_stats.json + eval.json + lora_adapter/ (~143 MB).
        rollout_jsonl = round_dir / "active_rollouts.jsonl"
        if rollout_jsonl.exists() and not args.keep_rollout_jsonl:
            rollout_jsonl.unlink()

        state["rounds"][f"round_{r_idx}"] = {
            "promoted": promoted,
            "lr_used": round_lr,
            "rollout_stats": rollout_stats,
            "train_stats": train_stats,
            "eval": cand_eval,
        }
        state["completed_rounds"].append(r_idx)
        state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        append_jsonl(
            metrics_path,
            {
                "stage": "iter_grpo_eval",
                "round": r_idx,
                "promoted": promoted,
                "primary_reward": cand_primary,
                "best_primary_reward": state["best_primary_reward"],
                "eval64": cand_eval["eval64"],
                "eval_val": cand_eval["eval_val"],
            },
        )

    summary = {
        "pipeline": "colab_iterative_full_grpo",
        "init_model": str(args.init_model),
        "best_model": state["best_model"],
        "num_rounds": args.num_rounds,
        "dry_run_smoke": args.dry_run_smoke,
        "round_0_eval": r0_eval,
        "best_primary_reward": state["best_primary_reward"],
        "best_eval64": state["best_eval64"],
        "best_eval_val": state["best_eval_val"],
        "rounds": state["rounds"],
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    LOG.info("[DONE] Full Iterative GRPO complete! Best primary=%.4f | best_model=%s", state["best_primary_reward"], state["best_model"])
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Colab H100 Time-Sliced Full-Dataset SGLang + Large-Batch GRPO")
    ap.add_argument("--mode", choices=["orchestrate", "rollout", "train", "eval"], default="orchestrate")
    ap.add_argument("--init-model", type=Path, default=Path("/content/lfm24b_v3_run/merged_bf16"))
    ap.add_argument("--model-path", type=Path, default=None, help="Used by rollout/train/eval subcommands")
    ap.add_argument("--data-dir", type=Path, default=Path("/content/miles_global_v3"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/lfm24b_v3_full_grpo"))
    ap.add_argument("--round-dir", type=Path, default=None)
    ap.add_argument("--eval-out", type=Path, default=None)

    ap.add_argument("--sglang-python", default="/content/sglang_venv/bin/python")
    ap.add_argument("--train-python", default=sys.executable)
    ap.add_argument("--sglang-mem-fraction", type=float, default=0.82)
    ap.add_argument("--sglang-context-len", type=int, default=8192)

    ap.add_argument("--num-rounds", type=int, default=5)
    ap.add_argument("--round-idx", type=int, default=1)
    ap.add_argument("--max-prompts-per-round", type=int, default=None)
    ap.add_argument("--rollout-chunk-prompts", type=int, default=512)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.95)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-prompt-len", type=int, default=6144)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--min-reward-spread", type=float, default=0.05)
    ap.add_argument("--std-floor", type=float, default=0.15)

    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--prompts-per-step", type=int, default=32)
    ap.add_argument("--max-active-groups", type=int, default=None)
    ap.add_argument("--max-train-steps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=5.0e-6)
    ap.add_argument("--kl-coef", type=float, default=0.04)
    ap.add_argument("--eps-low", type=float, default=0.20)
    ap.add_argument("--eps-high", type=float, default=0.28)
    ap.add_argument("--log-every", type=int, default=5)

    ap.add_argument("--eval-smoke-samples", type=int, default=64)
    ap.add_argument("--eval-val-samples", type=int, default=512)
    ap.add_argument("--keep-rollout-jsonl", action="store_true")
    ap.add_argument("--dry-run-smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    handlers.append(logging.FileHandler(args.out_dir / "train.log", encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )

    if args.mode == "orchestrate":
        return run_mode_orchestrate(args)
    if args.mode == "eval":
        if args.model_path is None:
            args.model_path = args.init_model
        if args.eval_out is None:
            args.eval_out = args.out_dir / "eval.json"
        return run_mode_eval(args)
    if args.mode == "rollout":
        if args.model_path is None:
            args.model_path = args.init_model
        if args.round_dir is None:
            args.round_dir = args.out_dir / f"round_{args.round_idx}"
        return run_mode_rollout(args)
    if args.mode == "train":
        if args.model_path is None:
            args.model_path = args.init_model
        if args.round_dir is None:
            args.round_dir = args.out_dir / f"round_{args.round_idx}"
        return run_mode_train(args)
    raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())
