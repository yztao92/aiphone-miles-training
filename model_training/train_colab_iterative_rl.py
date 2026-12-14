#!/usr/bin/env python3
"""
Colab Single-GPU Time-Sliced Full-Dataset Iterative GRPO Trainer
(SGLang + Strict TITO + Rollout Routing Replay [R3] + TIS + BF16 LoRA)
======================================================================

Sweeps ALL 70,504 `miles_global_v3/rl_train.jsonl` prompts on a single 80GB GPU
(e.g., Colab H100) with strict token and MoE expert parity between rollout and training:

  1. Strict TITO (Tokens-In, Tokens-Out):
     - Prompts are pre-tokenized once via `apply_chat_ids` and sent as integer `input_ids`
       to SGLang; SGLang returns exact integer `output_ids` and `output_token_logprobs`,
       asserted token-for-token (`lp_toks == output_ids`). Training consumes exact
       `prompt_ids + output_ids` with ZERO text re-tokenization.

  2. MoE Rollout Routing Replay (R3):
     - SGLang boots with `enable_return_routed_experts=True` and exports the exact
       `top_k` expert indices chosen across all MoE layers (`[T, num_moe_layers, top_k]`,
       compactly stored as `uint8` in a memory-mapped per-round slab file).
     - During PyTorch BF16 LoRA training (both forward and gradient-checkpointing backward
       recompute), `Lfm2MoeRoutingReplayController` replays those EXACT SGLang expert
       indices into `Lfm2MoeTopKRouter`, guaranteeing 100% identical MoE expert routing
       between SGLang inference and PyTorch training.

  3. Truncated Importance Sampling (TIS) + Large-Batch DAPO-Clipped GRPO:
     - Weights policy gradient tokens by detached `clip(exp(ref_lp - sglang_lp), 0, tis_cap)`
       to correct remaining BF16 kernel epsilon, and accumulates gradients over
       `prompts_per_step=32` ACTIVE prompts (128 trajectories/step) with Schulman k3 KL.

  4. Disk-Safe Non-Degrading Hill-Climbing:
     - Each round evaluates BOTH the exact 64-task `rl_smoke_128.jsonl` benchmark and a
       stratified 512-task `rl_val.jsonl` benchmark in SGLang, promoting the merged BF16
       model only when validation reward >= best_score and immediately freeing superseded
       45 GB weights + temporary `routed_experts.u8` slabs.
"""

from __future__ import annotations

import argparse
import array
import base64
import collections
import contextlib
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
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model_training.train_colab_miles_v3 import (
    _cosine_lr,
    append_jsonl,
    apply_chat_ids,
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
    validate_v3_manifest,
)

LOG = logging.getLogger("colab_iter_rl")


# ---------------------------------------------------------------------------
# Pure-Python Offline-Testable Helpers (TITO, R3 Codec, Advantages, TIS GRPO)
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
      - Drops zero/tiny-spread groups (`max(r) - min(r) < min_spread`).
      - Floors std denominator at `std_floor` so small reward gaps do not explode.
      - Clamps normalized advantages to `[-adv_clip, adv_clip]`.
    """
    n = len(rewards)
    if n < 2:
        return [0.0] * n, False
    if (max(rewards) - min(rewards)) < min_spread:
        return [0.0] * n, False
    mean_r = sum(rewards) / float(n)
    var = sum((r - mean_r) ** 2 for r in rewards) / float(n)
    denom = max(math.sqrt(var), std_floor)
    advs = [max(-adv_clip, min(adv_clip, (r - mean_r) / denom)) for r in rewards]
    return advs, True


def extract_strict_tito_completion(
    gen_out: Dict[str, Any],
    tokenizer: Any,
    *,
    strict_tito: bool = True,
    require_logprobs: bool = False,
) -> Tuple[List[int], str, Optional[List[float]]]:
    """
    Strict Tokens-In Tokens-Out (TITO) extractor for SGLang output dicts.
    Verifies exact integer `output_ids` (never silently re-tokenizing text when
    `strict_tito=True`) and asserts 1-to-1 alignment with `output_token_logprobs`.
    """
    raw_text = str(gen_out.get("text") or "")
    meta = gen_out.get("meta_info") or {}
    out_ids = gen_out.get("output_ids")
    if out_ids is None:
        out_ids = meta.get("output_ids")

    if isinstance(out_ids, list) and len(out_ids) > 0:
        comp_ids = [int(t) for t in out_ids]
    elif strict_tito:
        raise ValueError(
            "Strict TITO violation: SGLang output missing non-empty integer `output_ids`."
        )
    else:
        eos_id = getattr(tokenizer, "eos_token_id", None)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        comp_ids = [int(t) for t in tokenizer.encode(raw_text, add_special_tokens=False)]
        finish = meta.get("finish_reason")
        finish_type = finish.get("type") if isinstance(finish, dict) else str(finish or "")
        if eos_id is not None and finish_type == "stop" and (not comp_ids or comp_ids[-1] != eos_id):
            comp_ids.append(int(eos_id))
        if not comp_ids:
            comp_ids = [int(eos_id if eos_id is not None else (pad_id or 0))]

    sglang_lps: Optional[List[float]] = None
    raw_lps = meta.get("output_token_logprobs")
    if raw_lps is not None:
        sglang_lps = [float(entry[0]) for entry in raw_lps]
        lp_tok_ids = [int(entry[1]) for entry in raw_lps]
        if lp_tok_ids != comp_ids:
            raise ValueError(
                f"Strict TITO logprob alignment failure: len(lp)={len(lp_tok_ids)} vs "
                f"len(output_ids)={len(comp_ids)}, first_diff={lp_tok_ids[:5]} != {comp_ids[:5]}"
            )
    elif require_logprobs:
        raise ValueError(
            "Missing `meta_info['output_token_logprobs']` while `require_logprobs=True`."
        )

    clean_text = clean_generated_completion(raw_text, tokenizer)
    return comp_ids, clean_text, sglang_lps


def decode_routed_experts_u8_bytes(
    re_b64: str,
    expected_tokens: int,
    num_hidden_layers: int,
    num_dense_layers: int,
    top_k: int,
) -> bytes:
    """
    Decodes SGLang's base64 little-endian `int32` `routed_experts` payload and
    slices out ONLY the MoE layers (`num_dense_layers .. num_hidden_layers-1`)
    as contiguous `uint8` bytes representing `[expected_tokens, num_moe_layers, top_k]`.
    Uses numpy when available for C-speed zero-loop slicing, with a pure-stdlib
    fallback so offline unit tests run with zero third-party dependencies.
    """
    raw_bytes = base64.b64decode(re_b64.encode("utf-8"))
    num_moe = num_hidden_layers - num_dense_layers
    n_ints = len(raw_bytes) // 4
    if len(raw_bytes) % 4 != 0 or n_ints not in (
        expected_tokens * num_hidden_layers * top_k,
        expected_tokens * num_moe * top_k,
    ):
        raise ValueError(
            f"Unexpected routed_experts size={n_ints} ints ({len(raw_bytes)} B) for T={expected_tokens}, "
            f"layers={num_hidden_layers} (moe={num_moe}), top_k={top_k}"
        )
    try:
        import numpy as np

        raw = np.frombuffer(raw_bytes, dtype=np.int32)
        if n_ints == expected_tokens * num_hidden_layers * top_k:
            arr = raw.reshape(expected_tokens, num_hidden_layers, top_k)[:, num_dense_layers:, :]
        else:
            arr = raw.reshape(expected_tokens, num_moe, top_k)
        if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) > 255):
            raise ValueError(f"Expert index out of uint8 range: [{arr.min()}, {arr.max()}]")
        return np.ascontiguousarray(arr, dtype=np.uint8).tobytes()
    except ImportError:
        ints = array.array("i")
        ints.frombytes(raw_bytes)
        if sys.byteorder == "big":
            ints.byteswap()
        out = bytearray(expected_tokens * num_moe * top_k)
        full_layout = n_ints == expected_tokens * num_hidden_layers * top_k
        stride_l = num_hidden_layers if full_layout else num_moe
        start_l = num_dense_layers if full_layout else 0
        pos = 0
        for t in range(expected_tokens):
            base_t = t * stride_l * top_k
            for lyr in range(start_l, stride_l):
                base_l = base_t + lyr * top_k
                for k in range(top_k):
                    v = ints[base_l + k]
                    if v < 0 or v > 255:
                        raise ValueError(f"Expert index out of uint8 range: {v}")
                    out[pos] = v
                    pos += 1
        return bytes(out)


def build_active_group_records(
    prompt_items: Sequence[Dict[str, Any]],
    grouped_outputs: Sequence[Sequence[Dict[str, Any]]],
    tokenizer: Any,
    *,
    min_spread: float = 0.05,
    std_floor: float = 0.15,
    strict_tito: bool = True,
    require_logprobs: bool = False,
    r3_config: Optional[Dict[str, int]] = None,
    r3_slab_fh: Optional[Any] = None,
    r3_byte_cursor: int = 0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], int]:
    """
    Scores all rollout groups via `miles_reward.py` (`score_grpo_completion`),
    enforces strict TITO, optionally writes compact `uint8` MoE `routed_experts`
    into `r3_slab_fh`, and returns `(active_records, stats, new_r3_byte_cursor)`.
    """
    active_records: List[Dict[str, Any]] = []
    all_rewards: List[float] = []
    bucket_rewards: Dict[str, List[float]] = collections.defaultdict(list)
    bucket_active: Dict[str, int] = collections.Counter()
    bucket_total: Dict[str, int] = collections.Counter()
    byte_cursor = int(r3_byte_cursor)

    for item, grp_outs in zip(prompt_items, grouped_outputs):
        bucket = item["bucket"]
        bucket_total[bucket] += 1
        p_ids = item["prompt_ids"]
        grp_comp_ids: List[List[int]] = []
        grp_lps: List[Optional[List[float]]] = []
        grp_rewards: List[float] = []
        grp_raw_outs: List[Dict[str, Any]] = []

        for out in grp_outs:
            c_ids, clean_txt, sgl_lps = extract_strict_tito_completion(
                out, tokenizer, strict_tito=strict_tito, require_logprobs=require_logprobs
            )
            sc = score_grpo_completion(clean_txt, item)
            grp_comp_ids.append(c_ids)
            grp_lps.append(sgl_lps)
            grp_rewards.append(sc)
            grp_raw_outs.append(out)
            all_rewards.append(sc)
            bucket_rewards[bucket].append(sc)

        advs, has_var = compute_clean_group_advantages(
            grp_rewards, min_spread=min_spread, std_floor=std_floor
        )
        if not has_var:
            continue

        bucket_active[bucket] += 1
        trajs: List[Dict[str, Any]] = []
        for c_ids, sgl_lps, adv, r, raw_out in zip(
            grp_comp_ids, grp_lps, advs, grp_rewards, grp_raw_outs
        ):
            tr_rec: Dict[str, Any] = {
                "comp_ids": c_ids,
                "adv": round(float(adv), 6),
                "reward": round(float(r), 4),
            }
            if sgl_lps is not None:
                tr_rec["sglang_lps"] = [round(float(x), 6) for x in sgl_lps]
            if r3_config is not None and r3_slab_fh is not None:
                re_b64 = (raw_out.get("meta_info") or {}).get("routed_experts")
                if not re_b64:
                    raise ValueError(
                        "R3 enabled (`r3_config` set), but SGLang output missing `meta_info['routed_experts']`."
                    )
                t_re = len(p_ids) + len(c_ids) - 1
                raw_bytes = decode_routed_experts_u8_bytes(
                    re_b64,
                    expected_tokens=t_re,
                    num_hidden_layers=r3_config["num_hidden_layers"],
                    num_dense_layers=r3_config["num_dense_layers"],
                    top_k=r3_config["top_k"],
                )
                r3_slab_fh.write(raw_bytes)
                tr_rec["r3_offset"] = byte_cursor
                tr_rec["r3_tokens"] = t_re
                byte_cursor += len(raw_bytes)
            trajs.append(tr_rec)

        active_records.append(
            {
                "prompt_ids": p_ids,
                "bucket": bucket,
                "subtype": item.get("subtype", "unknown"),
                "trajectories": trajs,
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
    return active_records, stats, byte_cursor


def compute_grpo_loss_terms(
    new_lp: Any,
    old_lp: Any,
    ref_lp: Any,
    adv: float,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    kl_coef: float = 0.04,
    rollout_lp: Optional[Any] = None,
    tis_cap: float = 2.0,
) -> Tuple[Any, Any, Any, float, float]:
    """
    DAPO asymmetric clipped policy-gradient loss + Miles Truncated Importance
    Sampling (TIS) train-infer correction + unbiased Schulman k3 KL penalty.
    Returns `(total_loss, pg_loss, kl_val, clip_frac, mean_tis_weight)`.
    """
    import torch

    log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    surr1 = ratio * float(adv)
    surr2 = clipped_ratio * float(adv)
    per_tok_pg = -torch.minimum(surr1, surr2)

    if rollout_lp is not None and tis_cap > 0.0:
        # Detached TIS weight correcting residual SGLang vs PyTorch kernel delta:
        # w_tis = min(exp(old_lp - rollout_lp), tis_cap)
        tis_w = torch.exp((old_lp - rollout_lp).clamp(-20.0, 20.0)).clamp(0.0, float(tis_cap)).detach()
        pg_loss = (per_tok_pg * tis_w).mean()
        mean_tis = float(tis_w.mean().item())
    else:
        pg_loss = per_tok_pg.mean()
        mean_tis = 1.0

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

    return total_loss, pg_loss, kl, clip_frac, mean_tis


# ---------------------------------------------------------------------------
# PyTorch MoE Rollout Routing Replay (R3) Controller for Lfm2Moe
# ---------------------------------------------------------------------------


class Lfm2MoeRoutingReplayController:
    """
    Patches `Lfm2MoeTopKRouter.forward` on every MoE layer of an HF/PEFT
    `Lfm2MoeForCausalLM` model so that inside `with ctrl.replay(routed_experts_t):`,
    EVERY forward pass (including gradient-checkpointing backward recomputation!)
    activates the EXACT MoE experts chosen by SGLang during rollout while preserving
    differentiable routing-weight gradients through `hidden_states` and `F.linear`.
    """

    def __init__(self, model: Any) -> None:
        self._model = model
        self._orig_forwards: List[Tuple[Any, Any]] = []
        self._active_re: Optional[Any] = None
        self.match_hits: int = 0
        self.match_total: int = 0
        self.moe_layer_indices: List[int] = []
        self._install()

    def _find_decoder_layers(self) -> Sequence[Any]:
        # Unwrap PeftModel -> base_model -> model -> model.layers
        cur = self._model
        for _ in range(4):
            if hasattr(cur, "layers"):
                return cur.layers
            if hasattr(cur, "model"):
                cur = cur.model
            elif hasattr(cur, "base_model"):
                cur = cur.base_model
            else:
                break
        raise RuntimeError("Could not locate decoder `.layers` on model for R3 routing replay.")

    def _install(self) -> None:
        import torch
        import torch.nn.functional as F

        layers = self._find_decoder_layers()
        moe_slot = 0
        for lyr_idx, layer in enumerate(layers):
            ff = getattr(layer, "feed_forward", None)
            gate = getattr(ff, "gate", None) if ff is not None else None
            if gate is None or not hasattr(gate, "top_k"):
                continue
            self.moe_layer_indices.append(lyr_idx)
            orig_fwd = gate.forward
            self._orig_forwards.append((gate, orig_fwd))
            slot = moe_slot
            moe_slot += 1

            def _make_wrapped(g_mod: Any, slot_idx: int):
                def _wrapped(hidden_states: Any, expert_bias: Any = None):
                    router_logits = F.linear(hidden_states, g_mod.weight)
                    routing_weights = router_logits.sigmoid()
                    if getattr(g_mod, "use_expert_bias", False) and expert_bias is not None:
                        scores = routing_weights + expert_bias
                        _, native_experts = torch.topk(scores, k=g_mod.top_k, dim=-1)
                    else:
                        _, native_experts = torch.topk(routing_weights, k=g_mod.top_k, dim=-1)

                    re_t = self._active_re
                    if re_t is not None:
                        seq_t = hidden_states.shape[0]
                        sgl_exp = re_t[:, slot_idx, :]  # [T_re, top_k]
                        cmp_len = min(seq_t, sgl_exp.shape[0])
                        # Track set-wise native-vs-SGLang agreement (diagnostic only)
                        with torch.no_grad():
                            a = native_experts[:cmp_len].unsqueeze(-1)
                            b = sgl_exp[:cmp_len].unsqueeze(-2)
                            self.match_hits += int((a == b).any(dim=-1).sum().item())
                            self.match_total += int(cmp_len * g_mod.top_k)
                        selected = native_experts.clone()
                        selected[:cmp_len] = sgl_exp[:cmp_len]
                    else:
                        selected = native_experts

                    sel_w = torch.gather(routing_weights, dim=1, index=selected).type_as(router_logits)
                    if getattr(g_mod, "norm_topk_prob", True):
                        sel_w = sel_w / (sel_w.sum(dim=-1, keepdim=True) + 1e-6)
                    sel_w = sel_w * g_mod.routed_scaling_factor
                    return router_logits, sel_w, selected

                return _wrapped

            gate.forward = _make_wrapped(gate, slot)

        if not self.moe_layer_indices:
            raise RuntimeError("No Lfm2MoeTopKRouter layers found to attach R3 routing replay.")

    @contextlib.contextmanager
    def replay(self, routed_experts_tensor: Any) -> Iterator[None]:
        prev = self._active_re
        self._active_re = routed_experts_tensor
        try:
            yield
        finally:
            self._active_re = prev

    def reset_stats(self) -> None:
        self.match_hits = 0
        self.match_total = 0

    def native_agreement_pct(self) -> float:
        return 100.0 * self.match_hits / max(1, self.match_total)

    def uninstall(self) -> None:
        for gate, orig_fwd in self._orig_forwards:
            gate.forward = orig_fwd
        self._orig_forwards.clear()
        self._active_re = None


# ---------------------------------------------------------------------------
# Phase A & Phase C: SGLang Offline High-Throughput Rollout & Eval
# ---------------------------------------------------------------------------


def _boot_sglang_engine(
    model_path: Path,
    mem_fraction: float,
    context_len: int,
    enable_r3: bool = False,
) -> Any:
    import sglang as sgl

    LOG.info(
        "[sglang] Booting Engine(model=%s, bf16, mem_frac=%.2f, ctx=%d, r3=%s)...",
        model_path,
        mem_fraction,
        context_len,
        enable_r3,
    )
    t0 = time.time()
    engine = sgl.Engine(
        model_path=str(model_path),
        dtype="bfloat16",
        mem_fraction_static=mem_fraction,
        context_length=context_len,
        disable_cuda_graph=False,
        enable_return_routed_experts=enable_r3,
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
            _, clean_txt, _ = extract_strict_tito_completion(
                out, tokenizer, strict_tito=True, require_logprobs=False
            )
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

    engine = _boot_sglang_engine(
        args.model_path, args.sglang_mem_fraction, args.sglang_context_len, enable_r3=False
    )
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
    from transformers import AutoConfig, AutoTokenizer

    round_dir = args.round_dir
    round_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path))
    model_cfg = AutoConfig.from_pretrained(str(args.model_path))

    r3_config: Optional[Dict[str, int]] = None
    if args.enable_r3:
        n_layers = int(getattr(model_cfg, "num_hidden_layers"))
        n_dense = int(getattr(model_cfg, "num_dense_layers", 0))
        top_k = int(getattr(model_cfg, "num_experts_per_tok"))
        r3_config = {
            "num_hidden_layers": n_layers,
            "num_dense_layers": n_dense,
            "num_moe_layers": n_layers - n_dense,
            "top_k": top_k,
        }
        LOG.info("[rollout r%d/%d] Strict TITO + R3 enabled: %s", args.round_idx, args.num_rounds, r3_config)

    if args.dry_run_smoke:
        raw_rows = load_jsonl(args.data_dir / "rl_smoke_128.jsonl", limit=48)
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
    r3_slab_path = round_dir / "routed_experts.u8"
    for p in (rollout_file, r3_slab_path):
        if p.exists():
            p.unlink()

    engine = _boot_sglang_engine(
        args.model_path,
        args.sglang_mem_fraction,
        args.sglang_context_len,
        enable_r3=args.enable_r3,
    )

    total_active = 0
    total_active_trajs = 0
    all_rewards_sum = 0.0
    all_rewards_n = 0
    bucket_rewards_sum: Dict[str, float] = collections.defaultdict(float)
    bucket_rewards_n: Dict[str, int] = collections.defaultdict(int)
    bucket_active: Dict[str, int] = collections.Counter()
    bucket_total: Dict[str, int] = collections.Counter()
    r3_byte_cursor = 0
    t_gen_start = time.time()

    try:
        n_total = len(prompt_items)
        with (
            rollout_file.open("w", encoding="utf-8") as fout,
            (r3_slab_path.open("wb") if r3_config is not None else contextlib.nullcontext()) as fslab,
        ):
            for start in range(0, n_total, chunk_prompts):
                chunk = prompt_items[start : start + chunk_prompts]
                # Expanded consecutive copies hit 8.27 prompts/s (33.1 seq/s, 0 retractions) on H100
                expanded_ids = [item["prompt_ids"] for item in chunk for _ in range(G)]
                t_c = time.time()
                raw_outs = engine.generate(
                    input_ids=expanded_ids,
                    sampling_params=sampling_params,
                    return_logprob=True,
                    return_routed_experts=args.enable_r3,
                )
                dt_c = time.time() - t_c

                grouped_outs = [raw_outs[i * G : (i + 1) * G] for i in range(len(chunk))]
                active_recs, c_stats, r3_byte_cursor = build_active_group_records(
                    chunk,
                    grouped_outs,
                    tokenizer,
                    min_spread=args.min_reward_spread,
                    std_floor=args.std_floor,
                    strict_tito=True,
                    require_logprobs=True,
                    r3_config=r3_config,
                    r3_slab_fh=fslab,
                    r3_byte_cursor=r3_byte_cursor,
                )
                for rec in active_recs:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                if fslab is not None:
                    fslab.flush()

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
                    "[rollout r%d/%d] %d/%d prompts | chunk=%.1fs (%.2f p/s, %.1f seq/s) | "
                    "active=%d/%d (%.1f%%) | mean_r=%.4f | r3_slab=%.2fGB | ETA %.1fm",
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
                    r3_byte_cursor / 1e9,
                    eta_m,
                )
    finally:
        engine.shutdown()

    total_elapsed = time.time() - t_gen_start
    stats = {
        "round_idx": args.round_idx,
        "num_rounds": args.num_rounds,
        "model_path": str(args.model_path),
        "strict_tito": True,
        "enable_r3": bool(args.enable_r3),
        "r3_config": r3_config,
        "r3_slab_bytes": r3_byte_cursor,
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
# Phase B: Large-Batch Clipped GRPO + R3 Replay + TIS + CPU BF16 Merge
# ---------------------------------------------------------------------------


def _load_r3_slice(
    slab_mm: Optional[Any],
    tr: Dict[str, Any],
    num_moe_layers: int,
    top_k: int,
    device: Any,
) -> Optional[Any]:
    if slab_mm is None or "r3_offset" not in tr:
        return None
    import numpy as np
    import torch

    off = int(tr["r3_offset"])
    t_re = int(tr["r3_tokens"])
    nbytes = t_re * num_moe_layers * top_k
    arr = np.asarray(slab_mm[off : off + nbytes], dtype=np.uint8).reshape(t_re, num_moe_layers, top_k)
    return torch.from_numpy(arr.copy()).to(device=device, dtype=torch.long)


def run_mode_train(args: argparse.Namespace) -> int:
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    round_dir = args.round_dir
    rollout_file = round_dir / "active_rollouts.jsonl"
    rollout_stats = json.loads((round_dir / "rollout_stats.json").read_text(encoding="utf-8"))
    active_groups = load_jsonl(rollout_file)
    if args.max_active_groups is not None and args.max_active_groups > 0:
        active_groups = active_groups[: args.max_active_groups]

    LOG.info(
        "[train r%d/%d] Loaded %d active groups (%d trajectories) | strict_tito=True | r3=%s | tis_cap=%.2f",
        args.round_idx,
        args.num_rounds,
        len(active_groups),
        sum(len(g["trajectories"]) for g in active_groups),
        args.enable_r3,
        args.tis_cap,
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

    r3_ctrl: Optional[Lfm2MoeRoutingReplayController] = None
    slab_mm: Optional[Any] = None
    num_moe_layers = 0
    top_k = 0
    if args.enable_r3:
        r3_cfg = rollout_stats.get("r3_config")
        r3_slab_path = round_dir / "routed_experts.u8"
        if not r3_cfg or not r3_slab_path.exists():
            raise RuntimeError(f"R3 enabled but missing r3_config or {r3_slab_path}")
        num_moe_layers = int(r3_cfg["num_moe_layers"])
        top_k = int(r3_cfg["top_k"])
        slab_mm = np.memmap(str(r3_slab_path), dtype=np.uint8, mode="r")
        r3_ctrl = Lfm2MoeRoutingReplayController(model)
        assert len(r3_ctrl.moe_layer_indices) == num_moe_layers, (
            f"MoE layer count mismatch: HF={len(r3_ctrl.moe_layer_indices)} vs SGLang={num_moe_layers}"
        )
        LOG.info(
            "[train r%d/%d] R3 Routing Replay attached to %d MoE layers (slab=%.2f GB memmapped)",
            args.round_idx,
            args.num_rounds,
            num_moe_layers,
            slab_mm.size / 1e9,
        )

    # Phase B1: Single no-grad pass on step-0 identity model under R3 replay
    # caches ref_lp (= old_lp) AND measures exact train-vs-SGLang logprob parity!
    model.eval()
    model.config.use_cache = False
    ref_lps: List[List[torch.Tensor]] = []
    lp_diff_sum = 0.0
    lp_diff_toks = 0
    lp_diff_max = 0.0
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
                re_t = _load_r3_slice(slab_mm, tr, num_moe_layers, top_k, device)
                ctx = r3_ctrl.replay(re_t) if (r3_ctrl is not None and re_t is not None) else contextlib.nullcontext()
                with ctx:
                    lp = completion_token_logprobs(model, seq_t, plen).detach()
                if "sglang_lps" in tr:
                    sgl_t = torch.tensor(tr["sglang_lps"], dtype=lp.dtype, device=device)
                    ad = (lp - sgl_t).abs()
                    lp_diff_sum += float(ad.sum().item())
                    lp_diff_toks += int(ad.numel())
                    lp_diff_max = max(lp_diff_max, float(ad.max().item()))
                grp_lps.append(lp.to(device="cpu", dtype=torch.float16))
                n_trajs_done += 1
            ref_lps.append(grp_lps)
            if (g_idx + 1) % 500 == 0 or (g_idx + 1) == len(active_groups):
                dt_r = time.time() - t_ref
                LOG.info(
                    "[train r%d/%d] ref/old cache %d/%d groups (%d/%d trajs, %.1fs, %.1f traj/s) | "
                    "sgl_vs_pt_lp_diff=%.5f (max=%.4f)%s",
                    args.round_idx,
                    args.num_rounds,
                    g_idx + 1,
                    len(active_groups),
                    n_trajs_done,
                    n_trajs_total,
                    dt_r,
                    n_trajs_done / max(dt_r, 1e-6),
                    lp_diff_sum / max(1, lp_diff_toks),
                    lp_diff_max,
                    f" | r3_native_agree={r3_ctrl.native_agreement_pct():.2f}%" if r3_ctrl else "",
                )

    mean_infer_train_diff = lp_diff_sum / max(1, lp_diff_toks)
    r3_ref_native_agree = r3_ctrl.native_agreement_pct() if r3_ctrl else 100.0
    if r3_ctrl is not None:
        r3_ctrl.reset_stats()

    # Phase B2: Large-Batch DAPO-Clipped GRPO + R3 Replay + TIS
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
        "[train r%d/%d] Starting Large-Batch R3+TIS GRPO: steps=%d, active_prompts/step=%d, lr=%.2e, kl=%.3f, tis_cap=%.2f",
        args.round_idx,
        args.num_rounds,
        total_steps,
        P,
        args.lr,
        args.kl_coef,
        args.tis_cap,
    )

    t_train_start = time.time()
    metrics_path = args.out_dir / "metrics.jsonl"
    pg_hist: List[float] = []
    kl_hist: List[float] = []
    clip_hist: List[float] = []
    tis_hist: List[float] = []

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
        step_tis = 0.0

        for idx in batch_indices:
            grp = active_groups[idx]
            p_ids = grp["prompt_ids"]
            plen = len(p_ids)
            for tr, ref_lp_cpu in zip(grp["trajectories"], ref_lps[idx]):
                seq_t = torch.tensor([p_ids + tr["comp_ids"]], dtype=torch.long, device=device)
                re_t = _load_r3_slice(slab_mm, tr, num_moe_layers, top_k, device)
                ctx = r3_ctrl.replay(re_t) if (r3_ctrl is not None and re_t is not None) else contextlib.nullcontext()
                # Keep R3 replay active across BOTH forward AND gradient-checkpointing backward recompute!
                with ctx:
                    new_lp = completion_token_logprobs(model, seq_t, plen)
                    ref_lp = ref_lp_cpu.to(device=device, dtype=new_lp.dtype)
                    sgl_lp = (
                        torch.tensor(tr["sglang_lps"], dtype=new_lp.dtype, device=device)
                        if ("sglang_lps" in tr and args.tis_cap > 0.0)
                        else None
                    )
                    loss, pg_loss, kl_val, clip_f, mean_tis = compute_grpo_loss_terms(
                        new_lp=new_lp,
                        old_lp=ref_lp,
                        ref_lp=ref_lp,
                        adv=float(tr["adv"]),
                        eps_low=args.eps_low,
                        eps_high=args.eps_high,
                        kl_coef=args.kl_coef,
                        rollout_lp=sgl_lp,
                        tis_cap=args.tis_cap,
                    )
                    (loss * inv_n).backward()
                step_pg += float(pg_loss.item()) * inv_n
                step_kl += float(kl_val.item()) * inv_n
                step_clip += clip_f * inv_n
                step_tis += mean_tis * inv_n

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        optimizer.step()
        dt = time.time() - t_step

        pg_hist.append(step_pg)
        kl_hist.append(step_kl)
        clip_hist.append(step_clip)
        tis_hist.append(step_tis)

        if step == 1 or step % args.log_every == 0 or step == total_steps:
            elapsed = time.time() - t_train_start
            eta_m = (elapsed / step) * (total_steps - step) / 60.0
            LOG.info(
                "[train r%d/%d] step %d/%d | pg=%.4f | kl=%.4f | clip=%.2f%% | tis=%.3f | gnorm=%.2f | lr=%.2e | %.1fs/step | ETA %.1fm | %s",
                args.round_idx,
                args.num_rounds,
                step,
                total_steps,
                step_pg,
                step_kl,
                100.0 * step_clip,
                step_tis,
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
                    "tis_weight": round(step_tis, 4),
                    "grad_norm": round(grad_norm, 3),
                    "lr": lr_now,
                },
            )

    if r3_ctrl is not None:
        r3_ctrl.uninstall()

    lora_dir = round_dir / "lora_adapter"
    train_stats = {
        "round_idx": args.round_idx,
        "strict_tito": True,
        "enable_r3": bool(args.enable_r3),
        "tis_cap": args.tis_cap,
        "infer_train_mean_abs_lp_diff": round(mean_infer_train_diff, 5),
        "infer_train_max_abs_lp_diff": round(lp_diff_max, 5),
        "r3_ref_native_agree_pct": round(r3_ref_native_agree, 2),
        "active_groups": len(active_groups),
        "total_steps": total_steps,
        "prompts_per_step": P,
        "lr": args.lr,
        "kl_coef": args.kl_coef,
        "mean_pg_loss": round(sum(pg_hist) / max(1, len(pg_hist)), 5),
        "mean_kl": round(sum(kl_hist) / max(1, len(kl_hist)), 5),
        "final_kl": round(kl_hist[-1], 5),
        "mean_clip_frac": round(sum(clip_hist) / max(1, len(clip_hist)), 4),
        "mean_tis_weight": round(sum(tis_hist) / max(1, len(tis_hist)), 4),
        "elapsed_s": round(time.time() - t_train_start, 1),
    }
    save_lora_checkpoint(model, tokenizer, lora_dir, train_stats)
    (round_dir / "train_stats.json").write_text(
        json.dumps(train_stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Free GPU memory completely before lossless CPU BF16 merge
    del optimizer, model, base_model, ref_lps, slab_mm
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


def verify_rl_dataset_safety_lock(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Safety Lock #2: Validates `args.data_dir/manifest.json` (`pruner_hash` match +
    `eval_verified=True` with matching `eval_verified_pruner_hash` for non-smoke runs)
    before booting SGLang or starting GRPO GPU compute.
    """
    require_eval_verified = (not bool(getattr(args, "dry_run_smoke", False))) and (
        not bool(getattr(args, "allow_unverified", False))
    )
    manifest = validate_v3_manifest(
        Path(args.data_dir),
        expected_pruner_hash=getattr(args, "expected_pruner_hash", None),
        require_eval_verified=require_eval_verified,
    )
    LOG.info(
        "[safety-lock] Verified dataset %s (pruner_hash=%s, eval_verified=%s, require_eval_verified=%s)",
        args.data_dir,
        manifest.get("pruner_hash"),
        manifest.get("eval_verified"),
        require_eval_verified,
    )
    return manifest


def _append_safety_lock_flags(cmd: List[str], args: argparse.Namespace) -> None:
    if getattr(args, "allow_unverified", False):
        cmd.append("--allow-unverified")
    if getattr(args, "expected_pruner_hash", None):
        cmd += ["--expected-pruner-hash", str(args.expected_pruner_hash)]


def _run_subprocess(cmd: List[str], phase_label: str, log_file: Path) -> None:
    LOG.info("[orchestrator] >>> Launching %s: %s", phase_label, " ".join(cmd))
    env = os.environ.copy()
    bin_dir = str(Path(cmd[0]).parent)
    # Append venv bin AFTER system paths so /usr/local/cuda/bin/nvcc takes precedence while ninja is found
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
        _append_safety_lock_flags(cmd_eval0, args)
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
            "================ [Round %d/%d] active_model=%s | lr=%.2e | best=%.4f | R3=%s ================",
            r_idx,
            args.num_rounds,
            active_model,
            round_lr,
            state["best_primary_reward"],
            args.enable_r3,
        )

        # Phase A: SGLang Rollout (Strict TITO + R3 routed_experts + rollout logprobs)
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
            if not args.enable_r3:
                cmd_roll.append("--no-r3")
            if args.max_prompts_per_round is not None:
                cmd_roll += ["--max-prompts-per-round", str(args.max_prompts_per_round)]
            if args.dry_run_smoke:
                cmd_roll.append("--dry-run-smoke")
            _append_safety_lock_flags(cmd_roll, args)
            _run_subprocess(cmd_roll, f"round_{r_idx}_rollout", log_file)

        rollout_stats = json.loads(rollout_stats_path.read_text(encoding="utf-8"))
        append_jsonl(metrics_path, {"stage": "iter_grpo_rollout", **rollout_stats})

        # Phase B: Large-Batch GRPO + R3 Replay + TIS + CPU BF16 Merge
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
                "--tis-cap", str(args.tis_cap),
                "--log-every", str(args.log_every),
                "--seed", str(args.seed),
            ]
            if not args.enable_r3:
                cmd_train.append("--no-r3")
            if args.max_active_groups is not None:
                cmd_train += ["--max-active-groups", str(args.max_active_groups)]
            if args.max_train_steps is not None:
                cmd_train += ["--max-train-steps", str(args.max_train_steps)]
            if args.dry_run_smoke:
                cmd_train.append("--dry-run-smoke")
            _append_safety_lock_flags(cmd_train, args)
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
            _append_safety_lock_flags(cmd_eval, args)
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

        # Reclaim large per-round temporary files (active_rollouts.jsonl & routed_experts.u8)
        if not args.keep_rollout_jsonl:
            for tmp_f in (round_dir / "active_rollouts.jsonl", round_dir / "routed_experts.u8"):
                if tmp_f.exists():
                    tmp_f.unlink()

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
        "pipeline": "colab_iterative_full_grpo_tito_r3_tis",
        "init_model": str(args.init_model),
        "best_model": state["best_model"],
        "num_rounds": args.num_rounds,
        "strict_tito": True,
        "enable_r3": bool(args.enable_r3),
        "tis_cap": args.tis_cap,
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
    LOG.info(
        "[DONE] Full Iterative GRPO (Strict TITO + R3 + TIS) complete! Best primary=%.4f | best_model=%s",
        state["best_primary_reward"],
        state["best_model"],
    )
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Colab H100 Time-Sliced Full-Dataset SGLang + Strict TITO + R3 + TIS GRPO"
    )
    ap.add_argument("--mode", choices=["orchestrate", "rollout", "train", "eval"], default="orchestrate")
    ap.add_argument("--init-model", type=Path, default=Path("/content/lfm24b_v3_run/merged_bf16"))
    ap.add_argument("--model-path", type=Path, default=None, help="Used by rollout/train/eval subcommands")
    ap.add_argument("--data-dir", type=Path, default=Path("/content/miles_global_v3"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/lfm24b_v3_full_grpo"))
    ap.add_argument("--round-dir", type=Path, default=None)
    ap.add_argument("--eval-out", type=Path, default=None)

    ap.add_argument("--sglang-python", default="/content/sglang_venv/bin/python")
    ap.add_argument("--train-python", default=sys.executable)
    ap.add_argument("--sglang-mem-fraction", type=float, default=0.88)
    ap.add_argument("--sglang-context-len", type=int, default=8704)
    ap.add_argument("--no-r3", dest="enable_r3", action="store_false", default=True,
                    help="Disable MoE Rollout Routing Replay (enabled by default)")

    ap.add_argument("--num-rounds", type=int, default=5)
    ap.add_argument("--round-idx", type=int, default=1)
    ap.add_argument("--max-prompts-per-round", type=int, default=None)
    ap.add_argument("--rollout-chunk-prompts", type=int, default=256)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.95)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-prompt-len", type=int, default=7680)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--min-reward-spread", type=float, default=0.05)
    ap.add_argument("--std-floor", type=float, default=0.15)

    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--prompts-per-step", type=int, default=32)
    ap.add_argument("--max-active-groups", type=int, default=None)
    ap.add_argument("--max-train-steps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=5.0e-6)
    ap.add_argument("--kl-coef", type=float, default=0.04)
    ap.add_argument("--eps-low", type=float, default=0.20)
    ap.add_argument("--eps-high", type=float, default=0.28)
    ap.add_argument("--tis-cap", type=float, default=2.0)
    ap.add_argument("--log-every", type=int, default=5)

    ap.add_argument("--eval-smoke-samples", type=int, default=64)
    ap.add_argument("--eval-val-samples", type=int, default=512)
    ap.add_argument("--keep-rollout-jsonl", action="store_true")
    ap.add_argument(
        "--expected-pruner-hash",
        default=None,
        help="Safety Lock #2: expected 12-char pruner_hash (defaults to local pruner_grouped_xml.get_pruner_hash() when importable)",
    )
    ap.add_argument(
        "--allow-unverified",
        action="store_true",
        help="Safety Lock #2 bypass: allow non-smoke GRPO even when manifest.json lacks eval_verified=True",
    )
    ap.add_argument("--dry-run-smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )
    fh = logging.FileHandler(args.out_dir / "train.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S"))
    LOG.addHandler(fh)

    # Safety Lock #2: validate dataset manifest before booting SGLang or GPU training
    verify_rl_dataset_safety_lock(args)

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
