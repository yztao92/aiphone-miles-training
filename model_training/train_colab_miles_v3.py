#!/usr/bin/env python3
"""
Unified Colab Full-Pipeline Trainer for `miles_global_v3`:
  Stage 1: Multi-Turn Assistant-Only BF16 LoRA SFT  (`sft_train.jsonl` / `sft_val.jsonl`)
  Stage 2: Precomputed-Ref Small-Beta DPO           (`dpo_train.jsonl` / `dpo_val.jsonl`)
  (Default `--stage all` / `--stage sft_dpo` runs SFT -> DPO [-> `--merge-export`];
   run full-dataset GRPO via `train_colab_iterative_rl.py` using SGLang + Strict TITO + R3 + TIS.
   Optional inline `--stage grpo` remains available with `lora_dropout=0.0` parity + best-weight reload.)

Designed for single-GPU Google Colab runtimes with ZERO extra pip dependencies beyond
pre-installed `torch`, `transformers`, and `peft`:
  - `--preset h100_24b` : Colab H100 (80GB) + `LiquidAI/LFM2-24B-A2B` (BF16 LoRA)
  - `--preset a100_8b`  : Colab A100 (40GB) + `LiquidAI/LFM2-8B-A1B`  (BF16 LoRA)

Key Miles / Multi-Model (LFM2, Qwen3.5, LFM2.5, Inkling) parity guarantees:
  1. Prefix-diff multi-turn Assistant-only LossMask (exact match to Miles `MultiTurnLossMaskGenerator`,
     works identically whether the model's Jinja template has `{% generation %}` or not).
  2. Top-level `tools` passed ONLY when non-empty (`android_gxml` rows omit tools cleanly), and
     `enable_thinking=False` passed safely whenever supported by the tokenizer template (e.g. Qwen3.5).
  3. Native tool tags (`<|tool_call_start|>`, `<|tool_call_end|>`, `<tool_call>`, `</tool_call>`)
     preserved during decoding (`skip_special_tokens=False`, stripping only end-of-turn / pad markers).
  4. Dynamic `nn.Linear` discovery (`q_proj`, `k_proj`, `v_proj`, `out_proj`, `in_proj`, `w1`, `w2`, `w3`,
     `o_proj`, `gate_proj`, `up_proj`, `down_proj`; on HF `Lfm2MoeForCausalLM`, fused 3D MoE expert params
     stay frozen while attention + dense FFN projections adapt cleanly), never touching `lm_head`, 1D Conv,
     Norm, or router gate weights.
  5. Tail-only `lm_head` logits computation for DPO & GRPO to keep peak VRAM low on 8K-10K sequences.
  6. Dataset Safety Lock #2: verifies `manifest.json`, `pruner_hash`, and `eval_verified` before GPU training.
"""

from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import inspect
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from model_training.miles_reward import score_miles_sample  # noqa: E402

LOG = logging.getLogger("train_colab_miles_v3")

V3_RELEASE_BASE = (
    "https://github.com/yztao92/aiphone-miles-training/releases/download/miles-global-v3-data"
)
V3_TARBALL_NAME = "miles_global_v3_dataset.tar.gz"
V3_SHA256_NAME = "miles_global_v3_dataset.tar.gz.sha256"

# Candidate nn.Linear leaf names for LFM2 / LFM2-MoE (plus Llama/Qwen fallback).
LFM2_LINEAR_CANDIDATES: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "out_proj",
    "in_proj",
    "w1",
    "w2",
    "w3",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

PRESETS: Dict[str, Dict[str, Any]] = {
    "h100_24b": {
        "model_id": "LiquidAI/LFM2-24B-A2B",
        "lora_r": 64,
        "lora_alpha": 128,
        "lora_dropout": 0.05,
        "sft_max_seq_len": 10240,
        "sft_epochs": 1.0,
        "sft_lr": 1.0e-4,
        "sft_grad_accum": 32,
        "sft_eval_samples": 256,
        "sft_save_every": 300,
        "dpo_max_seq_len": 8192,
        "dpo_epochs": 1.0,
        "dpo_lr": 2.0e-5,
        "dpo_beta": 0.10,
        "dpo_sft_anchor": 0.05,
        "dpo_grad_accum": 16,
        "dpo_save_every": 200,
        "grpo_max_prompt_len": 7680,
        "grpo_max_new_tokens": 512,
        "grpo_max_samples": 3200,
        "grpo_group_size": 4,
        "grpo_prompts_per_step": 4,
        "grpo_lr": 5.0e-6,
        "grpo_kl_coef": 0.02,
        "grpo_eps_clip": 0.20,
        "grpo_eps_clip_high": 0.28,
        "grpo_temperature": 0.80,
        "grpo_eval_every": 40,
        "grpo_save_every": 40,
    },
    "a100_8b": {
        "model_id": "LiquidAI/LFM2-8B-A1B",
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
        "sft_max_seq_len": 10240,
        "sft_epochs": 1.0,
        "sft_lr": 1.5e-4,
        "sft_grad_accum": 32,
        "sft_eval_samples": 256,
        "sft_save_every": 200,
        "dpo_max_seq_len": 6144,
        "dpo_epochs": 1.0,
        "dpo_lr": 2.5e-5,
        "dpo_beta": 0.10,
        "dpo_sft_anchor": 0.05,
        "dpo_grad_accum": 16,
        "dpo_save_every": 150,
        "grpo_max_prompt_len": 7680,
        "grpo_max_new_tokens": 512,
        "grpo_max_samples": 3200,
        "grpo_group_size": 4,
        "grpo_prompts_per_step": 4,
        "grpo_lr": 8.0e-6,
        "grpo_kl_coef": 0.02,
        "grpo_eps_clip": 0.20,
        "grpo_eps_clip_high": 0.28,
        "grpo_temperature": 0.80,
        "grpo_eval_every": 50,
        "grpo_save_every": 50,
    },
}


# ---------------------------------------------------------------------------
# Pure-Python Data, Template, Masking & Reward Helpers (Unit-Testable Offline)
# ---------------------------------------------------------------------------


def load_jsonl(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _unwrap_token_ids(out: Any) -> List[int]:
    """Handles transformers 4.x (`list[int]`) and 5.x (`BatchEncoding` / dict)."""
    if isinstance(out, Mapping):
        ids = out["input_ids"]
    elif hasattr(out, "input_ids"):
        ids = out.input_ids
    else:
        ids = out
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def _tokenizer_supports_enable_thinking(tokenizer: Any) -> bool:
    """
    Returns True iff `tokenizer` explicitly declares `enable_thinking` support in its
    `chat_template` (e.g. Qwen3.5 / LFM2.5 thinking templates) or `apply_chat_template`
    method signature. Keeps non-thinking tokenizers (e.g. LFM2) 100% untouched.
    """
    tmpl = getattr(tokenizer, "chat_template", None)
    if isinstance(tmpl, str) and "enable_thinking" in tmpl:
        return True
    if isinstance(tmpl, Mapping) and any(
        isinstance(v, str) and "enable_thinking" in v for v in tmpl.values()
    ):
        return True
    fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(fn):
        try:
            sig = inspect.signature(fn)
            if "enable_thinking" in sig.parameters:
                return True
        except (TypeError, ValueError):
            pass
    return False


def apply_chat_ids(
    tokenizer: Any,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    add_generation_prompt: bool = False,
    enable_thinking: Optional[bool] = False,
) -> List[int]:
    kwargs: Dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
    }
    if tools:
        kwargs["tools"] = tools
    if enable_thinking is not None and _tokenizer_supports_enable_thinking(tokenizer):
        kwargs["enable_thinking"] = enable_thinking
    try:
        out = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError as exc:
        if "enable_thinking" in kwargs and "enable_thinking" in str(exc):
            kwargs.pop("enable_thinking", None)
            out = tokenizer.apply_chat_template(messages, **kwargs)
        else:
            raise
    return _unwrap_token_ids(out)


def _find_subseq_start(haystack: Sequence[int], needle: Sequence[int], min_pos: int = 0) -> int:
    if not needle:
        return min_pos
    n_len = len(needle)
    limit = len(haystack) - n_len + 1
    for i in range(max(0, min_pos), limit):
        if list(haystack[i : i + n_len]) == list(needle):
            return i
    return -1


def encode_sft_multiturn_row(
    row: Dict[str, Any],
    tokenizer: Any,
    max_seq_len: int,
) -> Optional[Dict[str, Any]]:
    """
    Miles-parity multi-turn Assistant-only SFT encoder.
    Uses incremental prefix diff so it works identically on templates with or without
    `{% generation %}` markers, and never truncates long T3A/multi-turn tails.
    """
    messages = row.get("messages") or []
    if not messages:
        return None
    meta = row.get("metadata") or {}
    tools = meta.get("tools") or row.get("tools")
    if not isinstance(tools, list) or len(tools) == 0:
        tools = None

    full_ids = apply_chat_ids(tokenizer, messages, tools=tools, add_generation_prompt=False)
    if len(full_ids) < 4 or len(full_ids) > max_seq_len:
        return None

    labels = [-100] * len(full_ids)
    cursor = 0
    for idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        prefix_ids = apply_chat_ids(
            tokenizer, messages[:idx], tools=tools, add_generation_prompt=True
        )
        upto_ids = apply_chat_ids(
            tokenizer, messages[: idx + 1], tools=tools, add_generation_prompt=False
        )
        # Fast exact prefix match (standard for deterministic Jinja templates)
        if (
            len(prefix_ids) <= len(upto_ids) <= len(full_ids)
            and full_ids[: len(prefix_ids)] == prefix_ids
            and full_ids[: len(upto_ids)] == upto_ids
        ):
            start, end = len(prefix_ids), len(upto_ids)
        else:
            # Fallback if template slightly normalizes past turns (e.g. stripping past thinking)
            resp_slice = upto_ids[len(prefix_ids) :]
            found = _find_subseq_start(full_ids, resp_slice, min_pos=cursor)
            if found < 0:
                return None
            start, end = found, found + len(resp_slice)
        for pos in range(start, end):
            labels[pos] = full_ids[pos]
        cursor = end

    supervised = sum(1 for x in labels if x != -100)
    if supervised <= 0:
        return None
    return {
        "input_ids": full_ids,
        "labels": labels,
        "supervised_tokens": supervised,
        "bucket": str(meta.get("bucket") or "unknown"),
    }


def encode_dpo_row(
    row: Dict[str, Any],
    tokenizer: Any,
    max_seq_len: int,
) -> Optional[Dict[str, Any]]:
    """
    Miles/LFM-parity DPO pair encoder that injects top-level `tools` and properly renders
    `chosen` / `rejected` messages containing structured `tool_calls` (with `dict` arguments).
    """
    prompt_msgs = row.get("prompt") or []
    chosen_msgs = row.get("chosen") or []
    rejected_msgs = row.get("rejected") or []
    if not prompt_msgs or not chosen_msgs or not rejected_msgs:
        return None
    meta = row.get("metadata") or {}
    tools = row.get("tools") if row.get("tools") is not None else meta.get("tools")
    if not isinstance(tools, list) or len(tools) == 0:
        tools = None

    prompt_ids = apply_chat_ids(tokenizer, prompt_msgs, tools=tools, add_generation_prompt=True)
    chosen_ids = apply_chat_ids(
        tokenizer, prompt_msgs + chosen_msgs, tools=tools, add_generation_prompt=False
    )
    rejected_ids = apply_chat_ids(
        tokenizer, prompt_msgs + rejected_msgs, tools=tools, add_generation_prompt=False
    )

    plen = len(prompt_ids)
    if plen <= 0 or len(chosen_ids) <= plen or len(rejected_ids) <= plen:
        return None
    if len(chosen_ids) > max_seq_len or len(rejected_ids) > max_seq_len:
        return None
    if chosen_ids[:plen] != prompt_ids or rejected_ids[:plen] != prompt_ids:
        return None
    if chosen_ids == rejected_ids:
        return None

    return {
        "prompt_len": plen,
        "chosen_ids": chosen_ids,
        "rejected_ids": rejected_ids,
        "subtype": str(meta.get("subtype") or ""),
    }


def extract_last_user_text(prompt_msgs: Sequence[Dict[str, Any]]) -> str:
    for m in reversed(prompt_msgs):
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            return m["content"]
    return ""


def clean_generated_completion(raw_text: str, tokenizer: Any = None) -> str:
    """
    Cleans end-of-turn / pad markers while PRESERVING native tool tags
    (`<|tool_call_start|>`, `<|tool_call_end|>`, `<tool_call>`, `</tool_call>`).
    """
    text = raw_text
    stop_tokens = [
        "<|im_end|>",
        "<|endoftext|>",
        "<|end_of_text|>",
        "<|content_model_end_sampling|>",
    ]
    if tokenizer is not None:
        for attr in ("eos_token", "pad_token"):
            tok_str = getattr(tokenizer, attr, None)
            if isinstance(tok_str, str) and tok_str and tok_str not in stop_tokens:
                stop_tokens.append(tok_str)
    for st in stop_tokens:
        if st in text:
            text = text.split(st, 1)[0]
    return text.strip()


def stratified_sample_rl_rows(
    rows: Sequence[Dict[str, Any]],
    max_samples: int,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Stratified subsampler preserving exact bucket & subtype ratios across `rl_train.jsonl`
    so smaller Colab GRPO runs keep the full 30/25/45 balance and all 26 subtypes.
    """
    if max_samples <= 0 or len(rows) <= max_samples:
        out = list(rows)
        random.Random(seed).shuffle(out)
        return out

    rng = random.Random(seed)
    by_subtype: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        meta = r.get("metadata") or {}
        key = f"{meta.get('bucket', 'unk')}::{meta.get('subtype', 'unk')}"
        by_subtype[key].append(r)

    total = len(rows)
    selected: List[Dict[str, Any]] = []
    remainders: List[Tuple[float, str, List[Dict[str, Any]]]] = []
    for key in sorted(by_subtype.keys()):
        pool = list(by_subtype[key])
        rng.shuffle(pool)
        exact = max_samples * (len(pool) / total)
        take = min(len(pool), max(1, int(math.floor(exact))))
        selected.extend(pool[:take])
        if take < len(pool):
            remainders.append((exact - take, key, pool[take:]))

    if len(selected) > max_samples:
        rng.shuffle(selected)
        selected = selected[:max_samples]
    elif len(selected) < max_samples:
        remainders.sort(key=lambda x: x[0], reverse=True)
        need = max_samples - len(selected)
        idx = 0
        while need > 0 and remainders:
            _, _, leftover = remainders[idx % len(remainders)]
            if leftover:
                selected.append(leftover.pop())
                need -= 1
            else:
                remainders.pop(idx % len(remainders))
                continue
            idx += 1

    rng.shuffle(selected)
    return selected


def encode_grpo_prompt_row(
    row: Dict[str, Any],
    tokenizer: Any,
    max_prompt_len: int,
) -> Optional[Dict[str, Any]]:
    prompt_msgs = row.get("prompt") or []
    if not prompt_msgs:
        return None
    meta = row.get("metadata") or {}
    tools = row.get("tools")
    if not isinstance(tools, list) or len(tools) == 0:
        tools = None
    prompt_ids = apply_chat_ids(tokenizer, prompt_msgs, tools=tools, add_generation_prompt=True)
    if len(prompt_ids) < 4 or len(prompt_ids) > max_prompt_len:
        return None
    return {
        "prompt_ids": prompt_ids,
        "label": row.get("label"),
        "metadata": meta,
        "user_prompt": extract_last_user_text(prompt_msgs),
        "bucket": str(meta.get("bucket") or "unknown"),
        "subtype": str(meta.get("subtype") or "unknown"),
    }


def score_grpo_completion(
    completion_text: str,
    item: Dict[str, Any],
) -> float:
    res = score_miles_sample(
        response_text=completion_text,
        label=item["label"],
        metadata=item["metadata"],
    )
    return float(res["score"])


def compute_group_advantages(rewards: Sequence[float], eps: float = 1e-4) -> Tuple[List[float], bool]:
    """Returns `(advantages, has_variance)` for a GRPO group."""
    if not rewards:
        return [], False
    mean_r = sum(rewards) / len(rewards)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std_r = math.sqrt(var_r)
    if std_r < 1e-6:
        return [0.0 for _ in rewards], False
    return [(r - mean_r) / (std_r + eps) for r in rewards], True


def discover_lora_target_modules(
    model: Any,
    candidates: Sequence[str] = LFM2_LINEAR_CANDIDATES,
    exclude: Sequence[str] = ("lm_head", "gate"),
) -> List[str]:
    """Inspects actual `nn.Linear` leaf names in `model` so LFM2 MoE targets never mismatch."""
    import torch.nn as nn

    found: set[str] = set()
    excl = set(exclude)
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            leaf = name.split(".")[-1]
            if leaf not in excl:
                found.add(leaf)
    chosen = [c for c in candidates if c in found]
    if not chosen:
        chosen = sorted(found)
    return chosen


# ---------------------------------------------------------------------------
# Dataset Safety Lock #2 & Auto-Download Helper (`miles-global-v3-data`)
# ---------------------------------------------------------------------------

V3_REQUIRED_FILES: Tuple[str, ...] = (
    "sft_train.jsonl",
    "sft_val.jsonl",
    "dpo_train.jsonl",
    "dpo_val.jsonl",
    "rl_train.jsonl",
    "rl_smoke_128.jsonl",
    "manifest.json",
)


def resolve_expected_pruner_hash(expected_pruner_hash: Optional[str] = None) -> Optional[str]:
    """
    Returns the expected 12-char `pruner_hash`: explicit CLI override takes precedence,
    otherwise queries local `pruner_grouped_xml.get_pruner_hash()` if importable.
    """
    if expected_pruner_hash is not None and str(expected_pruner_hash).strip():
        return str(expected_pruner_hash).strip()
    try:
        from model_training.pruner_grouped_xml import get_pruner_hash
        return str(get_pruner_hash()).strip()
    except Exception:
        try:
            from pruner_grouped_xml import get_pruner_hash  # type: ignore[import-not-found]
            return str(get_pruner_hash()).strip()
        except Exception:
            return None


def validate_v3_manifest(
    data_dir: Path,
    *,
    expected_pruner_hash: Optional[str] = None,
    require_eval_verified: bool = True,
) -> Dict[str, Any]:
    """
    Safety Lock #2: Verifies `data_dir/manifest.json` exists, matches the active
    `pruner_hash` (when `pruner_grouped_xml` is importable or `--expected-pruner-hash`
    is given), and — for non-smoke GPU runs — carries a valid `eval_verified=True`
    stamp whose `eval_verified_pruner_hash == pruner_hash`.
    """
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"[SAFETY LOCK #2] Missing manifest.json in {data_dir}. "
            f"Refusing to train on unversioned dataset (rebuild or re-download miles_global_v3)."
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"[SAFETY LOCK #2] Corrupted manifest.json at {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"[SAFETY LOCK #2] manifest.json at {manifest_path} must be a JSON object.")

    actual_hash = manifest.get("pruner_hash")
    exp_hash = resolve_expected_pruner_hash(expected_pruner_hash)
    if exp_hash:
        if not isinstance(actual_hash, str) or actual_hash.strip() != exp_hash:
            raise RuntimeError(
                f"[SAFETY LOCK #2] Stale/mismatched dataset pruner_hash in {manifest_path}: "
                f"manifest.pruner_hash={actual_hash!r} != expected={exp_hash!r}. "
                f"Wipe cached dataset and re-download/rebuild miles_global_v3, or pass "
                f"--expected-pruner-hash to override intentionally."
            )

    if require_eval_verified:
        ev_flag = manifest.get("eval_verified")
        ev_hash = manifest.get("eval_verified_pruner_hash")
        valid_hash_str = isinstance(actual_hash, str) and bool(actual_hash.strip())
        if ev_flag is not True or not valid_hash_str or ev_hash != actual_hash:
            raise RuntimeError(
                f"[SAFETY LOCK #2] Refusing to launch full GPU training on unverified dataset "
                f"({manifest_path}): eval_verified={ev_flag!r}, "
                f"eval_verified_pruner_hash={ev_hash!r}, pruner_hash={actual_hash!r}. "
                f"Verify the pruner on AndroidWorld eval and stamp manifest.json via "
                f"`build_miles_global_dataset.py --eval-verified-report <report>`, "
                f"or pass --allow-unverified (or --dry-run-smoke) to bypass intentionally."
            )
    return manifest


def _wipe_directory_contents(directory: Path) -> None:
    if not directory.exists():
        return
    for child in directory.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink(missing_ok=True)


def ensure_v3_dataset(
    data_dir: Path,
    auto_download: bool,
    *,
    expected_pruner_hash: Optional[str] = None,
    allow_unverified: bool = False,
    dry_run_smoke: bool = False,
) -> Path:
    require_eval_verified = (not dry_run_smoke) and (not allow_unverified)
    exp_hash = resolve_expected_pruner_hash(expected_pruner_hash)

    has_all_files = all((data_dir / f).exists() for f in V3_REQUIRED_FILES)
    if has_all_files:
        stale_reason: Optional[str] = None
        if exp_hash:
            try:
                cur_manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
                cur_hash = cur_manifest.get("pruner_hash") if isinstance(cur_manifest, dict) else None
            except Exception as exc:
                cur_hash = None
                stale_reason = f"unreadable manifest.json ({exc})"
            if stale_reason is None and (not isinstance(cur_hash, str) or cur_hash.strip() != exp_hash):
                stale_reason = f"manifest.pruner_hash={cur_hash!r} != expected={exp_hash!r}"

        if stale_reason is None:
            manifest = validate_v3_manifest(
                data_dir,
                expected_pruner_hash=expected_pruner_hash,
                require_eval_verified=require_eval_verified,
            )
            LOG.info(
                "[data] Using verified V3 dataset at %s (pruner_hash=%s, eval_verified=%s)",
                data_dir,
                manifest.get("pruner_hash"),
                manifest.get("eval_verified"),
            )
            return data_dir

        if not auto_download:
            # Delegate to validate_v3_manifest so the exact Safety Lock error is raised
            validate_v3_manifest(
                data_dir,
                expected_pruner_hash=expected_pruner_hash,
                require_eval_verified=require_eval_verified,
            )

        LOG.warning(
            "[data] Stale cached V3 dataset at %s (%s). Wiping cache and re-downloading release...",
            data_dir,
            stale_reason,
        )
        _wipe_directory_contents(data_dir)
    else:
        if not auto_download:
            missing = [f for f in V3_REQUIRED_FILES if not (data_dir / f).exists()]
            raise FileNotFoundError(
                f"Missing V3 dataset files in {data_dir}: {missing} (pass --auto-download-v3)"
            )
        if data_dir.exists():
            LOG.warning(
                "[data] Incomplete V3 dataset cache at %s; wiping before clean download...",
                data_dir,
            )
            _wipe_directory_contents(data_dir)

    data_dir.mkdir(parents=True, exist_ok=True)
    tar_path = data_dir / V3_TARBALL_NAME
    sha_path = data_dir / V3_SHA256_NAME
    for fname, dest in ((V3_SHA256_NAME, sha_path), (V3_TARBALL_NAME, tar_path)):
        url = f"{V3_RELEASE_BASE}/{fname}"
        LOG.info("[data] Downloading %s -> %s", url, dest)
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(dest), url], check=True)

    expected_sha = sha_path.read_text(encoding="utf-8").strip().split()[0].lower()
    h = hashlib.sha256()
    with tar_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual_sha = h.hexdigest().lower()
    if actual_sha != expected_sha:
        raise ValueError(f"SHA256 mismatch for {tar_path}: expected={expected_sha}, actual={actual_sha}")
    LOG.info("[data] SHA256 verified (%s). Extracting...", actual_sha[:16])

    with tarfile.open(tar_path, "r:gz") as tf:
        if sys.version_info >= (3, 12):
            tf.extractall(path=data_dir, filter="data")
        else:
            tf.extractall(path=data_dir)
    tar_path.unlink(missing_ok=True)
    sha_path.unlink(missing_ok=True)

    manifest = validate_v3_manifest(
        data_dir,
        expected_pruner_hash=expected_pruner_hash,
        require_eval_verified=require_eval_verified,
    )
    LOG.info(
        "[data] V3 dataset ready & verified at %s (pruner_hash=%s, eval_verified=%s)",
        data_dir,
        manifest.get("pruner_hash"),
        manifest.get("eval_verified"),
    )
    return data_dir


# ---------------------------------------------------------------------------
# GPU Model, Tail-Logit, SFT, DPO & GRPO Training Loops
# ---------------------------------------------------------------------------


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_ratio: float = 0.05, min_ratio: float = 0.1) -> float:
    if total_steps <= 1:
        return base_lr
    warmup = max(1, int(total_steps * warmup_ratio))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    progress = min(1.0, float(step - warmup) / float(max(1, total_steps - warmup)))
    cos_val = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cos_val)


def _get_backbone_and_lm_head(model: Any) -> Tuple[Any, Any]:
    """Resolves `(transformer_backbone, lm_head)` through PEFT wrappers cleanly."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(base, "model", None)
    lm_head = getattr(base, "lm_head", None)
    return backbone, lm_head


def completion_token_logprobs(
    model: Any,
    input_ids: Any,
    prompt_len: int,
) -> Any:
    """
    Computes exact log p(y_t | x, y_{<t}) for completion tokens `t in [prompt_len, L-1]`
    for a single sequence `input_ids` of shape `[1, L]`, materializing `lm_head` logits
    ONLY on the completion slice (huge VRAM savings on long prompts).
    Returns 1D float32 tensor of shape `[L - prompt_len]`.
    """
    import torch
    import torch.nn.functional as F

    seq_len = input_ids.shape[1]
    assert seq_len > prompt_len >= 1
    backbone, lm_head = _get_backbone_and_lm_head(model)
    if backbone is not None and lm_head is not None:
        out = backbone(input_ids=input_ids, use_cache=False, return_dict=True)
        hidden = out.last_hidden_state[:, prompt_len - 1 : seq_len - 1, :]
        logits = lm_head(hidden).float()
    else:
        out = model(input_ids=input_ids, use_cache=False, return_dict=True)
        logits = out.logits[:, prompt_len - 1 : seq_len - 1, :].float()

    targets = input_ids[:, prompt_len:seq_len]
    nll = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        reduction="none",
    )
    return -nll  # [comp_len]


def sft_sequence_loss(model: Any, input_ids: Any, labels: Any) -> Tuple[Any, int]:
    """
    Computes exact Assistant-only per-token NLL loss for a `[1, L]` sequence,
    projecting `lm_head` ONLY on supervised positions to minimize peak VRAM!
    """
    import torch
    import torch.nn.functional as F

    shift_labels = labels[:, 1:]  # [1, L-1]
    valid_mask = shift_labels.ne(-100)
    num_tokens = int(valid_mask.sum().item())
    if num_tokens == 0:
        return input_ids.new_zeros((), dtype=torch.float32, requires_grad=True), 0

    backbone, lm_head = _get_backbone_and_lm_head(model)
    if backbone is not None and lm_head is not None:
        out = backbone(input_ids=input_ids, use_cache=False, return_dict=True)
        hidden = out.last_hidden_state[:, :-1, :]  # [1, L-1, H]
        sel_hidden = hidden[valid_mask]  # [N_sup, H]
        sel_logits = lm_head(sel_hidden).float()  # [N_sup, V]
        sel_targets = shift_labels[valid_mask]
        loss = F.cross_entropy(sel_logits, sel_targets, reduction="mean")
        return loss, num_tokens

    out = model(input_ids=input_ids, use_cache=False, return_dict=True)
    logits = out.logits[:, :-1, :].float()
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="mean",
    )
    return loss, num_tokens


def set_lora_dropout(model: Any, p: float = 0.0) -> Dict[Any, float]:
    """
    Sets dropout probability `p` on every PEFT LoRA dropout module in `model` and
    returns `{module: old_p}` so callers can restore previous values. Prevents the
    eval()-vs-train() logprob mismatch that corrupts on-policy GRPO KL/PG losses.
    """
    import torch.nn as nn

    prev: Dict[Any, float] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Dropout) and "lora_dropout" in name:
            if mod not in prev:
                prev[mod] = float(mod.p)
            mod.p = float(p)
        elif hasattr(mod, "lora_dropout") and isinstance(getattr(mod, "lora_dropout"), nn.ModuleDict):
            for sub in mod.lora_dropout.values():
                if isinstance(sub, nn.Dropout):
                    if sub not in prev:
                        prev[sub] = float(sub.p)
                    sub.p = float(p)
    return prev


def restore_lora_dropout(prev: Dict[Any, float]) -> None:
    for mod, old_p in prev.items():
        mod.p = float(old_p)


def reload_lora_adapter_weights(model: Any, adapter_dir: Optional[Path]) -> bool:
    """Reloads `adapter_dir/adapter_model.safetensors` into the live PEFT model in-place."""
    if adapter_dir is None:
        return False
    best_sf = adapter_dir / "adapter_model.safetensors"
    if not best_sf.exists():
        return False
    from safetensors.torch import load_file

    sd = load_file(str(best_sf))
    live_sd = model.state_dict()
    reloaded = 0
    for k in live_sd:
        if "lora_" in k:
            kc = k.replace(".default.", ".")
            if kc in sd:
                live_sd[k].copy_(sd[kc].to(device=live_sd[k].device, dtype=live_sd[k].dtype))
                reloaded += 1
    return reloaded > 0


def resolve_pipeline_stages(stage: str) -> List[str]:
    """
    Maps CLI `--stage` to ordered stage list.
    Both `--stage all` and `--stage sft_dpo` run SFT -> DPO (skipping inline HF GRPO;
    use `train_colab_iterative_rl.py` for full SGLang+TITO+R3+TIS GRPO, or pass
    `--stage grpo` explicitly).
    """
    if stage in ("all", "sft_dpo"):
        return ["sft", "dpo"]
    return [stage]


def save_lora_checkpoint(model: Any, tokenizer: Any, save_dir: Path, meta: Optional[Dict[str, Any]] = None) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    if meta:
        (save_dir / "train_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )


def snapshot_trainable_params(model: Any) -> Dict[str, Any]:
    return {k: p.detach().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}


def load_trainable_params(model: Any, snap: Dict[str, Any]) -> None:
    for k, p in model.named_parameters():
        if k in snap:
            p.data.copy_(snap[k].to(device=p.device, dtype=p.dtype))


def sync_dir_to_mirror(src: Path, mirror_root: Optional[Path]) -> None:
    if mirror_root is None:
        return
    dst = mirror_root / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    LOG.info("[backup] Synced %s -> %s", src, dst)


def gpu_mem_gb() -> str:
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    alloc = torch.cuda.memory_allocated() / (1024 ** 3)
    peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
    return f"alloc={alloc:.1f}GB peak={peak:.1f}GB"


def evaluate_sft_val(
    model: Any,
    val_items: Sequence[Dict[str, Any]],
    device: Any,
) -> float:
    import torch

    model.eval()
    total_nll = 0.0
    total_tok = 0
    with torch.no_grad():
        for item in val_items:
            ids = torch.tensor([item["input_ids"]], dtype=torch.long, device=device)
            lbl = torch.tensor([item["labels"]], dtype=torch.long, device=device)
            loss, ntok = sft_sequence_loss(model, ids, lbl)
            total_nll += float(loss.item()) * ntok
            total_tok += ntok
    model.train()
    return total_nll / max(1, total_tok)


def run_stage_sft(
    model: Any,
    tokenizer: Any,
    data_dir: Path,
    out_dir: Path,
    backup_dir: Optional[Path],
    args: argparse.Namespace,
    device: Any,
) -> Path:
    import torch

    LOG.info("================ [Stage 1] BF16 LoRA SFT ================")
    train_file = data_dir / ("sft_smoke_128.jsonl" if args.dry_run_smoke else "sft_train.jsonl")
    val_file = data_dir / ("sft_smoke_128.jsonl" if args.dry_run_smoke else "sft_val.jsonl")

    raw_train = load_jsonl(train_file, limit=32 if args.dry_run_smoke else args.sft_max_samples)
    raw_val = load_jsonl(val_file, limit=16 if args.dry_run_smoke else args.sft_eval_samples)

    t0 = time.time()
    train_items: List[Dict[str, Any]] = []
    skipped = 0
    for r in raw_train:
        enc = encode_sft_multiturn_row(r, tokenizer, max_seq_len=args.sft_max_seq_len)
        if enc is None:
            skipped += 1
        else:
            train_items.append(enc)
    val_items = [
        x for x in (encode_sft_multiturn_row(r, tokenizer, max_seq_len=args.sft_max_seq_len) for r in raw_val)
        if x is not None
    ]
    LOG.info(
        "[SFT] Encoded train=%d (skipped_over_%d=%d), val=%d in %.1fs",
        len(train_items), args.sft_max_seq_len, skipped, len(val_items), time.time() - t0,
    )
    if not train_items:
        raise RuntimeError("No valid SFT training items after encoding/length filtering.")

    grad_accum = 4 if args.dry_run_smoke else args.sft_grad_accum
    if args.dry_run_smoke:
        total_opt_steps = 3
    else:
        steps_per_epoch = max(1, len(train_items) // grad_accum)
        total_opt_steps = max(1, int(round(steps_per_epoch * args.sft_epochs)))
        if args.sft_max_steps is not None and args.sft_max_steps > 0:
            total_opt_steps = min(total_opt_steps, args.sft_max_steps)

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    init_val_loss = evaluate_sft_val(model, val_items, device)
    LOG.info("[SFT] Step 0 val_loss=%.4f (%s)", init_val_loss, gpu_mem_gb())
    append_jsonl(out_dir / "metrics.jsonl", {"stage": "sft", "step": 0, "val_loss": round(init_val_loss, 5)})

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.sft_lr, weight_decay=0.01, betas=(0.9, 0.95))

    rng = random.Random(args.seed)
    order = list(range(len(train_items)))
    rng.shuffle(order)
    cursor = 0

    best_val = init_val_loss
    best_dir = out_dir / "stage1_sft_best"
    last_dir = out_dir / "stage1_sft_last"
    save_lora_checkpoint(model, tokenizer, best_dir, {"stage": "sft", "step": 0, "val_loss": init_val_loss})

    model.train()
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    t_start = time.time()
    running_tok = 0

    for opt_step in range(1, total_opt_steps + 1):
        lr_now = _cosine_lr(opt_step - 1, total_opt_steps, args.sft_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_sup_tok = 0
        step_seq_tok = 0
        t_step = time.time()

        for _ in range(grad_accum):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            item = train_items[order[cursor]]
            cursor += 1
            ids = torch.tensor([item["input_ids"]], dtype=torch.long, device=device)
            lbl = torch.tensor([item["labels"]], dtype=torch.long, device=device)
            loss, ntok = sft_sequence_loss(model, ids, lbl)
            (loss / float(grad_accum)).backward()
            step_loss += float(loss.item()) / float(grad_accum)
            step_sup_tok += ntok
            step_seq_tok += len(item["input_ids"])

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        optimizer.step()
        running_tok += step_seq_tok
        dt = time.time() - t_step

        if opt_step == 1 or opt_step % args.log_every == 0 or opt_step == total_opt_steps:
            elapsed = time.time() - t_start
            eta_m = (elapsed / opt_step) * (total_opt_steps - opt_step) / 60.0
            LOG.info(
                "[SFT] step %d/%d | loss=%.4f | gnorm=%.2f | lr=%.2e | %.1fs/step | %.0f tok/s | ETA %.1fm | %s",
                opt_step, total_opt_steps, step_loss, grad_norm, lr_now, dt,
                step_seq_tok / max(dt, 1e-3), eta_m, gpu_mem_gb(),
            )
            append_jsonl(
                out_dir / "metrics.jsonl",
                {
                    "stage": "sft",
                    "step": opt_step,
                    "loss": round(step_loss, 5),
                    "grad_norm": round(grad_norm, 3),
                    "lr": lr_now,
                    "tok_per_s": round(step_seq_tok / max(dt, 1e-3), 1),
                },
            )

        if (opt_step % args.sft_save_every == 0) or (opt_step == total_opt_steps):
            val_loss = evaluate_sft_val(model, val_items, device)
            LOG.info("[SFT] Eval step %d | val_loss=%.4f (best=%.4f)", opt_step, val_loss, best_val)
            append_jsonl(
                out_dir / "metrics.jsonl",
                {"stage": "sft", "step": opt_step, "val_loss": round(val_loss, 5)},
            )
            save_lora_checkpoint(model, tokenizer, last_dir, {"stage": "sft", "step": opt_step, "val_loss": val_loss})
            if val_loss <= best_val:
                best_val = val_loss
                save_lora_checkpoint(model, tokenizer, best_dir, {"stage": "sft", "step": opt_step, "val_loss": val_loss})
                sync_dir_to_mirror(best_dir, backup_dir)

    del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    LOG.info("[SFT] Finished. Best val_loss=%.4f saved at %s", best_val, best_dir)
    return best_dir


def evaluate_dpo_val(
    model: Any,
    val_items: Sequence[Dict[str, Any]],
    ref_lps: Sequence[Tuple[float, float]],
    beta: float,
    device: Any,
) -> Dict[str, float]:
    import torch

    model.eval()
    wins = 0
    raw_wins = 0
    margins: List[float] = []
    with torch.no_grad():
        for item, (ref_c, ref_r) in zip(val_items, ref_lps):
            plen = item["prompt_len"]
            c_ids = torch.tensor([item["chosen_ids"]], dtype=torch.long, device=device)
            r_ids = torch.tensor([item["rejected_ids"]], dtype=torch.long, device=device)
            cur_c = float(completion_token_logprobs(model, c_ids, plen).sum().item())
            cur_r = float(completion_token_logprobs(model, r_ids, plen).sum().item())
            margin = beta * ((cur_c - ref_c) - (cur_r - ref_r))
            margins.append(margin)
            if margin > 0.0:
                wins += 1
            if cur_c > cur_r:
                raw_wins += 1
    model.train()
    n = max(1, len(val_items))
    return {
        "dpo_acc": round(100.0 * wins / n, 2),
        "raw_pref_acc": round(100.0 * raw_wins / n, 2),
        "mean_margin": round(sum(margins) / n, 4),
    }


def run_stage_dpo(
    model: Any,
    tokenizer: Any,
    data_dir: Path,
    out_dir: Path,
    backup_dir: Optional[Path],
    args: argparse.Namespace,
    device: Any,
) -> Path:
    import torch
    import torch.nn.functional as F

    LOG.info("================ [Stage 2] Precomputed-Ref DPO ================")
    raw_train = load_jsonl(data_dir / "dpo_train.jsonl", limit=24 if args.dry_run_smoke else args.dpo_max_samples)
    raw_val = load_jsonl(data_dir / "dpo_val.jsonl", limit=16 if args.dry_run_smoke else None)

    train_items = [
        x for x in (encode_dpo_row(r, tokenizer, max_seq_len=args.dpo_max_seq_len) for r in raw_train)
        if x is not None
    ]
    val_items = [
        x for x in (encode_dpo_row(r, tokenizer, max_seq_len=args.dpo_max_seq_len) for r in raw_val)
        if x is not None
    ]
    LOG.info("[DPO] Encoded train_pairs=%d, val_pairs=%d", len(train_items), len(val_items))
    if not train_items:
        raise RuntimeError("No valid DPO pairs after encoding.")

    # Precompute exact SFT-anchored reference logprobs once (2x faster DPO, zero extra VRAM)
    LOG.info("[DPO] Precomputing reference logprobs for %d train + %d val pairs...", len(train_items), len(val_items))
    t_ref = time.time()
    model.eval()
    model.config.use_cache = False
    train_ref_lps: List[Tuple[float, float]] = []
    val_ref_lps: List[Tuple[float, float]] = []
    with torch.no_grad():
        for i, item in enumerate(train_items):
            plen = item["prompt_len"]
            c_ids = torch.tensor([item["chosen_ids"]], dtype=torch.long, device=device)
            r_ids = torch.tensor([item["rejected_ids"]], dtype=torch.long, device=device)
            rc = float(completion_token_logprobs(model, c_ids, plen).sum().item())
            rr = float(completion_token_logprobs(model, r_ids, plen).sum().item())
            train_ref_lps.append((rc, rr))
            if (i + 1) % 2000 == 0:
                LOG.info("[DPO]   ref precompute %d/%d (%.1fs)", i + 1, len(train_items), time.time() - t_ref)
        for item in val_items:
            plen = item["prompt_len"]
            c_ids = torch.tensor([item["chosen_ids"]], dtype=torch.long, device=device)
            r_ids = torch.tensor([item["rejected_ids"]], dtype=torch.long, device=device)
            rc = float(completion_token_logprobs(model, c_ids, plen).sum().item())
            rr = float(completion_token_logprobs(model, r_ids, plen).sum().item())
            val_ref_lps.append((rc, rr))
    LOG.info("[DPO] Reference logprobs cached in %.1fs (%s)", time.time() - t_ref, gpu_mem_gb())

    grad_accum = 4 if args.dry_run_smoke else args.dpo_grad_accum
    if args.dry_run_smoke:
        total_opt_steps = 3
    else:
        steps_per_epoch = max(1, len(train_items) // grad_accum)
        total_opt_steps = max(1, int(round(steps_per_epoch * args.dpo_epochs)))
        if args.dpo_max_steps is not None and args.dpo_max_steps > 0:
            total_opt_steps = min(total_opt_steps, args.dpo_max_steps)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    init_eval = evaluate_dpo_val(model, val_items, val_ref_lps, args.dpo_beta, device)
    LOG.info("[DPO] Step 0 val=%s", init_eval)
    append_jsonl(out_dir / "metrics.jsonl", {"stage": "dpo", "step": 0, **init_eval})

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.dpo_lr, weight_decay=0.01, betas=(0.9, 0.95))

    rng = random.Random(args.seed + 1)
    order = list(range(len(train_items)))
    rng.shuffle(order)
    cursor = 0

    best_acc = init_eval["dpo_acc"]
    best_dir = out_dir / "stage2_dpo_best"
    last_dir = out_dir / "stage2_dpo_last"
    save_lora_checkpoint(model, tokenizer, best_dir, {"stage": "dpo", "step": 0, **init_eval})

    model.train()
    t_start = time.time()
    for opt_step in range(1, total_opt_steps + 1):
        lr_now = _cosine_lr(opt_step - 1, total_opt_steps, args.dpo_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_margin = 0.0
        t_step = time.time()

        for _ in range(grad_accum):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            idx = order[cursor]
            cursor += 1
            item = train_items[idx]
            ref_c, ref_r = train_ref_lps[idx]
            plen = item["prompt_len"]

            c_ids = torch.tensor([item["chosen_ids"]], dtype=torch.long, device=device)
            r_ids = torch.tensor([item["rejected_ids"]], dtype=torch.long, device=device)

            lp_c_toks = completion_token_logprobs(model, c_ids, plen)
            lp_r_toks = completion_token_logprobs(model, r_ids, plen)
            lp_c = lp_c_toks.sum()
            lp_r = lp_r_toks.sum()

            margin = args.dpo_beta * ((lp_c - ref_c) - (lp_r - ref_r))
            dpo_loss = -F.logsigmoid(margin)
            if args.dpo_sft_anchor > 0.0:
                dpo_loss = dpo_loss + args.dpo_sft_anchor * (-lp_c_toks.mean())

            (dpo_loss / float(grad_accum)).backward()
            step_loss += float(dpo_loss.item()) / float(grad_accum)
            step_margin += float(margin.item()) / float(grad_accum)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        optimizer.step()
        dt = time.time() - t_step

        if opt_step == 1 or opt_step % args.log_every == 0 or opt_step == total_opt_steps:
            elapsed = time.time() - t_start
            eta_m = (elapsed / opt_step) * (total_opt_steps - opt_step) / 60.0
            LOG.info(
                "[DPO] step %d/%d | loss=%.4f | margin=%.3f | gnorm=%.2f | %.1fs/step | ETA %.1fm | %s",
                opt_step, total_opt_steps, step_loss, step_margin, grad_norm, dt, eta_m, gpu_mem_gb(),
            )
            append_jsonl(
                out_dir / "metrics.jsonl",
                {"stage": "dpo", "step": opt_step, "loss": round(step_loss, 5), "margin": round(step_margin, 4)},
            )

        if (opt_step % args.dpo_save_every == 0) or (opt_step == total_opt_steps):
            ev = evaluate_dpo_val(model, val_items, val_ref_lps, args.dpo_beta, device)
            LOG.info("[DPO] Eval step %d | %s (best_acc=%.2f%%)", opt_step, ev, best_acc)
            append_jsonl(out_dir / "metrics.jsonl", {"stage": "dpo", "step": opt_step, **ev})
            save_lora_checkpoint(model, tokenizer, last_dir, {"stage": "dpo", "step": opt_step, **ev})
            if ev["dpo_acc"] >= best_acc:
                best_acc = ev["dpo_acc"]
                save_lora_checkpoint(model, tokenizer, best_dir, {"stage": "dpo", "step": opt_step, **ev})
                sync_dir_to_mirror(best_dir, backup_dir)

    del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    LOG.info("[DPO] Finished. Best dpo_acc=%.2f%% saved at %s", best_acc, best_dir)
    return best_dir


def evaluate_grpo_smoke(
    model: Any,
    tokenizer: Any,
    eval_items: Sequence[Dict[str, Any]],
    max_new_tokens: int,
    device: Any,
) -> Dict[str, Any]:
    import torch

    model.eval()
    model.config.use_cache = True
    scores_all: List[float] = []
    by_bucket: Dict[str, List[float]] = collections.defaultdict(list)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    with torch.inference_mode():
        for item in eval_items:
            p_ids = item["prompt_ids"]
            inp = torch.tensor([p_ids], dtype=torch.long, device=device)
            attn = torch.ones_like(inp)
            gen = model.generate(
                input_ids=inp,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            comp_ids = gen[0, len(p_ids) :].tolist()
            raw_txt = tokenizer.decode(comp_ids, skip_special_tokens=False)
            clean_txt = clean_generated_completion(raw_txt, tokenizer)
            sc = score_grpo_completion(clean_txt, item)
            scores_all.append(sc)
            by_bucket[item["bucket"]].append(sc)

    model.config.use_cache = False
    model.train()
    res: Dict[str, Any] = {
        "eval_n": len(scores_all),
        "mean_reward": round(sum(scores_all) / max(1, len(scores_all)), 4),
    }
    for b, arr in sorted(by_bucket.items()):
        res[f"reward_{b}"] = round(sum(arr) / max(1, len(arr)), 4)
    return res


def run_stage_grpo(
    model: Any,
    tokenizer: Any,
    data_dir: Path,
    out_dir: Path,
    backup_dir: Optional[Path],
    args: argparse.Namespace,
    device: Any,
) -> Path:
    import torch

    LOG.info("================ [Stage 3] Online GRPO (miles_reward.py) ================")
    prev_dropouts = set_lora_dropout(model, 0.0)
    if prev_dropouts:
        LOG.info(
            "[GRPO] Enforced lora_dropout=0.0 across %d LoRA dropout modules (eval/train logprob parity).",
            len(prev_dropouts),
        )
    try:
        return _run_stage_grpo_impl(model, tokenizer, data_dir, out_dir, backup_dir, args, device)
    finally:
        restore_lora_dropout(prev_dropouts)


def _run_stage_grpo_impl(
    model: Any,
    tokenizer: Any,
    data_dir: Path,
    out_dir: Path,
    backup_dir: Optional[Path],
    args: argparse.Namespace,
    device: Any,
) -> Path:
    import torch

    raw_rl = load_jsonl(data_dir / ("rl_smoke_128.jsonl" if args.dry_run_smoke else "rl_train.jsonl"))
    raw_eval = load_jsonl(data_dir / "rl_smoke_128.jsonl", limit=12 if args.dry_run_smoke else args.grpo_eval_samples)

    subsampled = stratified_sample_rl_rows(
        raw_rl,
        max_samples=16 if args.dry_run_smoke else args.grpo_max_samples,
        seed=args.seed + 2,
    )
    train_items = [
        x for x in (encode_grpo_prompt_row(r, tokenizer, max_prompt_len=args.grpo_max_prompt_len) for r in subsampled)
        if x is not None
    ]
    eval_items = [
        x for x in (encode_grpo_prompt_row(r, tokenizer, max_prompt_len=args.grpo_max_prompt_len) for r in raw_eval)
        if x is not None
    ]
    b_counts = collections.Counter(x["bucket"] for x in train_items)
    LOG.info(
        "[GRPO] Ready train_prompts=%d (%s), eval_prompts=%d, G=%d",
        len(train_items), dict(b_counts), len(eval_items), args.grpo_group_size,
    )
    if not train_items:
        raise RuntimeError("No valid GRPO prompts after length filtering.")

    # Frozen pre-GRPO LoRA snapshot for exact KL regularization (~150 MB on CPU)
    ref_lora_snap = snapshot_trainable_params(model) if args.grpo_kl_coef > 0.0 else {}

    G = 2 if args.dry_run_smoke else args.grpo_group_size
    P = 2 if args.dry_run_smoke else args.grpo_prompts_per_step
    total_steps = 2 if args.dry_run_smoke else max(1, len(train_items) // P)
    if args.grpo_max_steps is not None and args.grpo_max_steps > 0:
        total_steps = min(total_steps, args.grpo_max_steps)

    init_eval = evaluate_grpo_smoke(model, tokenizer, eval_items, args.grpo_max_new_tokens, device)
    LOG.info("[GRPO] Step 0 greedy eval=%s (%s)", init_eval, gpu_mem_gb())
    append_jsonl(out_dir / "metrics.jsonl", {"stage": "grpo", "step": 0, **init_eval})

    best_reward = init_eval["mean_reward"]
    best_dir = out_dir / "stage3_grpo_best"
    last_dir = out_dir / "stage3_grpo_last"
    save_lora_checkpoint(model, tokenizer, best_dir, {"stage": "grpo", "step": 0, **init_eval})

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.grpo_lr, weight_decay=0.0, betas=(0.9, 0.95))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    t_start = time.time()
    cursor = 0

    for step in range(1, total_steps + 1):
        t_step = time.time()
        lr_now = _cosine_lr(step - 1, total_steps, args.grpo_lr, warmup_ratio=0.05, min_ratio=0.1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        batch_prompts: List[Dict[str, Any]] = []
        for _ in range(P):
            if cursor >= len(train_items):
                cursor = 0
            batch_prompts.append(train_items[cursor])
            cursor += 1

        # 1) Rollout generation (eval + KV cache + inference_mode)
        model.eval()
        model.config.use_cache = True
        rollouts: List[Dict[str, Any]] = []
        all_rewards: List[float] = []
        active_groups = 0

        with torch.inference_mode():
            for item in batch_prompts:
                p_ids = item["prompt_ids"]
                plen = len(p_ids)
                inp = torch.tensor([p_ids], dtype=torch.long, device=device)
                attn = torch.ones_like(inp)
                gen = model.generate(
                    input_ids=inp,
                    attention_mask=attn,
                    max_new_tokens=args.grpo_max_new_tokens,
                    do_sample=True,
                    temperature=args.grpo_temperature,
                    top_p=0.95,
                    num_return_sequences=G,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
                grp_seqs: List[List[int]] = []
                grp_rewards: List[float] = []
                for g_idx in range(G):
                    comp_ids = gen[g_idx, plen:].tolist()
                    # Trim trailing pad_id after first eos_id
                    trimmed: List[int] = []
                    for tid in comp_ids:
                        trimmed.append(tid)
                        if eos_id is not None and tid == eos_id:
                            break
                    if not trimmed:
                        trimmed = [eos_id if eos_id is not None else pad_id]
                    raw_txt = tokenizer.decode(trimmed, skip_special_tokens=False)
                    clean_txt = clean_generated_completion(raw_txt, tokenizer)
                    sc = score_grpo_completion(clean_txt, item)
                    grp_seqs.append(p_ids + trimmed)
                    grp_rewards.append(sc)
                    all_rewards.append(sc)

                advs, has_var = compute_group_advantages(grp_rewards)
                if has_var:
                    active_groups += 1
                    for seq, adv, r_val in zip(grp_seqs, advs, grp_rewards):
                        rollouts.append({
                            "seq": seq,
                            "prompt_len": plen,
                            "adv": adv,
                            "reward": r_val,
                        })

        mean_rollout_r = sum(all_rewards) / max(1, len(all_rewards))
        if not rollouts:
            LOG.info(
                "[GRPO] step %d/%d | mean_r=%.3f | active_groups=0/%d (zero variance, skipped) | %.1fs",
                step, total_steps, mean_rollout_r, P, time.time() - t_step,
            )
        else:
            # 2) Compute old_logprobs & optional ref_logprobs without grad
            model.config.use_cache = False
            with torch.no_grad():
                for r_item in rollouts:
                    seq_t = torch.tensor([r_item["seq"]], dtype=torch.long, device=device)
                    r_item["old_lp"] = completion_token_logprobs(model, seq_t, r_item["prompt_len"]).detach()

                if args.grpo_kl_coef > 0.0 and ref_lora_snap:
                    cur_snap = snapshot_trainable_params(model)
                    load_trainable_params(model, ref_lora_snap)
                    for r_item in rollouts:
                        seq_t = torch.tensor([r_item["seq"]], dtype=torch.long, device=device)
                        r_item["ref_lp"] = completion_token_logprobs(model, seq_t, r_item["prompt_len"]).detach()
                    load_trainable_params(model, cur_snap)

            # 3) Clipped GRPO policy gradient update (1 sequence per micro-backward -> constant low VRAM)
            model.train()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
            optimizer.zero_grad(set_to_none=True)

            total_pg_loss = 0.0
            total_kl = 0.0
            inv_n = 1.0 / float(len(rollouts))

            for r_item in rollouts:
                seq_t = torch.tensor([r_item["seq"]], dtype=torch.long, device=device)
                new_lp = completion_token_logprobs(model, seq_t, r_item["prompt_len"])
                old_lp = r_item["old_lp"]
                adv = float(r_item["adv"])

                log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                ratio = torch.exp(log_ratio)
                clipped_ratio = torch.clamp(ratio, 1.0 - args.grpo_eps_clip, 1.0 + args.grpo_eps_clip_high)
                surr1 = ratio * adv
                surr2 = clipped_ratio * adv
                pg_loss = -torch.minimum(surr1, surr2).mean()

                loss = pg_loss
                if args.grpo_kl_coef > 0.0 and "ref_lp" in r_item:
                    ref_lp = r_item["ref_lp"]
                    # Unbiased Schulman k3 KL estimator: exp(ref - new) - (ref - new) - 1 >= 0
                    delta = (ref_lp - new_lp).clamp(-20.0, 20.0)
                    kl = (torch.exp(delta) - delta - 1.0).mean()
                    loss = loss + args.grpo_kl_coef * kl
                    total_kl += float(kl.item()) * inv_n

                (loss * inv_n).backward()
                total_pg_loss += float(pg_loss.item()) * inv_n

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
            optimizer.step()
            dt = time.time() - t_step

            if step == 1 or step % max(1, min(args.log_every, 10)) == 0 or step == total_steps:
                elapsed = time.time() - t_start
                eta_m = (elapsed / step) * (total_steps - step) / 60.0
                LOG.info(
                    "[GRPO] step %d/%d | raw_r=%.3f | active=%d/%d | pg=%.4f | kl=%.4f | gnorm=%.2f | %.1fs/step | ETA %.1fm | %s",
                    step, total_steps, mean_rollout_r, active_groups, P, total_pg_loss, total_kl, grad_norm, dt, eta_m, gpu_mem_gb(),
                )
                append_jsonl(
                    out_dir / "metrics.jsonl",
                    {
                        "stage": "grpo",
                        "step": step,
                        "raw_reward": round(mean_rollout_r, 4),
                        "active_groups": active_groups,
                        "pg_loss": round(total_pg_loss, 5),
                        "kl": round(total_kl, 5),
                        "grad_norm": round(grad_norm, 3),
                    },
                )

        if (step % args.grpo_eval_every == 0) or (step == total_steps):
            ev = evaluate_grpo_smoke(model, tokenizer, eval_items, args.grpo_max_new_tokens, device)
            LOG.info("[GRPO] Greedy eval step %d | %s (best=%.4f)", step, ev, best_reward)
            append_jsonl(out_dir / "metrics.jsonl", {"stage": "grpo", "step": step, **ev})
            save_lora_checkpoint(model, tokenizer, last_dir, {"stage": "grpo", "step": step, **ev})
            if ev["mean_reward"] >= best_reward:
                best_reward = ev["mean_reward"]
                save_lora_checkpoint(model, tokenizer, best_dir, {"stage": "grpo", "step": step, **ev})
                sync_dir_to_mirror(best_dir, backup_dir)
        elif step % args.grpo_save_every == 0:
            save_lora_checkpoint(model, tokenizer, last_dir, {"stage": "grpo", "step": step, "raw_reward": mean_rollout_r})

    del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    LOG.info("[GRPO] Finished. Best greedy reward=%.4f saved at %s", best_reward, best_dir)
    return best_dir


def merge_and_export_bf16(
    model_id: str,
    adapter_dir: Path,
    export_dir: Path,
    tokenizer: Any,
) -> Path:
    """Merges LoRA adapter into BF16 base weights on CPU RAM (safe on Colab 230 GB RAM)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    LOG.info("[merge] Loading base %s on CPU for lossless BF16 merge...", model_id)
    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    peft_m = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_m.merge_and_unload()
    export_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(export_dir), safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(str(export_dir))
    del merged, peft_m, base
    gc.collect()
    LOG.info("[merge] Merged BF16 HF checkpoint saved to %s", export_dir)
    return export_dir


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Colab V3 Unified SFT -> DPO [-> Merge] BF16 LoRA Trainer")
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default="h100_24b")
    ap.add_argument(
        "--stage",
        choices=["sft", "dpo", "sft_dpo", "grpo", "all"],
        default="all",
        help="Pipeline stage(s). Both `all` and `sft_dpo` run SFT -> DPO (skip inline GRPO; use train_colab_iterative_rl.py).",
    )
    ap.add_argument("--model-id", default=None, help="Override preset HF model ID or local path")
    ap.add_argument("--data-dir", type=Path, default=Path("/content/miles_global_v3"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/lfm_v3_out"))
    ap.add_argument("--backup-dir", type=Path, default=None, help="Optional Google Drive backup dir for LoRA checkpoints")
    ap.add_argument("--init-adapter", type=Path, default=None, help="Optional existing LoRA adapter dir to resume from")
    ap.add_argument("--auto-download-v3", action="store_true", help="Auto-download public miles-global-v3-data Release")
    ap.add_argument(
        "--expected-pruner-hash",
        default=None,
        help="Safety Lock #2: expected 12-char pruner_hash (defaults to local pruner_grouped_xml.get_pruner_hash() when importable)",
    )
    ap.add_argument(
        "--allow-unverified",
        action="store_true",
        help="Safety Lock #2 bypass: allow non-smoke GPU training even when manifest.json lacks eval_verified=True",
    )
    ap.add_argument("--dry-run-smoke", action="store_true", help="2-minute sanity run across requested stages")
    ap.add_argument("--merge-export", action="store_true", help="Merge final LoRA into full BF16 HF weights on CPU")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=10)

    # Optional overrides (None = use preset default)
    ap.add_argument("--lora-r", type=int, default=None)
    ap.add_argument("--lora-alpha", type=int, default=None)
    ap.add_argument("--lora-dropout", type=float, default=None)
    ap.add_argument("--sft-max-seq-len", type=int, default=None)
    ap.add_argument("--sft-epochs", type=float, default=None)
    ap.add_argument("--sft-max-samples", type=int, default=None)
    ap.add_argument("--sft-max-steps", type=int, default=None)
    ap.add_argument("--sft-lr", type=float, default=None)
    ap.add_argument("--sft-grad-accum", type=int, default=None)
    ap.add_argument("--sft-eval-samples", type=int, default=None)
    ap.add_argument("--sft-save-every", type=int, default=None)

    ap.add_argument("--dpo-max-seq-len", type=int, default=None)
    ap.add_argument("--dpo-epochs", type=float, default=None)
    ap.add_argument("--dpo-max-samples", type=int, default=None)
    ap.add_argument("--dpo-max-steps", type=int, default=None)
    ap.add_argument("--dpo-lr", type=float, default=None)
    ap.add_argument("--dpo-beta", type=float, default=None)
    ap.add_argument("--dpo-sft-anchor", type=float, default=None)
    ap.add_argument("--dpo-grad-accum", type=int, default=None)
    ap.add_argument("--dpo-save-every", type=int, default=None)

    ap.add_argument("--grpo-max-prompt-len", type=int, default=None)
    ap.add_argument("--grpo-max-new-tokens", type=int, default=None)
    ap.add_argument("--grpo-max-samples", type=int, default=None)
    ap.add_argument("--grpo-max-steps", type=int, default=None)
    ap.add_argument("--grpo-group-size", type=int, default=None)
    ap.add_argument("--grpo-prompts-per-step", type=int, default=None)
    ap.add_argument("--grpo-lr", type=float, default=None)
    ap.add_argument("--grpo-kl-coef", type=float, default=None)
    ap.add_argument("--grpo-eps-clip", type=float, default=None)
    ap.add_argument("--grpo-eps-clip-high", type=float, default=None)
    ap.add_argument("--grpo-temperature", type=float, default=None)
    ap.add_argument("--grpo-eval-samples", type=int, default=64)
    ap.add_argument("--grpo-eval-every", type=int, default=None)
    ap.add_argument("--grpo-save-every", type=int, default=None)
    return ap


def resolve_args_with_preset(args: argparse.Namespace) -> argparse.Namespace:
    cfg = PRESETS[args.preset]
    if getattr(args, "stage", None) == "grpo" and getattr(args, "lora_dropout", None) is None:
        args.lora_dropout = 0.0
    for k, v in cfg.items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = resolve_args_with_preset(build_arg_parser().parse_args(argv))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(args.out_dir / "train.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S"))
    LOG.addHandler(fh)

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOG.info(
        "Starting Colab V3 pipeline | preset=%s | stage=%s | model=%s | smoke=%s | device=%s",
        args.preset, args.stage, args.model_id, args.dry_run_smoke, device,
    )

    ensure_v3_dataset(
        args.data_dir,
        auto_download=args.auto_download_v3,
        expected_pruner_hash=args.expected_pruner_hash,
        allow_unverified=args.allow_unverified,
        dry_run_smoke=args.dry_run_smoke,
    )

    LOG.info("[model] Loading tokenizer & BF16 base model: %s", args.model_id)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        device_map={"": 0} if device.type == "cuda" else "cpu",
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )

    if args.init_adapter is not None and args.init_adapter.exists():
        LOG.info("[model] Resuming LoRA adapter from %s", args.init_adapter)
        model = PeftModel.from_pretrained(base_model, str(args.init_adapter), is_trainable=True)
    else:
        target_modules = discover_lora_target_modules(base_model)
        LOG.info("[model] Auto-discovered LoRA target nn.Linear modules: %s", target_modules)
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        )
        model = get_peft_model(base_model, lora_cfg)

    trainable_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_n = sum(p.numel() for p in model.parameters())
    LOG.info(
        "[model] Trainable params: %s / %s (%.2f%%) | %s",
        f"{trainable_n:,}", f"{total_n:,}", 100.0 * trainable_n / max(1, total_n), gpu_mem_gb(),
    )

    final_adapter: Optional[Path] = args.init_adapter
    stages = resolve_pipeline_stages(args.stage)
    if args.stage == "all":
        LOG.info(
            "[pipeline] --stage all runs SFT -> DPO (skipping inline HF Stage-3 GRPO). "
            "Pass --merge-export and run `model_training/train_colab_iterative_rl.py` for full GRPO "
            "(SGLang + Strict TITO + R3 + TIS), or invoke `--stage grpo` explicitly."
        )

    # Pre-encode a shared stratified greedy eval set so we track true Base -> SFT -> DPO -> GRPO reward lift
    raw_smoke_eval = load_jsonl(
        args.data_dir / "rl_smoke_128.jsonl",
        limit=12 if args.dry_run_smoke else args.grpo_eval_samples,
    )
    shared_eval_items = [
        x for x in (encode_grpo_prompt_row(r, tokenizer, max_prompt_len=args.grpo_max_prompt_len) for r in raw_smoke_eval)
        if x is not None
    ]
    stage_evals: Dict[str, Any] = {}
    if shared_eval_items and not args.dry_run_smoke:
        ev0 = evaluate_grpo_smoke(model, tokenizer, shared_eval_items, args.grpo_max_new_tokens, device)
        stage_evals["base"] = ev0
        LOG.info("[EVAL] Base greedy reward (n=%d): %s", len(shared_eval_items), ev0)
        append_jsonl(args.out_dir / "metrics.jsonl", {"stage": "eval_base", **ev0})

    for st in stages:
        if st == "sft":
            final_adapter = run_stage_sft(model, tokenizer, args.data_dir, args.out_dir, args.backup_dir, args, device)
            # Reload best SFT weights before eval & Stage 2
            reload_lora_adapter_weights(model, final_adapter)
            if shared_eval_items and not args.dry_run_smoke:
                ev_sft = evaluate_grpo_smoke(model, tokenizer, shared_eval_items, args.grpo_max_new_tokens, device)
                stage_evals["after_sft"] = ev_sft
                LOG.info("[EVAL] After-SFT greedy reward: %s", ev_sft)
                append_jsonl(args.out_dir / "metrics.jsonl", {"stage": "eval_after_sft", **ev_sft})
        elif st == "dpo":
            final_adapter = run_stage_dpo(model, tokenizer, args.data_dir, args.out_dir, args.backup_dir, args, device)
            reload_lora_adapter_weights(model, final_adapter)
            if shared_eval_items and not args.dry_run_smoke:
                ev_dpo = evaluate_grpo_smoke(model, tokenizer, shared_eval_items, args.grpo_max_new_tokens, device)
                stage_evals["after_dpo"] = ev_dpo
                LOG.info("[EVAL] After-DPO greedy reward: %s", ev_dpo)
                append_jsonl(args.out_dir / "metrics.jsonl", {"stage": "eval_after_dpo", **ev_dpo})
        elif st == "grpo":
            final_adapter = run_stage_grpo(model, tokenizer, args.data_dir, args.out_dir, args.backup_dir, args, device)
            # Reload best GRPO weights before after_grpo eval so summary matches merged_bf16
            reload_lora_adapter_weights(model, final_adapter)
            if shared_eval_items and not args.dry_run_smoke:
                ev_grpo = evaluate_grpo_smoke(model, tokenizer, shared_eval_items, args.grpo_max_new_tokens, device)
                stage_evals["after_grpo"] = ev_grpo
                LOG.info("[EVAL] After-GRPO greedy reward: %s", ev_grpo)
                append_jsonl(args.out_dir / "metrics.jsonl", {"stage": "eval_after_grpo", **ev_grpo})

    summary = {
        "preset": args.preset,
        "model_id": args.model_id,
        "stages": stages,
        "dry_run_smoke": args.dry_run_smoke,
        "final_adapter": str(final_adapter) if final_adapter else None,
        "stage_evals": stage_evals,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    if args.merge_export and final_adapter is not None:
        # Free GPU before CPU merge
        del model, base_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        merged_dir = merge_and_export_bf16(
            args.model_id, final_adapter, args.out_dir / "merged_bf16", tokenizer
        )
        summary["merged_bf16"] = str(merged_dir)

    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    LOG.info("[DONE] Pipeline complete! Summary: %s", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
