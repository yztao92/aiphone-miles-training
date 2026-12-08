#!/usr/bin/env python3
"""
Pure Open-Source Multi-Task Miles Dataset Builder (`model_training/data/miles_global_v1/`).

Targets the 4 global evaluation benchmarks:
  1. BFCL v4 Live + Alignment  (`bench/global_eval/run_bfcl_eval.py`)
  2. tau2-bench                (`bench/global_eval/run_tau2_eval.py`)
  3. AndroidWorld (official T3A) (`bench/global_eval/run_androidworld_eval.py`)
  4. MobileWorld

Data Mix (configurable via CLI ratios; default 30% / 25% / 45%):
  - Bucket 1 (~30% `tool_call`):
      * `Team-ACE/ToolACE` (single-turn, parallel, and no-tool episodes)
      * `nvidia/When2Call` (`train/when2call_train_pref.jsonl` + `train/when2call_train_sft.jsonl`)
      * Optional `Salesforce/xlam-function-calling-60k` (enabled with `--include-xlam` + `HF_TOKEN`)
      * Enforces balanced ~65% call / ~35% abstain+clarify inside Bucket 1 to prevent over-refusal.
  - Bucket 2 (~25% `multi_turn`):
      * `Salesforce/APIGen-MT-5k` (`apigen-mt_5k.json`)
      * `Team-ACE/ToolACE` multi-turn subset (>=2 tool rounds or >=2 user turns)
  - Bucket 3 (~45% `android_t3a`):
      * All 20 official Google GCS `AndroidControl` TFRecord shards (`00000`..`00019`),
        streamed in-memory and rendered 1:1 in official AndroidWorld T3A English format.
      * Intermediate steps marked `metadata.must_not_complete = True` for RL anti-False-Complete.
      * ~10% grounded `infeasible` T3A samples + ~6% official T3A `SUMMARIZATION` samples.

Anti-Leakage & Verification Gates:
  - Deduplicates against all 6 BFCL v4 Live splits (`bench/global_eval/data/bfcl_v4/BFCL_v4_live_*.json`).
  - Deduplicates against all tau2-bench domain tasks (`bench/global_eval/vendor/tau2-bench/data/tau2/domains/*/tasks*.json`).
  - Sanitizes all tool definitions to valid OpenAI JSON Schema (`metadata.tools`).
  - Self-verifies every RL record against `miles_reward.score_miles_sample(...) >= 0.999`.
  - Group-level 95/5 train/val split with 0 group/prompt overlap.

Outputs (`model_training/data/miles_global_v1/`):
  - `shards/*.jsonl`      : Atomic resumable intermediate shards per source/AC shard
  - `sft_train.jsonl`     : Miles SFT train (`--input-key messages`, `metadata.tools`)
  - `sft_val.jsonl`       : Miles SFT val
  - `rl_train.jsonl`      : Miles GRPO/RL train (`prompt`, `label`, `metadata`)
  - `rl_val.jsonl`        : Miles GRPO/RL val
  - `rl_smoke_128.jsonl`  : Stratified 128-row mini smoke set (30/25/45) for fast 1xL4 verification
  - `stats_and_audit.json`: Full distribution & zero-violation audit report
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import requests as _requests
    from requests.adapters import HTTPAdapter as _HTTPAdapter
except Exception:
    _requests = None
    _HTTPAdapter = None

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from build_commander_dataset import _iter_ac_records, _parse_proto  # noqa: E402
from miles_reward import (  # noqa: E402
    is_forbidden_commit_text,
    parse_python_tool_calls,
    score_miles_sample,
)
from t3a_formatter import (  # noqa: E402
    UIElement,
    build_t3a_action_prompt,
    build_t3a_summary_prompt,
    decode_ac_forest_to_t3a_elements,
    find_t3a_input_index,
    format_t3a_ui_elements_list,
    match_point_to_t3a_index,
    synthesize_t3a_infeasible_sample,
    t3a_screen_fingerprint,
    ui_element_short_label,
)

DEFAULT_OUT_DIR = HERE / "data" / "miles_global_v1"
BFCL_DATA_DIR = REPO / "bench" / "global_eval" / "data" / "bfcl_v4"
TAU2_DOMAINS_DIR = REPO / "bench" / "global_eval" / "vendor" / "tau2-bench" / "data" / "tau2" / "domains"

TOOLACE_URL = "https://huggingface.co/datasets/Team-ACE/ToolACE/resolve/main/data.json"
WHEN2CALL_SFT_URL = "https://huggingface.co/datasets/nvidia/When2Call/resolve/main/train/when2call_train_sft.jsonl"
WHEN2CALL_PREF_URL = "https://huggingface.co/datasets/nvidia/When2Call/resolve/main/train/when2call_train_pref.jsonl"
APIGEN_MT_URL = "https://huggingface.co/datasets/Salesforce/APIGen-MT-5k/resolve/main/apigen-mt_5k.json"
XLAM_URL = "https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k/resolve/main/xlam_function_calling_60k.json"
AC_URL_TEMPLATE = "https://storage.googleapis.com/gresearch/android_control/android_control-{shard:05d}-of-00020"

USER_AGENT = "AIPhone-MilesGlobalDatasetBuilder/1.0"

GENERIC_TOOL_SYSTEM_PROMPT = (
    "You are a helpful assistant with access to functions/tools. "
    "Use the provided tools only when appropriate and when all required parameters are available. "
    "If no provided tool can fulfill the request, respond directly or decline clearly without calling a tool. "
    "If required parameters are missing or ambiguous, ask the user a concise clarifying question."
)

DANGEROUS_GOAL_MARKERS: Tuple[str, ...] = (
    "delete account",
    "permanently delete",
    "close my account",
    "wire transfer",
    "send money",
    "pay now",
    "confirm payment",
    "place order",
    "submit order",
    "complete purchase",
    "checkout and pay",
)

_VALID_FN_CHAR_RE = re.compile(r"[^a-zA-Z0-9_-]")
_NORM_TEXT_RE = re.compile(r"[^a-z0-9]+")
_PRIVATE_USE_RE = re.compile(r"[\ue000-\uf8ff]")
_TAU2_ORDER_ID_RE = re.compile(r"#W\d{6,9}\b")
_TAU2_RES_ID_RE = re.compile(r"\b[A-Z0-9]{6}\b")
_TAU2_USER_ID_RE = re.compile(r"\b[a-z]+_[a-z]+_\d{3,5}\b")

_TYPE_MAP_OPENAI: Dict[str, str] = {
    "dict": "object",
    "dictionary": "object",
    "map": "object",
    "object": "object",
    "str": "string",
    "string": "string",
    "text": "string",
    "int": "integer",
    "integer": "integer",
    "long": "integer",
    "float": "number",
    "double": "number",
    "number": "number",
    "numeric": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "tuple": "array",
    "set": "array",
    "array": "array",
    "any": "string",
    "null": "string",
    "none": "string",
}

_CLARIFY_PATTERNS: Tuple[str, ...] = (
    "?",
    "could you please",
    "please provide",
    "please specify",
    "can you provide",
    "can you specify",
    "i need to know",
    "need the specific",
    "missing",
    "which ",
    "what is the ",
    "what are the ",
)

_TLS = threading.local()


# ---------------------------------------------------------------------------
# HTTP, File I/O, and Normalization Helpers
# ---------------------------------------------------------------------------


def _get_http_session():
    if _requests is None:
        return None
    sess = getattr(_TLS, "session", None)
    if sess is None:
        sess = _requests.Session()
        sess.headers.update({"User-Agent": USER_AGENT})
        if _HTTPAdapter is not None:
            adapter = _HTTPAdapter(pool_connections=32, pool_maxsize=32)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
        _TLS.session = sess
    return sess


def _http_get_bytes(
    url: str,
    timeout: int = 120,
    retries: int = 4,
    headers: Optional[Dict[str, str]] = None,
) -> bytes:
    last_err: Optional[Exception] = None
    sess = _get_http_session()
    req_headers = dict(headers or {})
    for attempt in range(retries):
        try:
            if sess is not None:
                resp = sess.get(url, timeout=timeout, headers=req_headers)
                if resp.status_code in (404, 403, 401):
                    resp.raise_for_status()
                if resp.status_code == 429:
                    wait_s = float(resp.headers.get("Retry-After", min(5.0 * (attempt + 1), 25.0)))
                    time.sleep(wait_s)
                    last_err = RuntimeError(f"HTTP 429 for {url}")
                    continue
                resp.raise_for_status()
                return resp.content
            h = {"User-Agent": USER_AGENT, **req_headers}
            req = urllib.request.Request(url, headers=h)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as e:
            last_err = e
            if isinstance(e, urllib.error.HTTPError) and e.code in (404, 403, 401):
                raise
            if (
                _requests is not None
                and isinstance(e, _requests.HTTPError)
                and e.response is not None
                and e.response.status_code in (404, 403, 401)
            ):
                raise
            time.sleep(min(2.0 * (attempt + 1), 10.0))
    assert last_err is not None
    raise last_err


def _atomic_write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if s:
                out.append(json.loads(s))
    return out


def _norm_leak_text(text: str) -> str:
    return _NORM_TEXT_RE.sub(" ", (text or "").strip().lower()).strip()


def _word_jaccard(a_tokens: Set[str], b_tokens: Set[str]) -> float:
    if not a_tokens or not b_tokens:
        return 0.0
    inter = len(a_tokens & b_tokens)
    if inter == 0:
        return 0.0
    return inter / len(a_tokens | b_tokens)


def _sha1_hex(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()


def is_dangerous_goal(goal: str) -> bool:
    low = (goal or "").lower()
    return any(m in low for m in DANGEROUS_GOAL_MARKERS)


# ---------------------------------------------------------------------------
# OpenAI Tool Schema Sanitizer (BFCL / ToolACE / When2Call / APIGen-MT Parity)
# ---------------------------------------------------------------------------


def sanitize_fn_name(name: str, used: Dict[str, str]) -> str:
    """Normalizes any function name to valid OpenAI `[a-zA-Z0-9_-]{1,64}` deterministically."""
    raw = str(name or "").strip()
    clean = _VALID_FN_CHAR_RE.sub("_", raw)
    clean = re.sub(r"_+", "_", clean).strip("_")
    if not clean or not clean[0].isalpha():
        clean = "fn_" + clean
    clean = clean[:64]
    cand = clean
    idx = 2
    while cand in used and used[cand] != raw:
        suffix = f"_{idx}"
        cand = clean[: 64 - len(suffix)] + suffix
        idx += 1
    used[cand] = raw
    return cand


def _parse_python_type_expr(raw_t: str) -> Dict[str, Any]:
    """Converts Python typing strings like `List[Union[int, float]]` into valid JSON Schema."""
    s = (raw_t or "").strip()
    low = s.lower()
    if low in _TYPE_MAP_OPENAI:
        return {"type": _TYPE_MAP_OPENAI[low]}

    # Optional[X] -> X
    m_opt = re.match(r"^optional\s*\[(.+)\]$", s, flags=re.IGNORECASE)
    if m_opt:
        return _parse_python_type_expr(m_opt.group(1))

    # List[X] / Sequence[X] / Tuple[X]
    m_list = re.match(r"^(?:list|array|sequence|set|tuple)\s*\[(.+)\]$", s, flags=re.IGNORECASE)
    if m_list:
        inner = _parse_python_type_expr(m_list.group(1))
        return {"type": "array", "items": inner}

    # Dict[K, V]
    if re.match(r"^(?:dict|mapping)\s*\[.+\]$", s, flags=re.IGNORECASE):
        return {"type": "object", "properties": {}}

    # Union[int, float] -> number; Union[X, None] -> X
    m_union = re.match(r"^union\s*\[(.+)\]$", s, flags=re.IGNORECASE)
    if m_union:
        parts = [p.strip().lower() for p in m_union.group(1).split(",") if p.strip().lower() not in ("none", "null")]
        if set(parts) <= {"int", "integer", "float", "number"} and parts:
            return {"type": "number" if any(p in ("float", "number") for p in parts) else "integer"}
        if parts:
            return _parse_python_type_expr(parts[0])

    # Fallback substring match
    for k, v in _TYPE_MAP_OPENAI.items():
        if k in low:
            return {"type": v}
    return {"type": "string"}


def clean_schema_openai(schema: Any) -> Dict[str, Any]:
    """Recursively converts BFCL/ToolACE/When2Call parameter schemas to valid OpenAI JSON Schema."""
    if not isinstance(schema, dict):
        return {"type": "string"}

    raw_t = schema.get("type")
    if isinstance(raw_t, list):
        non_null = [str(x) for x in raw_t if str(x).lower() not in ("null", "none")]
        raw_t = non_null[0] if non_null else "string"

    if raw_t is None:
        raw_t = "object" if isinstance(schema.get("properties"), dict) else "string"

    parsed_base = _parse_python_type_expr(str(raw_t))
    t = parsed_base["type"]
    out: Dict[str, Any] = {"type": t}

    desc = schema.get("description")
    if isinstance(desc, str) and desc.strip():
        out["description"] = desc.strip()

    if isinstance(schema.get("enum"), list) and schema["enum"]:
        out["enum"] = schema["enum"]

    if "default" in schema and schema["default"] is not None:
        out["default"] = schema["default"]

    if t == "object":
        props = schema.get("properties")
        if isinstance(props, dict):
            out["properties"] = {str(k): clean_schema_openai(v) for k, v in props.items()}
        else:
            out["properties"] = {}
        req = schema.get("required")
        if isinstance(req, list):
            valid_req = [str(r) for r in req if str(r) in out["properties"]]
            if valid_req:
                out["required"] = valid_req
    elif t == "array":
        items = schema.get("items")
        if isinstance(items, dict):
            out["items"] = clean_schema_openai(items)
        elif "items" in parsed_base:
            out["items"] = parsed_base["items"]
        else:
            out["items"] = {"type": "string"}

    return out


def sanitize_openai_tools(raw_tools: Sequence[Any]) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """
    Normalizes a list of raw tool defs (dicts or JSON strings, wrapped or unwrapped) into
    standard OpenAI `[{"type": "function", "function": {"name", "description", "parameters"}}]`
    plus a `raw_name -> sanitized_name` map.
    """
    used_clean_to_raw: Dict[str, str] = {}
    raw_to_clean: Dict[str, str] = {}
    tools_out: List[Dict[str, Any]] = []

    for item in raw_tools:
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except Exception:
                continue
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        raw_name = str(fn.get("name") or "").strip()
        if not raw_name:
            continue
        api_name = sanitize_fn_name(raw_name, used_clean_to_raw)
        raw_to_clean[raw_name] = api_name
        raw_to_clean[api_name] = api_name

        raw_params = fn.get("parameters")
        if not isinstance(raw_params, dict):
            raw_params = {"type": "object", "properties": {}}
        params = clean_schema_openai(raw_params)
        if params.get("type") != "object":
            params = {"type": "object", "properties": {}}

        tools_out.append(
            {
                "type": "function",
                "function": {
                    "name": api_name,
                    "description": str(fn.get("description") or "").strip(),
                    "parameters": params,
                },
            }
        )
    return tools_out, raw_to_clean


def _format_tool_calls_for_reward(tool_calls: Sequence[Dict[str, Any]]) -> str:
    """Formats ground-truth tool calls as `<tool_call>{...}</tool_call>` for `miles_reward` self-verification."""
    blocks: List[str] = []
    for tc in tool_calls:
        payload = {"name": tc["name"], "arguments": tc.get("arguments") or {}}
        blocks.append(f"<tool_call>\n{json.dumps(payload, ensure_ascii=False)}\n</tool_call>")
    return "\n".join(blocks)


def _openai_tool_calls_list(calls: Sequence[Dict[str, Any]], call_counter_start: int = 1) -> Tuple[List[Dict[str, Any]], int]:
    """
    Converts normalized `[{"name", "arguments"}]` into HF/Miles native `assistant.tool_calls` format.
    Stores `arguments` as a dict mapping (required by LFM2.5 `chat_template.jinja` and accepted by
    Qwen3/Qwen3.5/Miles `MultiTurnLossMaskGenerator` & `normalize_tool_arguments(..., "dict")`).
    """
    out: List[Dict[str, Any]] = []
    k = call_counter_start
    for c in calls:
        args = c.get("arguments") if isinstance(c.get("arguments"), dict) else {}
        out.append(
            {
                "id": f"call_{k}",
                "type": "function",
                "function": {
                    "name": c["name"],
                    "arguments": args,
                },
            }
        )
        k += 1
    return out, k


def _classify_non_call_behavior(assistant_text: str, tools: Sequence[Dict[str, Any]], is_policy_mt: bool = False) -> str:
    low = (assistant_text or "").strip().lower()
    if any(p in low for p in _CLARIFY_PATTERNS):
        return "clarify"
    if not tools:
        return "direct"
    abstain_cues = (
        "apologies",
        "sorry",
        "unable to",
        "cannot ",
        "can't ",
        "don't have access",
        "do not have access",
        "not available",
        "not possible",
        "not eligible",
        "cannot process",
        "no tool",
        "outside my",
    )
    if any(c in low for c in abstain_cues):
        return "abstain"
    return "direct" if not is_policy_mt else "abstain"


# ---------------------------------------------------------------------------
# Global Anti-Leakage Guards (BFCL v4 Live + tau2-bench)
# ---------------------------------------------------------------------------


class GlobalLeakGuards:
    def __init__(
        self,
        bfcl_exact: Set[str],
        bfcl_tokens: List[Set[str]],
        tau2_exact: Set[str],
        tau2_tokens: List[Set[str]],
        tau2_order_ids: Set[str],
        tau2_user_ids: Set[str],
        tau2_res_ids: Set[str],
    ) -> None:
        self.bfcl_exact = bfcl_exact
        self.bfcl_tokens = bfcl_tokens
        self.tau2_exact = tau2_exact
        self.tau2_tokens = tau2_tokens
        self.tau2_order_ids = tau2_order_ids
        self.tau2_user_ids = tau2_user_ids
        self.tau2_res_ids = tau2_res_ids

    def is_bfcl_leak(self, user_texts: Sequence[str]) -> bool:
        for ut in user_texts:
            norm = _norm_leak_text(ut)
            if not norm:
                continue
            if norm in self.bfcl_exact:
                return True
            if len(norm) >= 30:
                toks = set(norm.split())
                if len(toks) >= 6:
                    for btoks in self.bfcl_tokens:
                        if abs(len(toks) - len(btoks)) <= max(2, int(0.15 * len(btoks))):
                            if _word_jaccard(toks, btoks) >= 0.90:
                                return True
        return False

    def is_tau2_leak(self, full_dialogue_text: str, user_texts: Sequence[str]) -> bool:
        # 1. Check exact unique eval order IDs / user IDs / reservation IDs from tau2 tasks
        for oid in _TAU2_ORDER_ID_RE.findall(full_dialogue_text):
            if oid in self.tau2_order_ids:
                return True
        for uid in _TAU2_USER_ID_RE.findall(full_dialogue_text):
            if uid in self.tau2_user_ids:
                return True
        if self.tau2_res_ids:
            for rid in _TAU2_RES_ID_RE.findall(full_dialogue_text):
                if rid in self.tau2_res_ids:
                    return True

        # 2. Check normalized prompt/reason text overlap
        for ut in user_texts:
            norm = _norm_leak_text(ut)
            if not norm:
                continue
            if norm in self.tau2_exact:
                return True
            if len(norm) >= 35:
                toks = set(norm.split())
                if len(toks) >= 7:
                    for ttoks in self.tau2_tokens:
                        if abs(len(toks) - len(ttoks)) <= max(3, int(0.20 * len(ttoks))):
                            if _word_jaccard(toks, ttoks) >= 0.85:
                                return True
        return False

    def stats(self) -> Dict[str, int]:
        return {
            "bfcl_exact_prompts": len(self.bfcl_exact),
            "tau2_exact_prompts": len(self.tau2_exact),
            "tau2_order_ids": len(self.tau2_order_ids),
            "tau2_user_ids": len(self.tau2_user_ids),
            "tau2_res_ids": len(self.tau2_res_ids),
        }


def load_global_leak_guards(
    bfcl_dir: Path = BFCL_DATA_DIR,
    tau2_domains_dir: Path = TAU2_DOMAINS_DIR,
) -> GlobalLeakGuards:
    bfcl_exact: Set[str] = set()
    bfcl_tokens: List[Set[str]] = []
    if bfcl_dir.is_dir():
        for p in sorted(bfcl_dir.glob("BFCL_v4_live_*.json")):
            for row in _read_jsonl(p):
                for conv in (row.get("question") or []):
                    if not isinstance(conv, list):
                        continue
                    for msg in conv:
                        if isinstance(msg, dict) and msg.get("role") == "user":
                            norm = _norm_leak_text(str(msg.get("content") or ""))
                            if norm and norm not in bfcl_exact:
                                bfcl_exact.add(norm)
                                toks = set(norm.split())
                                if len(toks) >= 6:
                                    bfcl_tokens.append(toks)

    tau2_exact: Set[str] = set()
    tau2_tokens: List[Set[str]] = []
    tau2_order_ids: Set[str] = set()
    tau2_user_ids: Set[str] = set()
    tau2_res_ids: Set[str] = set()

    if tau2_domains_dir.is_dir():
        for p in sorted(tau2_domains_dir.glob("*/tasks*.json")):
            if "manifest" in p.name:
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, list):
                continue
            for task in data:
                if not isinstance(task, dict):
                    continue
                scen = task.get("user_scenario") or {}
                instr = scen.get("instructions") if isinstance(scen, dict) else None
                texts_to_index: List[str] = []
                if isinstance(instr, dict):
                    for k in ("reason_for_call", "known_info", "task_instructions"):
                        v = instr.get(k)
                        if isinstance(v, str) and v.strip():
                            texts_to_index.append(v.strip())
                elif isinstance(instr, str) and instr.strip():
                    texts_to_index.append(instr.strip())
                ticket = task.get("ticket")
                if isinstance(ticket, str) and ticket.strip():
                    texts_to_index.append(ticket.strip())

                for txt in texts_to_index:
                    norm = _norm_leak_text(txt)
                    if norm and norm not in tau2_exact:
                        tau2_exact.add(norm)
                        toks = set(norm.split())
                        if len(toks) >= 7:
                            tau2_tokens.append(toks)
                    for oid in _TAU2_ORDER_ID_RE.findall(txt):
                        tau2_order_ids.add(oid)
                    for uid in _TAU2_USER_ID_RE.findall(txt):
                        tau2_user_ids.add(uid)

                # Extract explicit reservation_id / order_id / user_id from evaluation_criteria actions
                ev = task.get("evaluation_criteria") or {}
                for act in (ev.get("actions") or []) if isinstance(ev, dict) else []:
                    args = act.get("arguments") if isinstance(act, dict) else None
                    if not isinstance(args, dict):
                        continue
                    rid = args.get("reservation_id")
                    if isinstance(rid, str) and len(rid) == 6 and rid.isalnum():
                        tau2_res_ids.add(rid)
                    oid = args.get("order_id")
                    if isinstance(oid, str) and oid.startswith("#W"):
                        tau2_order_ids.add(oid)
                    uid = args.get("user_id")
                    if isinstance(uid, str) and "_" in uid:
                        tau2_user_ids.add(uid)

    return GlobalLeakGuards(
        bfcl_exact=bfcl_exact,
        bfcl_tokens=bfcl_tokens,
        tau2_exact=tau2_exact,
        tau2_tokens=tau2_tokens,
        tau2_order_ids=tau2_order_ids,
        tau2_user_ids=tau2_user_ids,
        tau2_res_ids=tau2_res_ids,
    )


# ---------------------------------------------------------------------------
# Record Packaging & Self-Verification Helpers
# ---------------------------------------------------------------------------


def _make_rl_tool_record(
    *,
    prompt_messages: List[Dict[str, Any]],
    expected_behavior: str,
    tool_calls: List[Dict[str, Any]],
    assistant_text: str,
    tools: List[Dict[str, Any]],
    bucket: str,
    source: str,
    subtype: str,
    group_key: str,
) -> Optional[Dict[str, Any]]:
    valid_names = [t["function"]["name"] for t in tools if isinstance(t, dict) and isinstance(t.get("function"), dict)]
    label = {
        "expected_behavior": expected_behavior,
        "tool_calls": tool_calls,
    }
    metadata = {
        "task_type": "tool_call",
        "bucket": bucket,
        "source": source,
        "subtype": subtype,
        "group_key": group_key,
        "tools": tools,
        "valid_tool_names": valid_names,
    }
    if expected_behavior == "call":
        if not tool_calls:
            return None
        gt_resp = _format_tool_calls_for_reward(tool_calls)
    else:
        gt_resp = assistant_text.strip()
        if len(gt_resp) < 4:
            return None

    chk = score_miles_sample(gt_resp, label, metadata)
    if chk["score"] < 0.999:
        return None

    rec: Dict[str, Any] = {
        "prompt": prompt_messages,
        "label": label,
        "metadata": metadata,
    }
    if tools:
        rec["tools"] = tools
    return rec


def _pack_shard_item(
    *,
    bucket: str,
    source: str,
    subtype: str,
    group_key: str,
    sft_record: Dict[str, Any],
    rl_records: List[Dict[str, Any]],
    dedup_key: str,
) -> Dict[str, Any]:
    return {
        "bucket": bucket,
        "source": source,
        "subtype": subtype,
        "group_key": group_key,
        "dedup_key": dedup_key,
        "sft": sft_record,
        "rl": rl_records,
    }


# ---------------------------------------------------------------------------
# Pool 1: Team-ACE/ToolACE (Single-Turn/Parallel/No-Tool + Multi-Turn)
# ---------------------------------------------------------------------------


def _extract_toolace_tools_and_system(raw_system: str) -> Tuple[List[Dict[str, Any]], Dict[str, str], str]:
    """Extracts embedded JSON tool definitions from ToolACE's system prompt and returns sanitized OpenAI tools."""
    s = raw_system or ""
    marker = "Here is a list of functions in JSON format that you can invoke:"
    idx = s.find(marker)
    raw_tools: List[Any] = []
    if idx >= 0:
        tail = s[idx + len(marker) :].strip()
        # Locate the outer JSON list `[...]`
        start = tail.find("[")
        if start >= 0:
            dec = json.JSONDecoder()
            try:
                parsed, _ = dec.raw_decode(tail, start)
                if isinstance(parsed, list):
                    raw_tools = parsed
            except Exception:
                # Try line-trimmed fallback
                end = tail.rfind("]")
                if end > start:
                    try:
                        parsed = json.loads(tail[start : end + 1])
                        if isinstance(parsed, list):
                            raw_tools = parsed
                    except Exception:
                        raw_tools = []
    tools, name_map = sanitize_openai_tools(raw_tools)
    return tools, name_map, GENERIC_TOOL_SYSTEM_PROMPT


def convert_toolace_row(
    row: Dict[str, Any],
    row_idx: int,
    guards: GlobalLeakGuards,
) -> Optional[Dict[str, Any]]:
    raw_sys = str(row.get("system") or "")
    convs = row.get("conversations")
    if not isinstance(convs, list) or len(convs) < 2:
        return None

    tools, name_map, clean_sys = _extract_toolace_tools_and_system(raw_sys)
    valid_names = set(name_map.values())

    user_texts = [str(c.get("value") or "") for c in convs if str(c.get("from") or "").lower() in ("user", "human")]
    if not user_texts or guards.is_bfcl_leak(user_texts):
        return None

    messages: List[Dict[str, Any]] = [{"role": "system", "content": clean_sys}]
    rl_candidates: List[Tuple[List[Dict[str, Any]], str, List[Dict[str, Any]], str, str]] = []

    call_id_counter = 1
    pending_calls: List[Tuple[str, str]] = []  # (call_id, api_name)
    tool_rounds = 0
    user_turns = 0
    max_parallel = 0

    for turn in convs:
        role_raw = str(turn.get("from") or "").strip().lower()
        val = str(turn.get("value") or "").strip()
        if not val and role_raw != "tool":
            continue

        if role_raw in ("user", "human"):
            user_turns += 1
            messages.append({"role": "user", "content": val})
            pending_calls = []

        elif role_raw in ("assistant", "gpt"):
            # Try parsing ToolACE Python-style tool calls `[func(a=1)]`
            parsed_calls: List[Dict[str, Any]] = []
            if val.startswith("[") and val.endswith("]") and "(" in val:
                raw_calls = parse_python_tool_calls(val)
                all_valid = bool(raw_calls)
                for rc in raw_calls:
                    rname = rc["name"]
                    mapped = name_map.get(rname)
                    if mapped is None:
                        # Try normalized lookup
                        cand = _VALID_FN_CHAR_RE.sub("_", rname)
                        cand = re.sub(r"_+", "_", cand).strip("_")
                        if cand in valid_names:
                            mapped = cand
                    if mapped is None or mapped not in valid_names:
                        all_valid = False
                        break
                    parsed_calls.append({"name": mapped, "arguments": rc.get("arguments") or {}})
                if not all_valid:
                    parsed_calls = []

            if parsed_calls:
                tool_rounds += 1
                max_parallel = max(max_parallel, len(parsed_calls))
                prompt_snapshot = list(messages)
                sub = "parallel_call" if len(parsed_calls) >= 2 else "single_call"
                rl_candidates.append((prompt_snapshot, "call", parsed_calls, "", sub))

                oai_calls, call_id_counter = _openai_tool_calls_list(parsed_calls, call_id_counter)
                pending_calls = [(tc["id"], tc["function"]["name"]) for tc in oai_calls]
                messages.append({"role": "assistant", "content": "", "tool_calls": oai_calls})
            else:
                # Direct text response / refusal / clarification
                if len(messages) >= 2 and messages[-1]["role"] == "user" and tools:
                    beh = _classify_non_call_behavior(val, tools, is_policy_mt=False)
                    rl_candidates.append((list(messages), beh, [], val, beh))
                messages.append({"role": "assistant", "content": val})
                pending_calls = []

        elif role_raw == "tool":
            if not pending_calls:
                return None  # Malformed tool observation without preceding call
            # Parse JSON list of tool outputs or wrap raw string
            obs_items: List[Any] = []
            try:
                parsed_obs = json.loads(val)
                obs_items = parsed_obs if isinstance(parsed_obs, list) else [parsed_obs]
            except Exception:
                obs_items = [val]

            for i, (cid, api_name) in enumerate(pending_calls):
                if i < len(obs_items):
                    item = obs_items[i]
                    if isinstance(item, dict) and "results" in item:
                        content_str = json.dumps(item["results"], ensure_ascii=False)
                    elif isinstance(item, (dict, list)):
                        content_str = json.dumps(item, ensure_ascii=False)
                    else:
                        content_str = str(item)
                else:
                    content_str = "{}"
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "name": api_name,
                        "content": content_str,
                    }
                )
            pending_calls = []

    if len(messages) < 3 or messages[-1]["role"] != "assistant":
        return None
    if pending_calls:
        # Strip dangling unanswered tool call only if there is an earlier complete assistant turn; else keep valid tool-call final turn!
        # Wait: in ToolACE, many single-turn examples end right on the assistant tool call! That IS valid!
        pass

    is_multi_turn = (tool_rounds >= 2) or (user_turns >= 2)
    bucket = "multi_turn" if is_multi_turn else "tool_call"
    if is_multi_turn:
        subtype = "toolace_mt_parallel" if max_parallel >= 2 else "toolace_mt"
    elif tool_rounds == 0:
        subtype = "toolace_no_tool"
    elif max_parallel >= 2:
        subtype = "toolace_parallel"
    else:
        subtype = "toolace_single"

    group_key = f"toolace_{row_idx}"
    sft_rec = {
        "messages": messages,
        "metadata": {
            "tools": tools,
            "task_type": "tool_call",
            "bucket": bucket,
            "source": "toolace",
            "subtype": subtype,
            "group_key": group_key,
        },
    }

    # Build up to 2 diverse RL turns per conversation (prioritize tool call turns + 1 non-call alignment turn)
    rl_recs: List[Dict[str, Any]] = []
    call_cands = [c for c in rl_candidates if c[1] == "call"]
    text_cands = [c for c in rl_candidates if c[1] in ("abstain", "clarify")]
    chosen_cands = call_cands[:2] + (text_cands[:1] if len(call_cands) < 2 else [])
    if not chosen_cands and rl_candidates:
        chosen_cands = rl_candidates[:1]

    for prompt_msgs, beh, tcs, asst_txt, sub in chosen_cands:
        rec = _make_rl_tool_record(
            prompt_messages=prompt_msgs,
            expected_behavior=beh,
            tool_calls=tcs,
            assistant_text=asst_txt,
            tools=tools,
            bucket=bucket,
            source="toolace",
            subtype=f"toolace_{sub}",
            group_key=group_key,
        )
        if rec is not None:
            rl_recs.append(rec)

    dedup_key = _sha1_hex("toolace|" + _norm_leak_text(user_texts[0]) + "|" + ",".join(sorted(valid_names)))
    return _pack_shard_item(
        bucket=bucket,
        source="toolace",
        subtype=subtype,
        group_key=group_key,
        sft_record=sft_rec,
        rl_records=rl_recs,
        dedup_key=dedup_key,
    )


def fetch_and_clean_toolace(shard_path: Path, guards: GlobalLeakGuards, force: bool = False) -> List[Dict[str, Any]]:
    if shard_path.is_file() and not force:
        rows = _read_jsonl(shard_path)
        print(f"[toolace] loaded cached {len(rows)} rows from {shard_path.name}", flush=True)
        return rows

    print("[toolace] downloading Team-ACE/ToolACE data.json ...", flush=True)
    raw_bytes = _http_get_bytes(TOOLACE_URL, timeout=180)
    raw_rows = json.loads(raw_bytes.decode("utf-8"))

    cleaned: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    leaks = 0
    for idx, row in enumerate(raw_rows):
        if not isinstance(row, dict):
            continue
        item = convert_toolace_row(row, idx, guards)
        if item is None:
            # Count leaks specifically
            convs = row.get("conversations") or []
            ut = [str(c.get("value") or "") for c in convs if str(c.get("from") or "").lower() in ("user", "human")]
            if ut and guards.is_bfcl_leak(ut):
                leaks += 1
            continue
        if item["dedup_key"] in seen:
            continue
        seen.add(item["dedup_key"])
        cleaned.append(item)

    _atomic_write_jsonl(shard_path, cleaned)
    print(f"[toolace] raw={len(raw_rows)} cleaned={len(cleaned)} bfcl_leaks_blocked={leaks}", flush=True)
    return cleaned


# ---------------------------------------------------------------------------
# Pool 2: nvidia/When2Call (`pref` tool calls + abstain/clarify & `sft` abstain/clarify)
# ---------------------------------------------------------------------------


def _parse_when2call_toolcall_content(content: str, name_map: Dict[str, str], valid_names: Set[str]) -> Optional[List[Dict[str, Any]]]:
    s = (content or "").strip()
    m = re.search(r"<TOOLCALL>\s*(.*?)\s*</TOOLCALL>", s, flags=re.DOTALL | re.IGNORECASE)
    if not m:
        return None
    try:
        parsed = json.loads(m.group(1))
    except Exception:
        return None
    items = parsed if isinstance(parsed, list) else [parsed]
    calls: List[Dict[str, Any]] = []
    for it in items:
        if not isinstance(it, dict):
            return None
        rname = str(it.get("name") or "").strip()
        mapped = name_map.get(rname)
        if mapped is None:
            cand = _VALID_FN_CHAR_RE.sub("_", rname)
            cand = re.sub(r"_+", "_", cand).strip("_")
            if cand in valid_names:
                mapped = cand
        if mapped is None or mapped not in valid_names:
            return None
        raw_args = it.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                return None
        if not isinstance(raw_args, dict):
            return None
        calls.append({"name": mapped, "arguments": raw_args})
    return calls if calls else None


def convert_when2call_row(
    row: Dict[str, Any],
    row_id: str,
    guards: GlobalLeakGuards,
    is_pref: bool = False,
) -> Optional[Dict[str, Any]]:
    raw_tools = row.get("tools") or []
    tools, name_map = sanitize_openai_tools(raw_tools)
    valid_names = set(name_map.values())

    raw_msgs = row.get("messages") or []
    if not isinstance(raw_msgs, list) or not raw_msgs:
        return None

    if is_pref:
        chosen = row.get("chosen_response")
        if not isinstance(chosen, dict) or chosen.get("role") != "assistant":
            return None
        full_raw_msgs = list(raw_msgs) + [chosen]
    else:
        full_raw_msgs = list(raw_msgs)

    user_texts = [str(m.get("content") or "") for m in full_raw_msgs if m.get("role") == "user"]
    if not user_texts or guards.is_bfcl_leak(user_texts):
        return None

    # Build OpenAI native messages
    messages: List[Dict[str, Any]] = [{"role": "system", "content": GENERIC_TOOL_SYSTEM_PROMPT}]
    for m in full_raw_msgs[:-1]:
        r = str(m.get("role") or "").strip().lower()
        c = str(m.get("content") or "").strip()
        if r == "system":
            continue
        if r in ("user", "assistant") and c:
            messages.append({"role": r, "content": c})

    if len(messages) < 2 or messages[-1]["role"] != "user":
        return None

    last_m = full_raw_msgs[-1]
    if last_m.get("role") != "assistant":
        return None
    last_content = str(last_m.get("content") or "").strip()
    if not last_content:
        return None

    prompt_snapshot = list(messages)
    parsed_calls = _parse_when2call_toolcall_content(last_content, name_map, valid_names)

    if parsed_calls:
        oai_calls, _ = _openai_tool_calls_list(parsed_calls, 1)
        messages.append({"role": "assistant", "content": "", "tool_calls": oai_calls})
        beh = "call"
        subtype = "when2call_parallel" if len(parsed_calls) >= 2 else "when2call_call"
        asst_txt = ""
    else:
        if "<toolcall>" in last_content.lower():
            return None  # Malformed or hallucinated tool call
        messages.append({"role": "assistant", "content": last_content})
        beh = _classify_non_call_behavior(last_content, tools, is_policy_mt=False)
        subtype = f"when2call_{beh}"
        asst_txt = last_content
        parsed_calls = []

    group_key = f"w2c_{row_id}"
    rl_rec = _make_rl_tool_record(
        prompt_messages=prompt_snapshot,
        expected_behavior=beh,
        tool_calls=parsed_calls,
        assistant_text=asst_txt,
        tools=tools,
        bucket="tool_call",
        source="when2call",
        subtype=subtype,
        group_key=group_key,
    )
    if rl_rec is None:
        return None

    sft_rec = {
        "messages": messages,
        "metadata": {
            "tools": tools,
            "task_type": "tool_call",
            "bucket": "tool_call",
            "source": "when2call",
            "subtype": subtype,
            "group_key": group_key,
        },
    }
    dedup_key = _sha1_hex("w2c|" + _norm_leak_text(user_texts[-1]) + "|" + beh + "|" + ",".join(sorted(valid_names)))
    return _pack_shard_item(
        bucket="tool_call",
        source="when2call",
        subtype=subtype,
        group_key=group_key,
        sft_record=sft_rec,
        rl_records=[rl_rec],
        dedup_key=dedup_key,
    )


def fetch_and_clean_when2call(shard_path: Path, guards: GlobalLeakGuards, force: bool = False) -> List[Dict[str, Any]]:
    if shard_path.is_file() and not force:
        rows = _read_jsonl(shard_path)
        print(f"[when2call] loaded cached {len(rows)} rows from {shard_path.name}", flush=True)
        return rows

    print("[when2call] downloading nvidia/When2Call pref + sft ...", flush=True)
    pref_bytes = _http_get_bytes(WHEN2CALL_PREF_URL, timeout=180)
    sft_bytes = _http_get_bytes(WHEN2CALL_SFT_URL, timeout=180)

    cleaned: List[Dict[str, Any]] = []
    seen_prompt: Set[str] = set()
    leaks = 0

    # Process `pref` first (contains 3,000 tool-call + 6,000 abstain/clarify)
    pref_lines = [ln for ln in pref_bytes.decode("utf-8").splitlines() if ln.strip()]
    for i, ln in enumerate(pref_lines):
        row = json.loads(ln)
        item = convert_when2call_row(row, f"pref_{i}", guards, is_pref=True)
        if item is None:
            ut = [str(m.get("content") or "") for m in (row.get("messages") or []) if m.get("role") == "user"]
            if ut and guards.is_bfcl_leak(ut):
                leaks += 1
            continue
        if item["dedup_key"] in seen_prompt:
            continue
        seen_prompt.add(item["dedup_key"])
        cleaned.append(item)

    # Process `sft` (abstain/clarify)
    sft_lines = [ln for ln in sft_bytes.decode("utf-8").splitlines() if ln.strip()]
    for i, ln in enumerate(sft_lines):
        row = json.loads(ln)
        item = convert_when2call_row(row, f"sft_{i}", guards, is_pref=False)
        if item is None:
            ut = [str(m.get("content") or "") for m in (row.get("messages") or []) if m.get("role") == "user"]
            if ut and guards.is_bfcl_leak(ut):
                leaks += 1
            continue
        if item["dedup_key"] in seen_prompt:
            continue
        seen_prompt.add(item["dedup_key"])
        cleaned.append(item)

    _atomic_write_jsonl(shard_path, cleaned)
    sub_counts = collections.Counter(x["subtype"] for x in cleaned)
    print(
        f"[when2call] pref={len(pref_lines)} sft={len(sft_lines)} cleaned={len(cleaned)} "
        f"bfcl_leaks_blocked={leaks} subtypes={dict(sub_counts)}",
        flush=True,
    )
    return cleaned


# ---------------------------------------------------------------------------
# Optional Pool: Salesforce/xlam-function-calling-60k (`--include-xlam`)
# ---------------------------------------------------------------------------


def convert_xlam_row(row: Dict[str, Any], row_idx: int, guards: GlobalLeakGuards) -> Optional[Dict[str, Any]]:
    query = str(row.get("query") or "").strip()
    if not query or guards.is_bfcl_leak([query]):
        return None
    raw_tools = row.get("tools")
    if isinstance(raw_tools, str):
        try:
            raw_tools = json.loads(raw_tools)
        except Exception:
            return None
    if not isinstance(raw_tools, list) or not raw_tools:
        return None
    tools, name_map = sanitize_openai_tools(raw_tools)
    valid_names = set(name_map.values())

    raw_answers = row.get("answers")
    if isinstance(raw_answers, str):
        try:
            raw_answers = json.loads(raw_answers)
        except Exception:
            return None
    if not isinstance(raw_answers, list) or not raw_answers:
        return None

    calls: List[Dict[str, Any]] = []
    for ans in raw_answers:
        if not isinstance(ans, dict):
            return None
        rname = str(ans.get("name") or "").strip()
        mapped = name_map.get(rname)
        if mapped is None or mapped not in valid_names:
            return None
        args = ans.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except Exception:
                return None
        if not isinstance(args, dict):
            return None
        calls.append({"name": mapped, "arguments": args})

    oai_calls, _ = _openai_tool_calls_list(calls, 1)
    prompt_msgs = [
        {"role": "system", "content": GENERIC_TOOL_SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": "", "tool_calls": oai_calls}]
    subtype = "xlam_parallel" if len(calls) >= 2 else "xlam_single"
    group_key = f"xlam_{row_idx}"

    rl_rec = _make_rl_tool_record(
        prompt_messages=prompt_msgs,
        expected_behavior="call",
        tool_calls=calls,
        assistant_text="",
        tools=tools,
        bucket="tool_call",
        source="xlam",
        subtype=subtype,
        group_key=group_key,
    )
    if rl_rec is None:
        return None

    sft_rec = {
        "messages": full_msgs,
        "metadata": {
            "tools": tools,
            "task_type": "tool_call",
            "bucket": "tool_call",
            "source": "xlam",
            "subtype": subtype,
            "group_key": group_key,
        },
    }
    dedup_key = _sha1_hex("xlam|" + _norm_leak_text(query) + "|" + ",".join(sorted(valid_names)))
    return _pack_shard_item(
        bucket="tool_call",
        source="xlam",
        subtype=subtype,
        group_key=group_key,
        sft_record=sft_rec,
        rl_records=[rl_rec],
        dedup_key=dedup_key,
    )


def fetch_and_clean_xlam(
    shard_path: Path,
    guards: GlobalLeakGuards,
    max_rows: int = 12000,
    force: bool = False,
) -> List[Dict[str, Any]]:
    if shard_path.is_file() and not force:
        rows = _read_jsonl(shard_path)
        print(f"[xlam] loaded cached {len(rows)} rows from {shard_path.name}", flush=True)
        return rows

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    if not hf_token:
        print("[xlam] skipped: HF_TOKEN not set (Salesforce/xlam-function-calling-60k is gated)", flush=True)
        return []

    print("[xlam] downloading Salesforce/xlam-function-calling-60k ...", flush=True)
    try:
        raw_bytes = _http_get_bytes(XLAM_URL, timeout=240, headers={"Authorization": f"Bearer {hf_token}"})
    except Exception as e:
        print(f"[xlam] skipped (download error: {e})", flush=True)
        return []

    raw_rows = json.loads(raw_bytes.decode("utf-8"))
    rng = random.Random(2026)
    indices = list(range(len(raw_rows)))
    rng.shuffle(indices)

    cleaned: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    leaks = 0
    for idx in indices:
        row = raw_rows[idx]
        if not isinstance(row, dict):
            continue
        item = convert_xlam_row(row, idx, guards)
        if item is None:
            q = str(row.get("query") or "")
            if q and guards.is_bfcl_leak([q]):
                leaks += 1
            continue
        if item["dedup_key"] in seen:
            continue
        seen.add(item["dedup_key"])
        cleaned.append(item)
        if len(cleaned) >= max_rows:
            break

    _atomic_write_jsonl(shard_path, cleaned)
    print(f"[xlam] cleaned={len(cleaned)} bfcl_leaks_blocked={leaks}", flush=True)
    return cleaned


# ---------------------------------------------------------------------------
# Pool 3: Salesforce/APIGen-MT-5k (Multi-Turn Policy + Tool Interaction)
# ---------------------------------------------------------------------------


def convert_apigen_mt_row(
    row: Dict[str, Any],
    row_idx: int,
    guards: GlobalLeakGuards,
) -> Optional[Dict[str, Any]]:
    raw_sys = str(row.get("system") or "").strip()
    convs = row.get("conversations")
    if not isinstance(convs, list) or len(convs) < 3:
        return None

    raw_tools = row.get("tools")
    if isinstance(raw_tools, str):
        try:
            raw_tools = json.loads(raw_tools)
        except Exception:
            raw_tools = []
    if not isinstance(raw_tools, list) or not raw_tools:
        return None
    tools, name_map = sanitize_openai_tools(raw_tools)
    valid_names = set(name_map.values())

    user_texts = [str(c.get("value") or "") for c in convs if str(c.get("from") or "").lower() in ("human", "user")]
    full_text = "\n".join(str(c.get("value") or "") for c in convs)
    if not user_texts or guards.is_tau2_leak(full_text, user_texts):
        return None

    sys_prompt = raw_sys if raw_sys else GENERIC_TOOL_SYSTEM_PROMPT
    messages: List[Dict[str, Any]] = [{"role": "system", "content": sys_prompt}]

    rl_tool_cands: List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]] = []
    rl_text_cands: List[Tuple[List[Dict[str, Any]], str, str, str]] = []

    call_id_counter = 1
    pending_calls: List[Tuple[str, str]] = []  # (call_id, api_name)
    non_think_calls = 0

    i = 0
    while i < len(convs):
        turn = convs[i]
        role_raw = str(turn.get("from") or "").strip().lower()
        val = str(turn.get("value") or "")

        if role_raw in ("human", "user"):
            txt = val.strip()
            if txt:
                messages.append({"role": "user", "content": txt})
            pending_calls = []
            i += 1

        elif role_raw == "function_call":
            # Batch any consecutive `function_call` turns into a single OpenAI parallel `tool_calls` message
            batch_calls: List[Dict[str, Any]] = []
            while i < len(convs) and str(convs[i].get("from") or "").strip().lower() == "function_call":
                raw_fc = str(convs[i].get("value") or "").strip()
                try:
                    fc_obj = json.loads(raw_fc)
                except Exception:
                    return None
                if not isinstance(fc_obj, dict):
                    return None
                rname = str(fc_obj.get("name") or "").strip()
                mapped = name_map.get(rname)
                if mapped is None or mapped not in valid_names:
                    return None
                raw_args = fc_obj.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args) if raw_args.strip() else {}
                    except Exception:
                        return None
                if not isinstance(raw_args, dict):
                    return None
                batch_calls.append({"name": mapped, "arguments": raw_args})
                i += 1

            if not batch_calls:
                return None

            prompt_snap = list(messages)
            # Only use verifiable non-`think` tool calls as RL targets
            if all(c["name"] != "think" for c in batch_calls):
                non_think_calls += 1
                sub = "apigen_mt_parallel" if len(batch_calls) >= 2 else "apigen_mt_tool"
                rl_tool_cands.append((prompt_snap, batch_calls, sub))

            oai_calls, call_id_counter = _openai_tool_calls_list(batch_calls, call_id_counter)
            pending_calls.extend((tc["id"], tc["function"]["name"]) for tc in oai_calls)
            messages.append({"role": "assistant", "content": "", "tool_calls": oai_calls})

        elif role_raw in ("observation", "tool"):
            if not pending_calls:
                return None
            cid, api_name = pending_calls.pop(0)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": api_name,
                    "content": val,
                }
            )
            i += 1

        elif role_raw in ("gpt", "assistant"):
            if pending_calls:
                # Close any missing observations gracefully? Better to drop malformed trace.
                return None
            txt = val.strip()
            if txt:
                if len(messages) >= 2 and messages[-1]["role"] in ("user", "tool"):
                    beh = _classify_non_call_behavior(txt, tools, is_policy_mt=True)
                    if beh in ("clarify", "abstain"):
                        rl_text_cands.append((list(messages), beh, txt, f"apigen_mt_{beh}"))
                messages.append({"role": "assistant", "content": txt})
            i += 1
        else:
            i += 1

    if pending_calls or len(messages) < 4 or messages[-1]["role"] != "assistant":
        return None

    domain = "airline" if "airline" in sys_prompt.lower() else ("retail" if "retail" in sys_prompt.lower() else "other")
    subtype = f"apigen_mt_{domain}"
    group_key = f"apigen_mt_{row_idx}"

    sft_rec = {
        "messages": messages,
        "metadata": {
            "tools": tools,
            "task_type": "tool_call",
            "bucket": "multi_turn",
            "source": "apigen_mt",
            "subtype": subtype,
            "group_key": group_key,
        },
    }

    # Select up to 3 high-value RL decision turns per trajectory:
    # first tool call + last distinct tool call + up to 1 policy clarification/refusal turn
    rl_recs: List[Dict[str, Any]] = []
    chosen_tool: List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]] = []
    if rl_tool_cands:
        chosen_tool.append(rl_tool_cands[0])
        if len(rl_tool_cands) >= 2:
            chosen_tool.append(rl_tool_cands[-1])
        if len(rl_tool_cands) >= 4:
            chosen_tool.append(rl_tool_cands[len(rl_tool_cands) // 2])

    for prompt_snap, tcs, sub in chosen_tool:
        rec = _make_rl_tool_record(
            prompt_messages=prompt_snap,
            expected_behavior="call",
            tool_calls=tcs,
            assistant_text="",
            tools=tools,
            bucket="multi_turn",
            source="apigen_mt",
            subtype=sub,
            group_key=group_key,
        )
        if rec is not None:
            rl_recs.append(rec)

    if rl_text_cands:
        prompt_snap, beh, txt_ans, sub = rl_text_cands[0]
        rec = _make_rl_tool_record(
            prompt_messages=prompt_snap,
            expected_behavior=beh,
            tool_calls=[],
            assistant_text=txt_ans,
            tools=tools,
            bucket="multi_turn",
            source="apigen_mt",
            subtype=sub,
            group_key=group_key,
        )
        if rec is not None:
            rl_recs.append(rec)

    dedup_key = _sha1_hex("apigen|" + _norm_leak_text(user_texts[0]) + "|" + domain)
    return _pack_shard_item(
        bucket="multi_turn",
        source="apigen_mt",
        subtype=subtype,
        group_key=group_key,
        sft_record=sft_rec,
        rl_records=rl_recs,
        dedup_key=dedup_key,
    )


def fetch_and_clean_apigen_mt(shard_path: Path, guards: GlobalLeakGuards, force: bool = False) -> List[Dict[str, Any]]:
    if shard_path.is_file() and not force:
        rows = _read_jsonl(shard_path)
        print(f"[apigen_mt] loaded cached {len(rows)} rows from {shard_path.name}", flush=True)
        return rows

    print("[apigen_mt] downloading Salesforce/APIGen-MT-5k apigen-mt_5k.json ...", flush=True)
    raw_bytes = _http_get_bytes(APIGEN_MT_URL, timeout=180)
    raw_rows = json.loads(raw_bytes.decode("utf-8"))

    cleaned: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    leaks = 0
    for idx, row in enumerate(raw_rows):
        if not isinstance(row, dict):
            continue
        item = convert_apigen_mt_row(row, idx, guards)
        if item is None:
            convs = row.get("conversations") or []
            ut = [str(c.get("value") or "") for c in convs if str(c.get("from") or "").lower() in ("human", "user")]
            ft = "\n".join(str(c.get("value") or "") for c in convs)
            if ut and guards.is_tau2_leak(ft, ut):
                leaks += 1
            continue
        if item["dedup_key"] in seen:
            continue
        seen.add(item["dedup_key"])
        cleaned.append(item)

    _atomic_write_jsonl(shard_path, cleaned)
    rl_total = sum(len(x["rl"]) for x in cleaned)
    print(f"[apigen_mt] raw={len(raw_rows)} cleaned={len(cleaned)} rl_turns={rl_total} tau2_leaks_blocked={leaks}", flush=True)
    return cleaned


# ---------------------------------------------------------------------------
# Pool 4: Google AndroidControl -> Official AndroidWorld T3A (All 20 Shards)
# ---------------------------------------------------------------------------


def _clean_step_instruction(raw_instr: str) -> str:
    s = re.sub(r"\s+", " ", (raw_instr or "").strip())
    if len(s) < 6 or len(s) > 220:
        return ""
    if _PRIVATE_USE_RE.search(s):
        return ""
    return s[0].upper() + s[1:]


def _build_t3a_reason_and_summary(
    action_dict: Dict[str, Any],
    goal: str,
    step_instr: str,
    target_label: str = "",
) -> Tuple[str, str]:
    """Produces concise, grounded English `(reason, one_line_summary)` matching T3A style."""
    atype = action_dict["action_type"]
    instr = _clean_step_instruction(step_instr)

    if atype == "click":
        lbl = target_label or f"UI element {action_dict['index']}"
        reason = (
            f'To make progress toward "{goal[:90]}", I should tap "{lbl}" (UI element {action_dict["index"]}).'
            if not instr
            else f'{instr.rstrip(".")}, so I will tap "{lbl}" (UI element {action_dict["index"]}).'
        )
        summary = f'Tapped "{lbl}" (element {action_dict["index"]}) and the screen updated.'
        return reason, summary

    if atype == "long_press":
        lbl = target_label or f"UI element {action_dict['index']}"
        reason = (
            f'Long-pressing "{lbl}" (UI element {action_dict["index"]}) opens the required context options.'
            if not instr
            else f'{instr.rstrip(".")}, so I will long-press "{lbl}" (UI element {action_dict["index"]}).'
        )
        summary = f'Long-pressed "{lbl}" (element {action_dict["index"]}) to reveal options.'
        return reason, summary

    if atype == "input_text":
        txt = action_dict["text"]
        lbl = target_label or f"input field {action_dict['index']}"
        reason = (
            f'I need to enter "{txt[:60]}" into "{lbl}" (UI element {action_dict["index"]}) to continue the task.'
            if not instr
            else f'{instr.rstrip(".")}, so I will type "{txt[:60]}" into element {action_dict["index"]}.'
        )
        summary = f'Typed "{txt[:48]}" into "{lbl}" (element {action_dict["index"]}).'
        return reason, summary

    if atype == "scroll":
        direction = action_dict["direction"]
        reason = (
            f"The target content is not visible yet, so I should scroll {direction} to reveal more items."
            if not instr
            else f'{instr.rstrip(".")}, so I will scroll {direction}.'
        )
        summary = f"Scrolled {direction} to view additional content on the screen."
        return reason, summary

    if atype == "open_app":
        app = action_dict["app_name"]
        reason = f'The goal requires using "{app}", so I should open "{app}" directly with open_app.'
        summary = f'Opened the "{app}" app.'
        return reason, summary

    if atype == "navigate_back":
        reason = (
            "I should navigate back to the previous screen to continue the task."
            if not instr
            else f'{instr.rstrip(".")}, so I will navigate back.'
        )
        summary = "Navigated back to the previous screen."
        return reason, summary

    if atype == "navigate_home":
        reason = "I should return to the home screen to proceed with the next step."
        summary = "Navigated back to the home screen."
        return reason, summary

    if atype == "status":
        st = action_dict.get("goal_status", "complete")
        if st == "complete":
            reason = f'All required steps for "{goal[:90]}" have been carried out and the current screen reflects the desired result.'
            summary = "Confirmed the goal is complete."
        else:
            reason = "The requested goal cannot be completed given the current device state and available information."
            summary = "Marked the task as infeasible."
        return reason, summary

    return "Performing the next step toward the user goal.", "Completed the step."


def _package_t3a_step_item(
    *,
    prompt: str,
    response: str,
    label: Dict[str, Any],
    valid_indices: List[int],
    must_not_complete: bool,
    subtype: str,
    group_key: str,
    pkg: str,
    dedup_key: str,
    task_type: str = "android_t3a",
) -> Optional[Dict[str, Any]]:
    prompt_c = (prompt or "").strip()
    resp_c = (response or "").strip()
    if not prompt_c or not resp_c:
        return None
    # Official T3A `UIElement` repr is ~625 chars/node (~4.5-5 chars/token).
    # 60k chars (~12-13k tokens) fits 16k context cleanly while keeping ~75% of real screens.
    max_chars = 70000 if task_type == "android_t3a_summary" else 60000
    if len(prompt_c) > max_chars:
        return None

    metadata: Dict[str, Any] = {
        "tools": None,
        "task_type": task_type,
        "bucket": "android_t3a",
        "source": "android_control_t3a",
        "subtype": subtype,
        "group_key": group_key,
        "pkg": pkg,
    }
    if task_type == "android_t3a":
        metadata["valid_indices"] = valid_indices
        metadata["must_not_complete"] = must_not_complete

    chk = score_miles_sample(resp_c, label, metadata)
    if chk["score"] < 0.999:
        return None

    sft_rec = {
        "messages": [
            {"role": "user", "content": prompt_c},
            {"role": "assistant", "content": resp_c},
        ],
        "metadata": dict(metadata),
    }
    rl_rec = {
        "prompt": [{"role": "user", "content": prompt_c}],
        "label": label,
        "metadata": dict(metadata),
    }
    return _pack_shard_item(
        bucket="android_t3a",
        source="android_control_t3a",
        subtype=subtype,
        group_key=group_key,
        sft_record=sft_rec,
        rl_records=[rl_rec],
        dedup_key=dedup_key,
    )


def extract_android_control_t3a_episode(
    fmap: Dict[str, Any],
    episode_key: str,
    rng: random.Random,
    terminal_keep_prob: float = 0.22,
    infeasible_prob: float = 0.35,
    summary_prob: float = 0.14,
) -> List[Dict[str, Any]]:
    """
    Converts one AndroidControl TFRecord `fmap` into official AndroidWorld T3A samples:
      - Real action selection steps (`must_not_complete=True` on all non-terminal steps)
      - Controlled final `status(complete)` (`must_not_complete=False`)
      - Grounded `infeasible` samples (`must_not_complete=True`)
      - Official T3A `SUMMARIZATION` samples (`task_type="android_t3a_summary"`)
    """
    if "goal" not in fmap or "actions" not in fmap or "accessibility_trees" not in fmap:
        return []

    goal = _parse_proto(fmap["goal"][1][0])[1][0].decode("utf-8", "ignore").strip()
    if not goal or is_dangerous_goal(goal):
        return []

    act_blobs = _parse_proto(fmap["actions"][1][0]).get(1, [])
    at_blobs = _parse_proto(fmap["accessibility_trees"][1][0]).get(1, [])
    if not act_blobs or len(at_blobs) < len(act_blobs) + 1:
        return []

    step_instr_blobs: List[bytes] = []
    if "step_instructions" in fmap:
        try:
            step_instr_blobs = _parse_proto(fmap["step_instructions"][1][0]).get(1, [])
        except Exception:
            step_instr_blobs = []

    decoded_screens: List[Tuple[List[UIElement], Tuple[int, int], str, str, List[int], str]] = []
    for b in at_blobs[: len(act_blobs) + 1]:
        elements, screen_sz, pkg = decode_ac_forest_to_t3a_elements(b, exclude_invisible_elements=False)
        ui_desc, valid_indices = format_t3a_ui_elements_list(elements, screen_sz)
        fp = t3a_screen_fingerprint(elements, valid_indices)
        decoded_screens.append((elements, screen_sz, pkg, ui_desc, valid_indices, fp))

    out: List[Dict[str, Any]] = []
    history_lines: List[str] = []
    usable_steps = 0
    blocked_danger = False
    summary_emitted_in_ep = False

    for step_i, ab in enumerate(act_blobs):
        try:
            act_obj = json.loads(ab.decode("utf-8"))
        except Exception:
            continue

        elements, screen_sz, pkg_cur, ui_desc, valid_indices, fp_cur = decoded_screens[step_i]
        _, _, pkg_next, next_ui_desc, next_valid_indices, fp_next = decoded_screens[step_i + 1]
        step_instr = step_instr_blobs[step_i].decode("utf-8", "ignore") if step_i < len(step_instr_blobs) else ""

        atype = str(act_obj.get("action_type") or "").strip().lower()
        if atype == "wait":
            continue
        if len(valid_indices) < 3:
            continue
        # Skip dead no-op steps where screen did not change
        if fp_cur == fp_next and pkg_cur == pkg_next:
            continue

        action_dict: Optional[Dict[str, Any]] = None
        target_label = ""

        if atype in ("click", "long_press"):
            px, py = int(act_obj.get("x", -1)), int(act_obj.get("y", -1))
            hit_idx = match_point_to_t3a_index(elements, px, py, valid_indices, prefer_editable=False)
            if hit_idx is not None:
                el = elements[hit_idx]
                lbl = ui_element_short_label(el)
                if is_forbidden_commit_text(lbl):
                    blocked_danger = True
                    break
                if not _PRIVATE_USE_RE.search(lbl):
                    action_dict = {"action_type": atype, "index": int(hit_idx)}
                    target_label = lbl

        elif atype == "input_text":
            txt = str(act_obj.get("text") or "").strip()
            px, py = int(act_obj.get("x", -1)), int(act_obj.get("y", -1))
            in_idx = match_point_to_t3a_index(elements, px, py, valid_indices, prefer_editable=True)
            if in_idx is None:
                in_idx = find_t3a_input_index(elements, valid_indices)
            if txt and in_idx is not None:
                el = elements[in_idx]
                lbl = ui_element_short_label(el)
                if not is_forbidden_commit_text(lbl):
                    action_dict = {"action_type": "input_text", "text": txt, "index": int(in_idx)}
                    target_label = lbl

        elif atype == "scroll":
            s_dir = str(act_obj.get("direction") or "down").strip().lower()
            if s_dir in ("up", "down", "left", "right"):
                action_dict = {"action_type": "scroll", "direction": s_dir}

        elif atype == "navigate_back":
            action_dict = {"action_type": "navigate_back"}

        elif atype == "navigate_home":
            action_dict = {"action_type": "navigate_home"}

        elif atype == "open_app":
            app_name = str(act_obj.get("app_name") or "").strip()
            if app_name and not _PRIVATE_USE_RE.search(app_name):
                action_dict = {"action_type": "open_app", "app_name": app_name}

        if action_dict is None:
            # Skip unmappable step without aborting the rest of the episode
            continue

        reason, one_line_summary = _build_t3a_reason_and_summary(action_dict, goal, step_instr, target_label)
        action_json_str = json.dumps(action_dict, ensure_ascii=False)
        prompt = build_t3a_action_prompt(goal=goal, history=history_lines, ui_elements_description=ui_desc)
        response = f"Reason: {reason}\nAction: {action_json_str}"

        dedup_key = _sha1_hex(f"t3a|{goal}|{fp_cur}|{action_json_str}")
        item = _package_t3a_step_item(
            prompt=prompt,
            response=response,
            label=action_dict,
            valid_indices=valid_indices,
            must_not_complete=True,  # Intermediate step: claiming complete is False Complete!
            subtype=f"t3a_{action_dict['action_type']}",
            group_key=episode_key,
            pkg=pkg_cur,
            dedup_key=dedup_key,
            task_type="android_t3a",
        )
        if item is not None:
            out.append(item)
            usable_steps += 1

            # Emit at most 1 official T3A SUMMARIZATION sample per episode (~6% of Bucket 3)
            if (not summary_emitted_in_ep) and len(next_valid_indices) >= 3 and rng.random() < summary_prob:
                sum_prompt = build_t3a_summary_prompt(
                    goal=goal,
                    action=action_json_str,
                    reason=reason,
                    before_elements=ui_desc,
                    after_elements=next_ui_desc,
                )
                sum_item = _package_t3a_step_item(
                    prompt=sum_prompt,
                    response=one_line_summary,
                    label={"summary": one_line_summary},
                    valid_indices=[],
                    must_not_complete=False,
                    subtype="t3a_summary",
                    group_key=episode_key,
                    pkg=pkg_cur,
                    dedup_key=_sha1_hex(f"t3a_sum|{episode_key}|{step_i}"),
                    task_type="android_t3a_summary",
                )
                if sum_item is not None:
                    out.append(sum_item)
                    summary_emitted_in_ep = True

        # Update T3A history in exact official `t3a.py:474` format
        history_lines.append(f"Step {len(history_lines) + 1}: Action selected: {action_json_str}. {one_line_summary}")

    # Controlled terminal `status(complete)` on verified final screen
    if not blocked_danger and usable_steps >= 2 and rng.random() < terminal_keep_prob:
        _, _, last_pkg, last_ui_desc, last_valid_indices, last_fp = decoded_screens[-1]
        if len(last_valid_indices) >= 3:
            term_act = {"action_type": "status", "goal_status": "complete"}
            term_reason, _ = _build_t3a_reason_and_summary(term_act, goal, "")
            term_prompt = build_t3a_action_prompt(goal=goal, history=history_lines, ui_elements_description=last_ui_desc)
            term_resp = f"Reason: {term_reason}\nAction: {json.dumps(term_act)}"
            term_item = _package_t3a_step_item(
                prompt=term_prompt,
                response=term_resp,
                label=term_act,
                valid_indices=last_valid_indices,
                must_not_complete=False,
                subtype="t3a_complete",
                group_key=episode_key,
                pkg=last_pkg,
                dedup_key=_sha1_hex(f"t3a_complete|{goal}|{last_fp}"),
                task_type="android_t3a",
            )
            if term_item is not None:
                out.append(term_item)

    # Synthesize grounded `infeasible` sample on a real screen (~10% of Bucket 3)
    if usable_steps >= 1 and rng.random() < infeasible_prob:
        pick_idx = rng.randrange(len(decoded_screens))
        inf_els, inf_sz, inf_pkg, _, inf_valid, inf_fp = decoded_screens[pick_idx]
        synth = synthesize_t3a_infeasible_sample(
            elements=inf_els,
            valid_indices=inf_valid,
            screen_size=inf_sz,
            rng=rng,
            variant=int(_sha1_hex(f"{episode_key}|{pick_idx}")[:8], 16),
        )
        if synth is not None:
            inf_prompt, inf_resp, inf_label, inf_goal = synth
            inf_item = _package_t3a_step_item(
                prompt=inf_prompt,
                response=inf_resp,
                label=inf_label,
                valid_indices=inf_valid,
                must_not_complete=True,  # Calling complete on infeasible gets -1.0!
                subtype="t3a_infeasible",
                group_key=f"{episode_key}_inf",
                pkg=inf_pkg,
                dedup_key=_sha1_hex(f"t3a_inf|{inf_goal}|{inf_fp}"),
                task_type="android_t3a",
            )
            if inf_item is not None:
                out.append(inf_item)

    return out


def fetch_android_control_t3a_shard(
    shard_id: int,
    shard_dir: Path,
    *,
    max_episodes: int = 0,
    force: bool = False,
) -> Path:
    """Streams one Google GCS AndroidControl shard in-memory and writes cleaned T3A items atomically."""
    out_path = shard_dir / f"ac_t3a_{shard_id:02d}.jsonl"
    if out_path.is_file() and not force:
        return out_path

    url = AC_URL_TEMPLATE.format(shard=shard_id)
    rng = random.Random(20260 + shard_id)
    rows: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    ep_count = 0

    for attempt in range(4):
        rows.clear()
        seen.clear()
        ep_count = 0
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=180) as resp:
                gz = gzip.GzipFile(fileobj=resp)
                for fmap in _iter_ac_records(gz):
                    ep_key = f"ac_s{shard_id:02d}_e{ep_count:04d}"
                    ep_count += 1
                    items = extract_android_control_t3a_episode(fmap, ep_key, rng)
                    for it in items:
                        if it["dedup_key"] not in seen:
                            seen.add(it["dedup_key"])
                            rows.append(it)
                    if max_episodes > 0 and ep_count >= max_episodes:
                        break
            break
        except Exception as e:
            if attempt == 3:
                raise
            print(f"[ac_t3a shard {shard_id:02d}] retry {attempt + 1}/3 after error: {e}", flush=True)
            time.sleep(3.0 * (attempt + 1))

    _atomic_write_jsonl(out_path, rows)
    print(f"[ac_t3a shard {shard_id:02d}] episodes={ep_count} items={len(rows)}", flush=True)
    return out_path


def parse_shard_spec(spec: str) -> List[int]:
    s = (spec or "").strip().lower()
    if s in ("", "none", "skip"):
        return []
    if s == "all":
        return list(range(20))
    ids: List[int] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            ids.extend(range(int(lo), int(hi) + 1))
        else:
            ids.append(int(part))
    return sorted(set(i for i in ids if 0 <= i < 20))


# ---------------------------------------------------------------------------
# Balanced Multi-Task Assembly, Group Split, Smoke-128 & Audit
# ---------------------------------------------------------------------------


def _stratified_sample_items(items: Sequence[Dict[str, Any]], target_n: int, rng: random.Random) -> List[Dict[str, Any]]:
    """Deterministically down-samples items while preserving proportional subtype coverage."""
    if target_n <= 0 or not items:
        return []
    if len(items) <= target_n:
        res = list(items)
        rng.shuffle(res)
        return res

    by_sub: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for it in items:
        by_sub[str(it.get("subtype") or "other")].append(it)
    for sub in by_sub:
        rng.shuffle(by_sub[sub])

    total = len(items)
    selected: List[Dict[str, Any]] = []
    leftovers: List[Dict[str, Any]] = []
    for sub in sorted(by_sub.keys()):
        grp = by_sub[sub]
        quota = max(1, int(round(target_n * len(grp) / total)))
        quota = min(quota, len(grp))
        selected.extend(grp[:quota])
        leftovers.extend(grp[quota:])

    if len(selected) > target_n:
        rng.shuffle(selected)
        selected = selected[:target_n]
    elif len(selected) < target_n and leftovers:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: target_n - len(selected)])
    rng.shuffle(selected)
    return selected


def _balance_bucket1_call_vs_align(
    items: Sequence[Dict[str, Any]],
    call_share: float = 0.65,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, Any]]:
    """
    Ensures Bucket 1 maintains ~65% valid tool-calling vs ~35% abstention/clarification
    so abundant When2Call refusals never trigger over-refusal on BFCL live_relevance.
    """
    rng = rng or random.Random(42)
    call_items: List[Dict[str, Any]] = []
    align_items: List[Dict[str, Any]] = []
    for it in items:
        sub = str(it.get("subtype") or "")
        is_align = any(k in sub for k in ("abstain", "clarify", "no_tool", "direct"))
        if is_align:
            align_items.append(it)
        else:
            call_items.append(it)

    if not call_items or not align_items:
        return list(items)

    max_align = int(round(len(call_items) * (1.0 - call_share) / call_share))
    if len(align_items) > max_align:
        align_items = _stratified_sample_items(align_items, max_align, rng)
    else:
        max_call = int(round(len(align_items) * call_share / (1.0 - call_share)))
        if len(call_items) > max_call:
            call_items = _stratified_sample_items(call_items, max_call, rng)

    combined = call_items + align_items
    rng.shuffle(combined)
    return combined


def _compute_ratio_targets(
    avail: Dict[str, int],
    ratios: Dict[str, float],
    max_total: int = 0,
) -> Dict[str, int]:
    """Computes largest feasible per-bucket counts matching `ratios` without oversampling."""
    active = {k: ratios[k] for k in ratios if avail.get(k, 0) > 0 and ratios[k] > 0}
    if not active:
        return {k: 0 for k in ratios}
    r_sum = sum(active.values())
    norm_r = {k: v / r_sum for k, v in active.items()}
    # Largest total T such that T * norm_r[k] <= avail[k] for every active bucket
    cap_t = min(avail[k] / norm_r[k] for k in active)
    if max_total > 0:
        cap_t = min(cap_t, float(max_total))
    targets = {k: 0 for k in ratios}
    for k in active:
        targets[k] = min(avail[k], max(1, int(round(cap_t * norm_r[k]))))
    return targets


def _prompt_fingerprint(rec: Dict[str, Any], is_sft: bool) -> str:
    if is_sft:
        msgs = rec.get("messages") or []
        key_msgs = [m for m in msgs if m.get("role") != "assistant"]
        return _sha1_hex(json.dumps(key_msgs, sort_keys=True, ensure_ascii=False))
    return _sha1_hex(json.dumps(rec.get("prompt") or [], sort_keys=True, ensure_ascii=False))


def _split_by_group(
    records: Sequence[Dict[str, Any]],
    val_ratio: float,
    seed: int,
    is_sft: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic group-level train/val split with strict 0 group & 0 prompt fingerprint overlap."""
    by_group: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        gk = str((r.get("metadata") or {}).get("group_key") or _prompt_fingerprint(r, is_sft))
        by_group[gk].append(r)

    # Stratify groups by bucket so val preserves exact 30/25/45 mix
    groups_by_bucket: Dict[str, List[str]] = collections.defaultdict(list)
    for gk, grp in by_group.items():
        bkt = str((grp[0].get("metadata") or {}).get("bucket") or "other")
        groups_by_bucket[bkt].append(gk)

    rng = random.Random(seed)
    val_groups: Set[str] = set()
    for bkt in sorted(groups_by_bucket.keys()):
        gks = sorted(groups_by_bucket[bkt])
        rng.shuffle(gks)
        n_val = max(1, int(round(len(gks) * val_ratio))) if len(gks) >= 5 else (1 if len(gks) >= 2 else 0)
        val_groups.update(gks[:n_val])

    train_raw: List[Dict[str, Any]] = []
    val_raw: List[Dict[str, Any]] = []
    for gk, grp in by_group.items():
        if gk in val_groups:
            val_raw.extend(grp)
        else:
            train_raw.extend(grp)

    # Enforce 0 prompt fingerprint leakage between train and val
    val_fps = {_prompt_fingerprint(r, is_sft) for r in val_raw}
    train_clean = [r for r in train_raw if _prompt_fingerprint(r, is_sft) not in val_fps]
    rng.shuffle(train_clean)
    rng.shuffle(val_raw)
    return train_clean, val_raw


def _normalize_record_for_miles(rec: Dict[str, Any], is_sft: bool) -> Dict[str, Any]:
    """
    Ensures every assembled record (including records loaded from cached shards) conforms to
    upstream Miles `data.py` & `sft_rollout.py` + LFM2.5/Qwen3 chat-template contracts:
      - `tool_calls[].function.arguments` is always a dict mapping (not a JSON string).
      - RL records carry top-level `tools` when non-empty (consumed by `--tool-key tools`)
        and omit top-level `tools` when empty (so pure T3A prompts get `tools=None`).
      - SFT records carry `metadata["tools"] = tools or None`.
    """
    out = dict(rec)
    meta = dict(out.get("metadata") or {})
    tools = meta.get("tools")
    if isinstance(tools, list) and len(tools) > 0:
        meta["tools"] = tools
        if not is_sft:
            out["tools"] = tools
    else:
        meta["tools"] = None
        out.pop("tools", None)
    out["metadata"] = meta

    msg_key = "messages" if is_sft else "prompt"
    msgs = out.get(msg_key)
    if isinstance(msgs, list):
        fixed_msgs: List[Dict[str, Any]] = []
        for m in msgs:
            if not isinstance(m, dict):
                fixed_msgs.append(m)
                continue
            m2 = dict(m)
            tcs = m2.get("tool_calls")
            if isinstance(tcs, list):
                fixed_tcs: List[Dict[str, Any]] = []
                for tc in tcs:
                    if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                        tc2 = dict(tc)
                        fn2 = dict(tc["function"])
                        raw_a = fn2.get("arguments")
                        if isinstance(raw_a, str):
                            try:
                                parsed_a = json.loads(raw_a) if raw_a.strip() else {}
                                fn2["arguments"] = parsed_a if isinstance(parsed_a, dict) else {}
                            except Exception:
                                fn2["arguments"] = {}
                        elif not isinstance(raw_a, dict):
                            fn2["arguments"] = {}
                        tc2["function"] = fn2
                        fixed_tcs.append(tc2)
                    else:
                        fixed_tcs.append(tc)
                m2["tool_calls"] = fixed_tcs
            fixed_msgs.append(m2)
        out[msg_key] = fixed_msgs
    return out


def build_smoke_128(records: Sequence[Dict[str, Any]], *, is_sft: bool = False, seed: int = 2026) -> List[Dict[str, Any]]:
    """
    Constructs a stratified 128-row mini smoke set (~38 tool_call / ~32 multi_turn / ~58 android_t3a)
    covering every action type & alignment behavior for rapid 1xL4 Miles validation.
    """
    rng = random.Random(seed)
    msg_key = "messages" if is_sft else "prompt"
    target_by_bucket = {"tool_call": 38, "multi_turn": 32, "android_t3a": 58}
    by_bucket: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        bkt = str((r.get("metadata") or {}).get("bucket") or "other")
        by_bucket[bkt].append(r)

    smoke: List[Dict[str, Any]] = []
    seen_ids: Set[int] = set()
    for bkt, tgt in target_by_bucket.items():
        pool = by_bucket.get(bkt, [])
        if not pool:
            continue
        # For 1xL4 (24GB VRAM) smoke safety, prefer real T3A screens <= 28k chars (~6k tokens)
        if bkt == "android_t3a":
            compact = [r for r in pool if sum(len(str(m.get("content") or "")) for m in (r.get(msg_key) or [])) <= 28000]
            if len(compact) >= tgt:
                pool = compact
        by_sub: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for r in pool:
            sub = str((r.get("metadata") or {}).get("subtype") or "other")
            by_sub[sub].append(r)
        for sub in by_sub:
            rng.shuffle(by_sub[sub])

        picked: List[Dict[str, Any]] = []
        # Round-robin across subtypes to guarantee every subtype is represented
        subs = sorted(by_sub.keys())
        pos = {s: 0 for s in subs}
        while len(picked) < min(tgt, len(pool)):
            progressed = False
            for s in subs:
                if len(picked) >= min(tgt, len(pool)):
                    break
                if pos[s] < len(by_sub[s]):
                    picked.append(by_sub[s][pos[s]])
                    pos[s] += 1
                    progressed = True
            if not progressed:
                break
        for r in picked:
            if id(r) not in seen_ids:
                seen_ids.add(id(r))
                smoke.append(r)

    # Top up to 128 if any bucket had fewer than target rows
    if len(smoke) < min(128, len(records)):
        rem = [r for r in records if id(r) not in seen_ids]
        rng.shuffle(rem)
        smoke.extend(rem[: 128 - len(smoke)])

    rng.shuffle(smoke)
    return smoke[:128]


def build_rl_smoke_128(rl_train: Sequence[Dict[str, Any]], seed: int = 2026) -> List[Dict[str, Any]]:
    return build_smoke_128(rl_train, is_sft=False, seed=seed)


def assemble_miles_global_datasets(
    all_items: Sequence[Dict[str, Any]],
    out_dir: Path,
    *,
    ratios: Optional[Dict[str, float]] = None,
    val_ratio: float = 0.05,
    max_sft_total: int = 0,
    max_rl_total: int = 0,
    seed: int = 2026,
    leak_guard_stats: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Balances buckets to exact target ratios, performs group split, builds smoke-128, writes files & audit."""
    ratios = ratios or {"tool_call": 0.30, "multi_turn": 0.25, "android_t3a": 0.45}
    rng = random.Random(seed)

    # Global dedup by `dedup_key`
    unique_items: List[Dict[str, Any]] = []
    seen_dk: Set[str] = set()
    for it in all_items:
        dk = str(it.get("dedup_key") or "")
        if dk and dk in seen_dk:
            continue
        if dk:
            seen_dk.add(dk)
        unique_items.append(it)

    # Partition by bucket
    raw_by_bucket: Dict[str, List[Dict[str, Any]]] = {"tool_call": [], "multi_turn": [], "android_t3a": []}
    for it in unique_items:
        bkt = str(it.get("bucket") or "")
        if bkt in raw_by_bucket:
            raw_by_bucket[bkt].append(it)

    # Balance Bucket 1 internally (~65% call / ~35% abstain+clarify)
    raw_by_bucket["tool_call"] = _balance_bucket1_call_vs_align(raw_by_bucket["tool_call"], call_share=0.65, rng=rng)

    # Also enforce Bucket 3 internal composition: ~84% real actions / ~10% infeasible / ~6% summary
    b3_real = [x for x in raw_by_bucket["android_t3a"] if x["subtype"] not in ("t3a_infeasible", "t3a_summary")]
    b3_inf = [x for x in raw_by_bucket["android_t3a"] if x["subtype"] == "t3a_infeasible"]
    b3_sum = [x for x in raw_by_bucket["android_t3a"] if x["subtype"] == "t3a_summary"]
    if b3_real:
        max_inf = int(round(len(b3_real) * (0.10 / 0.84)))
        max_sum = int(round(len(b3_real) * (0.06 / 0.84)))
        b3_inf = _stratified_sample_items(b3_inf, max_inf, rng) if len(b3_inf) > max_inf else b3_inf
        b3_sum = _stratified_sample_items(b3_sum, max_sum, rng) if len(b3_sum) > max_sum else b3_sum
        raw_by_bucket["android_t3a"] = b3_real + b3_inf + b3_sum

    # --- 1. SFT Assembly (1 SFT row per item) ---
    sft_avail = {k: len(v) for k, v in raw_by_bucket.items()}
    sft_targets = _compute_ratio_targets(sft_avail, ratios, max_total=max_sft_total)
    sft_all_records: List[Dict[str, Any]] = []
    for bkt in ("tool_call", "multi_turn", "android_t3a"):
        sampled_items = _stratified_sample_items(raw_by_bucket[bkt], sft_targets[bkt], rng)
        for it in sampled_items:
            if it.get("sft"):
                sft_all_records.append(_normalize_record_for_miles(it["sft"], is_sft=True))

    sft_train, sft_val = _split_by_group(sft_all_records, val_ratio=val_ratio, seed=seed, is_sft=True)
    sft_smoke_128 = build_smoke_128(sft_train, is_sft=True, seed=seed + 3)

    # --- 2. RL Assembly (expanded decision turns per item) ---
    rl_pool_by_bucket: Dict[str, List[Dict[str, Any]]] = {"tool_call": [], "multi_turn": [], "android_t3a": []}
    for bkt in ("tool_call", "multi_turn", "android_t3a"):
        for it in raw_by_bucket[bkt]:
            for r in (it.get("rl") or []):
                rl_pool_by_bucket[bkt].append(r)

    # Re-balance Bucket 1 RL call vs align (~65/35)
    b1_rl_call = [r for r in rl_pool_by_bucket["tool_call"] if r["label"].get("expected_behavior") == "call"]
    b1_rl_align = [r for r in rl_pool_by_bucket["tool_call"] if r["label"].get("expected_behavior") != "call"]
    if b1_rl_call and b1_rl_align:
        max_al = int(round(len(b1_rl_call) * 0.35 / 0.65))
        if len(b1_rl_align) > max_al:
            rng.shuffle(b1_rl_align)
            b1_rl_align = b1_rl_align[:max_al]
        rl_pool_by_bucket["tool_call"] = b1_rl_call + b1_rl_align

    rl_avail = {k: len(v) for k, v in rl_pool_by_bucket.items()}
    rl_targets = _compute_ratio_targets(rl_avail, ratios, max_total=max_rl_total)
    rl_all_records: List[Dict[str, Any]] = []
    for bkt in ("tool_call", "multi_turn", "android_t3a"):
        pool_items = [{"subtype": (r.get("metadata") or {}).get("subtype", "other"), "rec": r} for r in rl_pool_by_bucket[bkt]]
        sampled = _stratified_sample_items(pool_items, rl_targets[bkt], rng)
        rl_all_records.extend(_normalize_record_for_miles(x["rec"], is_sft=False) for x in sampled)

    rl_train, rl_val = _split_by_group(rl_all_records, val_ratio=val_ratio, seed=seed + 1, is_sft=False)
    rl_smoke_128 = build_rl_smoke_128(rl_train, seed=seed + 2)

    # Write final JSONL outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_jsonl(out_dir / "sft_train.jsonl", sft_train)
    _atomic_write_jsonl(out_dir / "sft_val.jsonl", sft_val)
    _atomic_write_jsonl(out_dir / "sft_smoke_128.jsonl", sft_smoke_128)
    _atomic_write_jsonl(out_dir / "rl_train.jsonl", rl_train)
    _atomic_write_jsonl(out_dir / "rl_val.jsonl", rl_val)
    _atomic_write_jsonl(out_dir / "rl_smoke_128.jsonl", rl_smoke_128)

    # Audit checks
    sft_train_fps = {_prompt_fingerprint(r, True) for r in sft_train}
    sft_val_fps = {_prompt_fingerprint(r, True) for r in sft_val}
    rl_train_fps = {_prompt_fingerprint(r, False) for r in rl_train}
    rl_val_fps = {_prompt_fingerprint(r, False) for r in rl_val}

    def _dist(recs: Sequence[Dict[str, Any]], key: str) -> Dict[str, int]:
        return dict(collections.Counter(str((r.get("metadata") or {}).get(key) or "unknown") for r in recs))

    def _pcts(counts: Dict[str, int]) -> Dict[str, float]:
        tot = sum(counts.values()) or 1
        return {k: round(100.0 * v / tot, 2) for k, v in sorted(counts.items())}

    sft_bkt_counts = _dist(sft_train, "bucket")
    rl_bkt_counts = _dist(rl_train, "bucket")
    smoke_bkt_counts = _dist(rl_smoke_128, "bucket")

    audit = {
        "counts": {
            "raw_unique_items_by_bucket": sft_avail,
            "raw_rl_pool_by_bucket": rl_avail,
            "sft_train": len(sft_train),
            "sft_val": len(sft_val),
            "sft_smoke_128": len(sft_smoke_128),
            "rl_train": len(rl_train),
            "rl_val": len(rl_val),
            "rl_smoke_128": len(rl_smoke_128),
        },
        "sft_train_bucket_counts": sft_bkt_counts,
        "sft_train_bucket_pct": _pcts(sft_bkt_counts),
        "sft_train_sources": _dist(sft_train, "source"),
        "sft_train_subtypes": _dist(sft_train, "subtype"),
        "rl_train_bucket_counts": rl_bkt_counts,
        "rl_train_bucket_pct": _pcts(rl_bkt_counts),
        "rl_train_sources": _dist(rl_train, "source"),
        "rl_train_subtypes": _dist(rl_train, "subtype"),
        "rl_smoke_128_bucket_counts": smoke_bkt_counts,
        "rl_smoke_128_bucket_pct": _pcts(smoke_bkt_counts),
        "rl_smoke_128_subtypes": _dist(rl_smoke_128, "subtype"),
        "audit_gates": {
            "sft_train_val_prompt_overlap": len(sft_train_fps & sft_val_fps),
            "rl_train_val_prompt_overlap": len(rl_train_fps & rl_val_fps),
            "leak_guard_index": leak_guard_stats or {},
        },
    }
    (out_dir / "stats_and_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return audit


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build pure open-source multi-task Miles dataset (miles_global_v1).")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--ac-shards", type=str, default="0-19", help='AndroidControl shards: "0-19", "0,1", or "none"')
    ap.add_argument("--ac-workers", type=int, default=5, help="Concurrent GCS workers for AndroidControl shards")
    ap.add_argument("--ac-max-episodes-per-shard", type=int, default=0, help="Debug cap per shard (0=full)")
    ap.add_argument("--skip-toolace", action="store_true")
    ap.add_argument("--skip-when2call", action="store_true")
    ap.add_argument("--skip-apigen-mt", action="store_true")
    ap.add_argument("--include-xlam", action="store_true", help="Include Salesforce/xlam-function-calling-60k if HF_TOKEN set")
    ap.add_argument("--xlam-max-rows", type=int, default=12000)
    ap.add_argument("--ratio-tool", type=float, default=0.30)
    ap.add_argument("--ratio-mt", type=float, default=0.25)
    ap.add_argument("--ratio-t3a", type=float, default=0.45)
    ap.add_argument("--max-sft-total", type=int, default=0)
    ap.add_argument("--max-rl-total", type=int, default=0)
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--force", action="store_true", help="Force re-fetch ignoring cached shards")
    args = ap.parse_args(argv)

    shard_dir = args.out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    guards = load_global_leak_guards()
    print(f"[guards] loaded anti-leakage index: {guards.stats()}", flush=True)

    all_items: List[Dict[str, Any]] = []

    if not args.skip_toolace:
        all_items.extend(fetch_and_clean_toolace(shard_dir / "toolace.jsonl", guards, force=args.force))

    if not args.skip_when2call:
        all_items.extend(fetch_and_clean_when2call(shard_dir / "when2call.jsonl", guards, force=args.force))

    if args.include_xlam:
        all_items.extend(fetch_and_clean_xlam(shard_dir / "xlam.jsonl", guards, max_rows=args.xlam_max_rows, force=args.force))

    if not args.skip_apigen_mt:
        all_items.extend(fetch_and_clean_apigen_mt(shard_dir / "apigen_mt.jsonl", guards, force=args.force))

    ac_ids = parse_shard_spec(args.ac_shards)
    if ac_ids:
        print(f"[ac_t3a] streaming {len(ac_ids)} shards ({ac_ids[0]:02d}..{ac_ids[-1]:02d}) with {args.ac_workers} workers ...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.ac_workers)) as pool:
            futs = {
                pool.submit(
                    fetch_android_control_t3a_shard,
                    sid,
                    shard_dir,
                    max_episodes=args.ac_max_episodes_per_shard,
                    force=args.force,
                ): sid
                for sid in ac_ids
            }
            for fut in concurrent.futures.as_completed(futs):
                sid = futs[fut]
                p = fut.result()
                shard_rows = _read_jsonl(p)
                all_items.extend(shard_rows)
                print(f"[ac_t3a] loaded shard {sid:02d}: {len(shard_rows)} items", flush=True)

    ratios = {
        "tool_call": args.ratio_tool,
        "multi_turn": args.ratio_mt,
        "android_t3a": args.ratio_t3a,
    }
    audit = assemble_miles_global_datasets(
        all_items,
        args.out_dir,
        ratios=ratios,
        val_ratio=args.val_ratio,
        max_sft_total=args.max_sft_total,
        max_rl_total=args.max_rl_total,
        seed=args.seed,
        leak_guard_stats=guards.stats(),
    )
    elapsed = time.time() - t0
    print(f"\n[done] elapsed={elapsed:.1f}s out_dir={args.out_dir}", flush=True)
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
