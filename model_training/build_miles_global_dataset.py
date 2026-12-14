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
import ast
import collections
import concurrent.futures
import gzip
import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import requests as _requests
    from requests.adapters import HTTPAdapter as _HTTPAdapter
except Exception:
    _requests = None
    _HTTPAdapter = None

try:
    import pyarrow.parquet as _pq
except Exception:
    _pq = None

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from build_commander_dataset import _iter_ac_records, _parse_proto  # noqa: E402
from commander_protocol import (  # noqa: E402
    COMMANDER_XML_SYSTEM_PROMPT,
    build_commander_xml_user_prompt,
    format_commander_json,
)
from miles_reward import (  # noqa: E402
    extract_xml_metadata,
    is_forbidden_commit_text,
    parse_python_tool_calls,
    score_miles_sample,
)
from pruner_grouped_xml import RUNTIME_MAX_ITEMS, prune_tree_grouped_xml  # noqa: E402
from raw_ui_ir import (  # noqa: E402
    T3A_GXML_UI_FORMAT,
    RawUiSnapshot,
    ac_forest_to_raw_tree,
    compute_pruner_hash,
    dict_to_raw_xml_node,
    est_tok,
    find_input_element_id as gxml_find_input_id,
    get_gxml_schema_version,
    get_prompt_hash,
    infer_act_short_from_pkg,
    iter_snapshots_gz,
    match_point_to_grouped_element as gxml_match_point,
    raw_xml_node_to_dict,
    render_snapshot_to_t3a_gxml,
    render_snapshot_to_v1compat,
    write_snapshots_gz,
)
from t3a_formatter import (  # noqa: E402
    _ABSENT_TARGET_SPECS,
    _UNINSTALLED_APP_GOAL_TEMPLATES,
    _UNINSTALLED_FAKE_APPS,
    UIElement,
    build_t3a_action_prompt,
    build_t3a_summary_prompt,
    decode_ac_forest_to_t3a_elements,
    extract_gxml_v2_valid_indices,
    extract_ui_elements_description_from_t3a_prompt,
    find_t3a_input_index,
    format_gxml_v2_for_t3a,
    format_t3a_ui_elements_list,
    get_t3a_prompt_hash,
    match_point_to_t3a_index,
    mine_t3a_geometric_alts,
    synthesize_t3a_infeasible_from_ui_desc,
    synthesize_t3a_infeasible_sample,
    t3a_screen_fingerprint,
    ui_element_short_label,
)

DEFAULT_OUT_DIR_V2 = HERE / "data" / "miles_global_v2"
DEFAULT_OUT_DIR_V3 = HERE / "data" / "miles_global_v3"
DEFAULT_OUT_DIR = DEFAULT_OUT_DIR_V3
DEFAULT_RAW_IR_DIR = HERE / "data" / "raw_ui_ir" / "android_control"
HELDOUT_PKGS_FILE = REPO / "bench" / "eval_80" / "heldout_pkgs.json"
BFCL_DATA_DIR = REPO / "bench" / "global_eval" / "data" / "bfcl_v4"
TAU2_DOMAINS_DIR = REPO / "bench" / "global_eval" / "vendor" / "tau2-bench" / "data" / "tau2" / "domains"

TOOLACE_URL = "https://huggingface.co/datasets/Team-ACE/ToolACE/resolve/main/data.json"
WHEN2CALL_SFT_URL = "https://huggingface.co/datasets/nvidia/When2Call/resolve/main/train/when2call_train_sft.jsonl"
WHEN2CALL_PREF_URL = "https://huggingface.co/datasets/nvidia/When2Call/resolve/main/train/when2call_train_pref.jsonl"
APIGEN_MT_URL = "https://huggingface.co/datasets/Salesforce/APIGen-MT-5k/resolve/main/apigen-mt_5k.json"
XLAM_URL = "https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k/resolve/main/xlam_function_calling_60k.json"
TOUCAN_PARQUET_URLS: Tuple[Tuple[str, str], ...] = (
    ("sft_0", "https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M/resolve/main/SFT/train-00000-of-00003.parquet"),
    ("sft_2", "https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M/resolve/main/SFT/train-00002-of-00003.parquet"),
)
TOUCAN_ROWS_API_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=Agent-Ark/Toucan-1.5M&config=SFT&split=train&offset={offset}&length={length}"
)
AC_URL_TEMPLATE = "https://storage.googleapis.com/gresearch/android_control/android_control-{shard:05d}-of-00020"
STALE_T3A_WAIT_MARKER = 'Action selected: {"action_type": "wait"}'
APIGEN_MT_MAX_SERIALIZED_CHARS = 32000
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_SUMMARY_BEFORE_MARKER = "Here is the description for the before screenshot:\n"
_SUMMARY_AFTER_MARKER = "\nHere is the description for the after screenshot:\n"
_SUMMARY_ACTION_MARKER = "\nThis is the action you picked: "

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

    any_of_enum: Optional[List[Any]] = None
    if raw_t is None and isinstance(schema.get("anyOf"), list):
        branches = [b for b in schema["anyOf"] if isinstance(b, dict) and str(b.get("type") or "").lower() not in ("null", "none")]
        if branches:
            raw_t = branches[0].get("type")
            consts = [b["const"] for b in branches if "const" in b]
            if len(consts) == len(branches) and consts:
                any_of_enum = consts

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
    elif any_of_enum:
        out["enum"] = any_of_enum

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
    return "direct"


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
    dpo_records: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    item: Dict[str, Any] = {
        "bucket": bucket,
        "source": source,
        "subtype": subtype,
        "group_key": group_key,
        "dedup_key": dedup_key,
        "sft": sft_record,
        "rl": rl_records,
    }
    if dpo_records:
        item["dpo"] = list(dpo_records)
    return item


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


def _parse_when2call_toolcall_content(
    content: str,
    name_map: Dict[str, str],
    valid_names: Set[str],
    *,
    allow_unknown: bool = False,
) -> Optional[List[Dict[str, Any]]]:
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
        if not rname:
            return None
        mapped = name_map.get(rname)
        if mapped is None:
            cand = _VALID_FN_CHAR_RE.sub("_", rname)
            cand = re.sub(r"_+", "_", cand).strip("_")
            if cand in valid_names:
                mapped = cand
        if mapped is None or mapped not in valid_names:
            if not allow_unknown:
                return None
            mapped = sanitize_fn_name(rname, {})
        raw_args = it.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                return None
        if raw_args is None:
            raw_args = {}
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
    full_text = "\n".join(str(m.get("content") or "") for m in full_raw_msgs)
    if not user_texts or guards.is_bfcl_leak(user_texts) or guards.is_tau2_leak(full_text, user_texts):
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
        chosen_msg: Dict[str, Any] = {"role": "assistant", "content": "", "tool_calls": oai_calls}
        messages.append(chosen_msg)
        beh = "call"
        subtype = "when2call_parallel" if len(parsed_calls) >= 2 else "when2call_call"
        asst_txt = ""
    else:
        if "<toolcall>" in last_content.lower():
            return None  # Malformed or hallucinated tool call
        chosen_msg = {"role": "assistant", "content": last_content}
        messages.append(chosen_msg)
        beh = _classify_non_call_behavior(last_content, tools, is_policy_mt=False)
        subtype = f"when2call_{beh}"
        asst_txt = last_content
        parsed_calls = []

    # Prompt-level group_key ensures identical prompts across pref/sft/DPO stay on the same split side
    prompt_sig = _sha1_hex(_norm_leak_text(user_texts[-1]) + "|" + ",".join(sorted(valid_names)))[:12]
    group_key = f"w2c_{prompt_sig}"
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

    # Preserve preference pair (chosen, rejected) for DPO when `rejected_response` is present
    dpo_recs: List[Dict[str, Any]] = []
    if is_pref:
        rejected = row.get("rejected_response")
        if isinstance(rejected, dict) and rejected.get("role") == "assistant":
            rej_content = str(rejected.get("content") or "").strip()
            if rej_content:
                rej_msg: Optional[Dict[str, Any]] = None
                rej_beh = "direct"
                if "<toolcall>" in rej_content.lower():
                    rej_calls = _parse_when2call_toolcall_content(
                        rej_content, name_map, valid_names, allow_unknown=True
                    )
                    if rej_calls:
                        oai_rej, _ = _openai_tool_calls_list(rej_calls, 1)
                        rej_msg = {"role": "assistant", "content": "", "tool_calls": oai_rej}
                        rej_beh = "call"
                else:
                    rej_msg = {"role": "assistant", "content": rej_content}
                    rej_beh = _classify_non_call_behavior(rej_content, tools, is_policy_mt=False)

                if rej_msg is not None and rej_msg != chosen_msg:
                    dpo_rec: Dict[str, Any] = {
                        "prompt": prompt_snapshot,
                        "chosen": [chosen_msg],
                        "rejected": [rej_msg],
                        "metadata": {
                            "tools": tools if tools else None,
                            "task_type": "tool_call",
                            "bucket": "tool_call",
                            "source": "when2call",
                            "subtype": f"when2call_dpo_{beh}_vs_{rej_beh}",
                            "chosen_behavior": beh,
                            "rejected_behavior": rej_beh,
                            "group_key": group_key,
                        },
                    }
                    if tools:
                        dpo_rec["tools"] = tools
                    dpo_recs.append(dpo_rec)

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
    tools_canon = json.dumps(tools or [], sort_keys=True, ensure_ascii=False)
    dedup_key = _sha1_hex("w2c|" + _norm_leak_text(user_texts[-1]) + "|" + tools_canon)
    return _pack_shard_item(
        bucket="tool_call",
        source="when2call",
        subtype=subtype,
        group_key=group_key,
        sft_record=sft_rec,
        rl_records=[rl_rec],
        dedup_key=dedup_key,
        dpo_records=dpo_recs,
    )


def fetch_and_clean_when2call(shard_path: Path, guards: GlobalLeakGuards, force: bool = False) -> List[Dict[str, Any]]:
    if shard_path.is_file() and not force:
        rows = _read_jsonl(shard_path)
        dpo_cnt = sum(len(x.get("dpo") or []) for x in rows)
        if dpo_cnt > 0:
            print(f"[when2call] loaded cached {len(rows)} rows ({dpo_cnt} dpo pairs) from {shard_path.name}", flush=True)
            return rows
        print(f"[when2call] cached {shard_path.name} has 0 dpo pairs; re-fetching fresh ...", flush=True)

    print("[when2call] downloading nvidia/When2Call pref + sft ...", flush=True)
    pref_bytes = _http_get_bytes(WHEN2CALL_PREF_URL, timeout=180)
    sft_bytes = _http_get_bytes(WHEN2CALL_SFT_URL, timeout=180)

    cleaned: List[Dict[str, Any]] = []
    by_dk: Dict[str, Dict[str, Any]] = {}
    seen_dpo: Set[str] = set()
    leaks = 0

    def _dpo_sig(d: Dict[str, Any]) -> str:
        return _sha1_hex(
            json.dumps(
                {"p": d.get("prompt"), "c": d.get("chosen"), "r": d.get("rejected")},
                sort_keys=True,
                ensure_ascii=False,
            )
        )

    # Process `pref` first (contains tool-call + abstain/clarify + DPO preference pairs)
    pref_lines = [ln for ln in pref_bytes.decode("utf-8").splitlines() if ln.strip()]
    for i, ln in enumerate(pref_lines):
        row = json.loads(ln)
        item = convert_when2call_row(row, f"pref_{i}", guards, is_pref=True)
        if item is None:
            ut = [str(m.get("content") or "") for m in (row.get("messages") or []) if m.get("role") == "user"]
            if ut and (guards.is_bfcl_leak(ut) or guards.is_tau2_leak("\n".join(ut), ut)):
                leaks += 1
            continue
        dk = item["dedup_key"]
        if dk in by_dk:
            # Merge any additional non-contradictory unique DPO contrast pairs onto existing `pref` item without duplicating SFT/RL
            existing = by_dk[dk]
            existing_chosen = (existing.get("dpo") or [{}])[0].get("chosen") if existing.get("dpo") else None
            for drec in (item.get("dpo") or []):
                if existing_chosen is not None and drec.get("chosen") != existing_chosen:
                    continue
                sig = _dpo_sig(drec)
                if sig not in seen_dpo:
                    seen_dpo.add(sig)
                    existing.setdefault("dpo", []).append(drec)
            continue
        kept_dpo: List[Dict[str, Any]] = []
        for drec in (item.get("dpo") or []):
            sig = _dpo_sig(drec)
            if sig not in seen_dpo:
                seen_dpo.add(sig)
                kept_dpo.append(drec)
        if kept_dpo:
            item["dpo"] = kept_dpo
        else:
            item.pop("dpo", None)
        by_dk[dk] = item
        cleaned.append(item)

    # Process `sft` (abstain/clarify)
    sft_lines = [ln for ln in sft_bytes.decode("utf-8").splitlines() if ln.strip()]
    for i, ln in enumerate(sft_lines):
        row = json.loads(ln)
        item = convert_when2call_row(row, f"sft_{i}", guards, is_pref=False)
        if item is None:
            ut = [str(m.get("content") or "") for m in (row.get("messages") or []) if m.get("role") == "user"]
            if ut and (guards.is_bfcl_leak(ut) or guards.is_tau2_leak("\n".join(ut), ut)):
                leaks += 1
            continue
        dk = item["dedup_key"]
        if dk in by_dk:
            continue
        by_dk[dk] = item
        cleaned.append(item)

    _atomic_write_jsonl(shard_path, cleaned)
    sub_counts = collections.Counter(x["subtype"] for x in cleaned)
    dpo_total = sum(len(x.get("dpo") or []) for x in cleaned)
    print(
        f"[when2call] pref={len(pref_lines)} sft={len(sft_lines)} cleaned={len(cleaned)} "
        f"dpo_pairs={dpo_total} leaks_blocked={leaks} subtypes={dict(sub_counts)}",
        flush=True,
    )
    return cleaned


# ---------------------------------------------------------------------------
# Pool 2b: Agent-Ark/Toucan-1.5M (Real MCP Parallel + Multi-Turn + Error Recovery)
# ---------------------------------------------------------------------------

_TOOL_ERROR_CUES: Tuple[str, ...] = (
    '"error"',
    '"iserror": true',
    '"is_error": true',
    '"success": false',
    "error:",
    "traceback (most recent call last)",
    "http error",
    "status code: 4",
    "status code: 5",
    "404 not found",
    "400 bad request",
    "500 internal server error",
    "failed to ",
    "invalid parameter",
    "missing required",
    "validation error",
    "timed out",
    "timeout",
)


def _is_tool_error_observation(content: str) -> bool:
    low = (content or "").strip().lower()
    if not low:
        return False
    if low.startswith(("error", "exception", "failed")):
        return True
    return any(cue in low for cue in _TOOL_ERROR_CUES)


def _parse_json_or_literal(val: Any) -> Any:
    if not isinstance(val, str):
        return val
    s = val.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        pass
    try:
        return ast.literal_eval(s)
    except Exception:
        return None


def _parse_toucan_call_payload(
    raw_val: Any,
    name_map: Dict[str, str],
    valid_names: Set[str],
) -> Optional[Dict[str, Any]]:
    obj = _parse_json_or_literal(raw_val) if isinstance(raw_val, str) else raw_val
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("function"), dict):
        obj = obj["function"]
    rname = str(obj.get("name") or "").strip()
    if not rname:
        return None
    mapped = name_map.get(rname)
    if mapped is None:
        cand = _VALID_FN_CHAR_RE.sub("_", rname)
        cand = re.sub(r"_+", "_", cand).strip("_")
        if cand in valid_names:
            mapped = cand
    if mapped is None or mapped not in valid_names:
        return None
    raw_args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(raw_args, str):
        parsed_args = _parse_json_or_literal(raw_args) if raw_args.strip() else {}
        if not isinstance(parsed_args, dict):
            return None
        raw_args = parsed_args
    elif raw_args is None:
        raw_args = {}
    if not isinstance(raw_args, dict):
        return None
    return {"name": mapped, "arguments": raw_args}


def convert_toucan_row(
    row: Dict[str, Any],
    row_id: str,
    guards: GlobalLeakGuards,
) -> Optional[Dict[str, Any]]:
    """
    Converts one `Agent-Ark/Toucan-1.5M` MCP trajectory row (supporting both `SFT` schema
    `tools` + `role="tool_call"`/`"tool_response"` and `Kimi-K2`/`Qwen3` schema
    `available_tools` + `function_call`/`tool_calls` + `role="function"`/`"tool"`).
    """
    subset_name = str(row.get("subset_name") or "").strip().lower()
    if subset_name == "irrelevant":
        return None

    raw_tools = row.get("tools")
    if raw_tools is None:
        raw_tools = row.get("available_tools")
    if isinstance(raw_tools, str):
        raw_tools = _parse_json_or_literal(raw_tools)
    if not isinstance(raw_tools, list) or not raw_tools:
        return None
    tools, name_map = sanitize_openai_tools(raw_tools)
    valid_names = set(name_map.values())
    if not tools or not valid_names:
        return None

    raw_msgs = row.get("messages")
    if isinstance(raw_msgs, str):
        raw_msgs = _parse_json_or_literal(raw_msgs)
    if not isinstance(raw_msgs, list) or len(raw_msgs) < 3:
        return None

    user_texts = [
        str(m.get("content") or "").strip()
        for m in raw_msgs
        if isinstance(m, dict) and str(m.get("role") or "").strip().lower() == "user"
    ]
    user_texts = [u for u in user_texts if u]
    if not user_texts:
        return None
    if user_texts[0].startswith("<!--") or is_dangerous_goal(user_texts[0]):
        return None

    full_text = "\n".join(str(m.get("content") or "") for m in raw_msgs if isinstance(m, dict))
    if guards.is_bfcl_leak(user_texts) or guards.is_tau2_leak(full_text, user_texts):
        return None

    messages: List[Dict[str, Any]] = [{"role": "system", "content": GENERIC_TOOL_SYSTEM_PROMPT}]
    rl_candidates: List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]], bool]] = []

    call_id_counter = 1
    pending_calls: List[Tuple[str, str]] = []
    tool_rounds = 0
    user_turns = 0
    max_parallel = 0
    prev_round_had_error = False
    has_error_recovery = False

    def _is_call_msg(m: Any) -> bool:
        if not isinstance(m, dict):
            return False
        r = str(m.get("role") or "").strip().lower()
        if r == "tool_call":
            return True
        if r == "assistant" and (m.get("function_call") is not None or bool(m.get("tool_calls"))):
            return True
        return False

    n_raw = len(raw_msgs)
    i = 0
    while i < n_raw:
        m = raw_msgs[i]
        if not isinstance(m, dict):
            i += 1
            continue
        role_raw = str(m.get("role") or "").strip().lower()

        if role_raw == "system":
            i += 1
            continue

        if role_raw == "user":
            if pending_calls:
                return None
            txt = str(m.get("content") or "").strip()
            if txt:
                user_turns += 1
                messages.append({"role": "user", "content": txt})
                prev_round_had_error = False
            i += 1
            continue

        if _is_call_msg(m):
            if pending_calls or len(messages) < 2 or messages[-1]["role"] not in ("user", "tool"):
                return None
            batch_calls: List[Dict[str, Any]] = []
            while i < n_raw and _is_call_msg(raw_msgs[i]):
                cm = raw_msgs[i]
                cr = str(cm.get("role") or "").strip().lower()
                if cr == "tool_call":
                    parsed = _parse_toucan_call_payload(cm.get("content"), name_map, valid_names)
                    if parsed is None:
                        return None
                    batch_calls.append(parsed)
                else:
                    if cm.get("function_call") is not None:
                        parsed = _parse_toucan_call_payload(cm.get("function_call"), name_map, valid_names)
                        if parsed is None:
                            return None
                        batch_calls.append(parsed)
                    if isinstance(cm.get("tool_calls"), list):
                        for tc_raw in cm["tool_calls"]:
                            parsed = _parse_toucan_call_payload(tc_raw, name_map, valid_names)
                            if parsed is None:
                                return None
                            batch_calls.append(parsed)
                i += 1

            if not batch_calls:
                return None

            tool_rounds += 1
            max_parallel = max(max_parallel, len(batch_calls))
            is_recovery_turn = prev_round_had_error
            if is_recovery_turn:
                has_error_recovery = True
            prev_round_had_error = False

            rl_candidates.append((list(messages), batch_calls, is_recovery_turn))
            oai_calls, call_id_counter = _openai_tool_calls_list(batch_calls, call_id_counter)
            pending_calls.extend((tc["id"], tc["function"]["name"]) for tc in oai_calls)
            messages.append({"role": "assistant", "content": "", "tool_calls": oai_calls})
            continue

        if role_raw in ("tool_response", "tool", "function"):
            if not pending_calls:
                return None
            cid, api_name = pending_calls.pop(0)
            raw_obs = m.get("content")
            if isinstance(raw_obs, (dict, list)):
                obs_str = json.dumps(raw_obs, ensure_ascii=False)
            else:
                obs_str = str(raw_obs if raw_obs is not None else "")
            if _is_tool_error_observation(obs_str):
                prev_round_had_error = True
            if len(obs_str) > 4000:
                obs_str = obs_str[:4000] + "... [truncated]"
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": api_name,
                    "content": obs_str,
                }
            )
            i += 1
            continue

        if role_raw == "assistant":
            # If immediately followed by a tool_call message, merge/drop chatty planning preamble
            # so tool_calls directly follow `user`/`tool` (matching BFCL/ToolACE/APIGen-MT parity
            # and preventing plan-leakage into RL prompts).
            if i + 1 < n_raw and _is_call_msg(raw_msgs[i + 1]):
                i += 1
                continue
            if pending_calls:
                return None
            txt = str(m.get("content") or "").strip()
            if txt:
                if len(txt) > 6000:
                    txt = txt[:6000] + "... [truncated]"
                messages.append({"role": "assistant", "content": txt})
            i += 1
            continue

        i += 1

    if pending_calls or tool_rounds == 0 or len(messages) < 4 or messages[-1]["role"] != "assistant":
        return None
    if not rl_candidates:
        return None

    # Keep serialized context well within 8k-16k training window
    total_chars = len(json.dumps(messages, ensure_ascii=False)) + len(json.dumps(tools, ensure_ascii=False))
    if total_chars > 28000:
        return None

    is_multi_turn = (tool_rounds >= 2) or (user_turns >= 2)
    bucket = "multi_turn" if is_multi_turn else "tool_call"
    if is_multi_turn:
        if has_error_recovery:
            subtype = "toucan_mt_error_recovery"
        elif max_parallel >= 2:
            subtype = "toucan_mt_parallel"
        else:
            subtype = "toucan_mt"
    else:
        subtype = "toucan_parallel" if max_parallel >= 2 else "toucan_single"

    group_key = f"toucan_{row_id}"

    # Select up to 3 high-value RL decision turns: prioritize parallel calls + error-recovery turns
    selected_idx: List[int] = []
    for idx_c, (_, tcs, is_rec) in enumerate(rl_candidates):
        if len(tcs) >= 2 and idx_c not in selected_idx:
            selected_idx.append(idx_c)
            if len(selected_idx) >= 2:
                break
    for idx_c, (_, _, is_rec) in enumerate(rl_candidates):
        if is_rec and idx_c not in selected_idx and len(selected_idx) < 3:
            selected_idx.append(idx_c)
    for idx_c in (0, len(rl_candidates) - 1):
        if idx_c not in selected_idx and len(selected_idx) < (3 if is_multi_turn else 1):
            selected_idx.append(idx_c)
    selected_idx.sort()

    rl_recs: List[Dict[str, Any]] = []
    for idx_c in selected_idx:
        prompt_snap, tcs, is_rec = rl_candidates[idx_c]
        if len(tcs) >= 2:
            rl_sub = "toucan_parallel_call"
        elif is_rec:
            rl_sub = "toucan_error_recovery_call"
        elif is_multi_turn:
            rl_sub = "toucan_mt_call"
        else:
            rl_sub = "toucan_single_call"
        rec = _make_rl_tool_record(
            prompt_messages=prompt_snap,
            expected_behavior="call",
            tool_calls=tcs,
            assistant_text="",
            tools=tools,
            bucket=bucket,
            source="toucan",
            subtype=rl_sub,
            group_key=group_key,
        )
        if rec is not None:
            rl_recs.append(rec)

    if not rl_recs:
        return None

    sft_rec = {
        "messages": messages,
        "metadata": {
            "tools": tools,
            "task_type": "tool_call",
            "bucket": bucket,
            "source": "toucan",
            "subtype": subtype,
            "group_key": group_key,
            "has_error_recovery": has_error_recovery,
            "max_parallel": max_parallel,
            "tool_rounds": tool_rounds,
        },
    }
    dedup_key = _sha1_hex("toucan|" + _norm_leak_text(user_texts[0]) + "|" + ",".join(sorted(valid_names)))
    return _pack_shard_item(
        bucket=bucket,
        source="toucan",
        subtype=subtype,
        group_key=group_key,
        sft_record=sft_rec,
        rl_records=rl_recs,
        dedup_key=dedup_key,
    )


def _iter_toucan_raw_rows(max_scan_per_shard: int = 35000) -> Iterable[Tuple[str, Dict[str, Any]]]:
    """
    Streams rows from public `Agent-Ark/Toucan-1.5M` (`SFT` Parquet shards via `pyarrow` when
    available, or falls back to HuggingFace Datasets Server REST API with zero extra deps).
    """
    if _pq is not None:
        for tag, url in TOUCAN_PARQUET_URLS:
            print(f"[toucan] downloading {tag} parquet ({url.rsplit('/', 1)[-1]}) ...", flush=True)
            raw_bytes = _http_get_bytes(url, timeout=300)
            pf = _pq.ParquetFile(io.BytesIO(raw_bytes))
            cols = [c for c in ("uuid", "subset_name", "question", "tools", "available_tools", "messages") if c in pf.schema.names]
            yielded = 0
            for batch in pf.iter_batches(batch_size=1024, columns=cols):
                for row in batch.to_pylist():
                    rid = str(row.get("uuid") or f"{tag}_{yielded}")[:24]
                    yield rid, row
                    yielded += 1
                    if max_scan_per_shard > 0 and yielded >= max_scan_per_shard:
                        break
                if max_scan_per_shard > 0 and yielded >= max_scan_per_shard:
                    break
        return

    # Pure-Python REST fallback via HuggingFace datasets-server (samples both single-turn & multi-turn ranges)
    print("[toucan] pyarrow not installed; streaming via HuggingFace datasets-server REST API ...", flush=True)
    ranges = [
        (0, 8000),       # single-turn-original (high parallel + error recovery)
        (90000, 118000), # multi-turn (multi-round + parallel + error recovery)
    ]
    for start_off, end_off in ranges:
        for off in range(start_off, end_off, 100):
            url = TOUCAN_ROWS_API_URL.format(offset=off, length=100)
            try:
                data = json.loads(_http_get_bytes(url, timeout=60).decode("utf-8"))
            except Exception as e:
                print(f"[toucan] REST stop at offset={off}: {e}", flush=True)
                break
            rows = data.get("rows") or []
            if not rows:
                break
            for ent in rows:
                r = ent.get("row")
                if isinstance(r, dict):
                    rid = str(r.get("uuid") or f"rest_{ent.get('row_idx', off)}")[:24]
                    yield rid, r


def fetch_and_clean_toucan(
    shard_path: Path,
    guards: GlobalLeakGuards,
    max_rows: int = 10000,
    force: bool = False,
) -> List[Dict[str, Any]]:
    if shard_path.is_file() and not force:
        rows = _read_jsonl(shard_path)
        print(f"[toucan] loaded cached {len(rows)} rows from {shard_path.name}", flush=True)
        return rows

    target_b1_total = max(1, int(round(max_rows * 0.45)))
    target_b1_par = int(round(target_b1_total * 0.90))
    target_b1_single = max(0, target_b1_total - target_b1_par)

    target_b2_total = max(1, max_rows - target_b1_total)
    target_b2_err = int(round(target_b2_total * 0.30))
    target_b2_par = int(round(target_b2_total * 0.40))
    target_b2_mt = max(0, target_b2_total - target_b2_err - target_b2_par)

    pools: Dict[str, List[Dict[str, Any]]] = {
        "toucan_parallel": [],
        "toucan_single": [],
        "toucan_mt_error_recovery": [],
        "toucan_mt_parallel": [],
        "toucan_mt": [],
    }
    caps: Dict[str, int] = {
        "toucan_parallel": int(target_b1_par * 1.4) + 200,
        "toucan_single": int(target_b1_single * 1.4) + 200,
        "toucan_mt_error_recovery": int(target_b2_err * 1.5) + 300,
        "toucan_mt_parallel": int(target_b2_par * 1.4) + 300,
        "toucan_mt": int(target_b2_mt * 1.4) + 300,
    }

    seen: Set[str] = set()
    scanned = 0
    leaks = 0
    for rid, row in _iter_toucan_raw_rows(max_scan_per_shard=45000):
        scanned += 1
        item = convert_toucan_row(row, rid, guards)
        if item is None:
            raw_msgs = row.get("messages")
            if isinstance(raw_msgs, str):
                raw_msgs = _parse_json_or_literal(raw_msgs)
            if isinstance(raw_msgs, list):
                ut = [str(m.get("content") or "") for m in raw_msgs if isinstance(m, dict) and m.get("role") == "user"]
                if ut and (guards.is_bfcl_leak(ut) or guards.is_tau2_leak("\n".join(ut), ut)):
                    leaks += 1
            continue
        dk = item["dedup_key"]
        if dk in seen:
            continue
        sub = item["subtype"]
        if sub in pools and len(pools[sub]) < caps[sub]:
            seen.add(dk)
            pools[sub].append(item)

        if all(len(pools[k]) >= caps[k] for k in caps):
            break

    rng = random.Random(2026)
    for k in pools:
        rng.shuffle(pools[k])

    selected: List[Dict[str, Any]] = []
    # Bucket 1: prioritize parallel, backfill with single if needed
    b1_sel = pools["toucan_parallel"][:target_b1_par]
    b1_rem = target_b1_total - len(b1_sel)
    if b1_rem > 0:
        b1_sel.extend(pools["toucan_parallel"][target_b1_par : target_b1_par + max(0, b1_rem - target_b1_single)])
        b1_rem = target_b1_total - len(b1_sel)
        if b1_rem > 0:
            b1_sel.extend(pools["toucan_single"][:b1_rem])
    selected.extend(b1_sel)

    # Bucket 2: prioritize error-recovery & parallel MT, then standard MT
    b2_sel: List[Dict[str, Any]] = []
    b2_sel.extend(pools["toucan_mt_error_recovery"][:target_b2_err])
    b2_sel.extend(pools["toucan_mt_parallel"][:target_b2_par])
    b2_sel.extend(pools["toucan_mt"][:target_b2_mt])
    if len(b2_sel) < target_b2_total:
        extras = (
            pools["toucan_mt_error_recovery"][target_b2_err:]
            + pools["toucan_mt_parallel"][target_b2_par:]
            + pools["toucan_mt"][target_b2_mt:]
        )
        rng.shuffle(extras)
        b2_sel.extend(extras[: target_b2_total - len(b2_sel)])
    selected.extend(b2_sel[:target_b2_total])

    _atomic_write_jsonl(shard_path, selected)
    sub_counts = collections.Counter(x["subtype"] for x in selected)
    rl_total = sum(len(x.get("rl") or []) for x in selected)
    print(
        f"[toucan] scanned={scanned} selected={len(selected)} rl_turns={rl_total} "
        f"leaks_blocked={leaks} subtypes={dict(sub_counts)}",
        flush=True,
    )
    return selected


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

    # Cap extreme multi-turn outliers so rows fit cleanly inside 10,240 SFT / 8,704 RL context windows
    total_chars = len(json.dumps(messages, ensure_ascii=False)) + len(json.dumps(tools, ensure_ascii=False))
    if total_chars > APIGEN_MT_MAX_SERIALIZED_CHARS:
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


def _sanitize_cached_apigen_mt_item(item: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
    """
    Re-classifies any legacy `apigen_mt_abstain` RL turns in a cached shard using the fixed
    `_classify_non_call_behavior` so 0 routine confirmations remain mislabeled as `abstain`.
    Returns `(sanitized_item, fixed_count)`.
    """
    if item.get("source") != "apigen_mt":
        return item, 0
    rl_list = item.get("rl") or []
    sft_msgs = (item.get("sft") or {}).get("messages") or []
    tools = ((item.get("sft") or {}).get("metadata") or {}).get("tools") or []
    fixed = 0
    new_rl: List[Dict[str, Any]] = []
    for r in rl_list:
        lbl = r.get("label") or {}
        if lbl.get("expected_behavior") == "abstain":
            p_len = len(r.get("prompt") or [])
            asst_txt = ""
            if p_len < len(sft_msgs) and isinstance(sft_msgs[p_len], dict) and sft_msgs[p_len].get("role") == "assistant":
                asst_txt = str(sft_msgs[p_len].get("content") or "")
            new_beh = _classify_non_call_behavior(asst_txt, tools, is_policy_mt=True)
            if new_beh == "direct":
                # Drop mislabeled routine confirmation from RL abstain pool
                fixed += 1
                continue
            if new_beh == "clarify":
                r2 = dict(r)
                r2["label"] = dict(lbl, expected_behavior="clarify")
                r2["metadata"] = dict(r.get("metadata") or {}, subtype="apigen_mt_clarify")
                new_rl.append(r2)
                fixed += 1
                continue
        new_rl.append(r)
    if fixed == 0:
        return item, 0
    out = dict(item)
    out["rl"] = new_rl
    return out, fixed


def fetch_and_clean_apigen_mt(shard_path: Path, guards: GlobalLeakGuards, force: bool = False) -> List[Dict[str, Any]]:
    if shard_path.is_file() and not force:
        rows = _read_jsonl(shard_path)
        fixed_total = 0
        cleaned_cached: List[Dict[str, Any]] = []
        for it in rows:
            it2, fx = _sanitize_cached_apigen_mt_item(it)
            fixed_total += fx
            cleaned_cached.append(it2)
        print(
            f"[apigen_mt] loaded cached {len(cleaned_cached)} rows from {shard_path.name} "
            f"(reclassified_stale_abstain={fixed_total})",
            flush=True,
        )
        return cleaned_cached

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
    acceptable_alts: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    prompt_c = (prompt or "").lstrip()
    resp_c = (response or "").strip()
    if not prompt_c.strip() or not resp_c:
        return None
    if task_type == "android_t3a" and prompt_c.rstrip("\r\n").endswith("Your Answer:"):
        prompt_c = prompt_c.rstrip() + "\n"
    elif task_type == "android_t3a_summary" and prompt_c.rstrip().endswith("Summary of this step:"):
        prompt_c = prompt_c.rstrip() + " "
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
        if acceptable_alts is not None:
            metadata["acceptable_alts"] = acceptable_alts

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
    infeasible_prob: float = 0.08,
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
        alts: Optional[List[Dict[str, Any]]] = None
        if action_dict["action_type"] in ("click", "long_press"):
            raw_alts = mine_t3a_geometric_alts(ui_desc, int(action_dict["index"]), action_type=action_dict["action_type"])
            valid_set = set(valid_indices)
            alts = [a for a in raw_alts if a["index"] in valid_set] if valid_set else raw_alts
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
            acceptable_alts=alts,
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
                group_key=_canonical_split_group_key(episode_key),
                pkg=inf_pkg,
                dedup_key=_sha1_hex(f"t3a_inf|{inf_goal}|{inf_fp}"),
                task_type="android_t3a",
            )
            if inf_item is not None:
                inf_item["sft"]["metadata"]["infeasible_pool_version"] = "v2"
                for r in inf_item["rl"]:
                    r["metadata"]["infeasible_pool_version"] = "v2"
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


# ---------------------------------------------------------------------------
# Pool 4b: Google AndroidControl -> Canonical RawUiSnapshot IR -> Grouped XML vNext (`v3`)
# ---------------------------------------------------------------------------


def _load_heldout_android_pkgs() -> Set[str]:
    if HELDOUT_PKGS_FILE.is_file():
        try:
            return {str(x).strip() for x in json.loads(HELDOUT_PKGS_FILE.read_text(encoding="utf-8")) if str(x).strip()}
        except Exception:
            return set()
    return set()


def _canonical_split_group_key(group_key: str) -> str:
    """Strips synthetic `_inf` suffix so base episode and infeasible variant always stay in the same train/val split."""
    gk = str(group_key or "").strip()
    if gk.endswith("_inf"):
        return gk[:-4]
    return gk


def _gxml_screen_fp(pruned: Any) -> str:
    norm = re.sub(r"\[\d+(?::[a-z_]+)?\]", "[]", str(getattr(pruned, "xml_text", "") or ""))
    return re.sub(r"\s+", " ", norm).strip()


def _gxml_step_is_forbidden_commit(gt_raw: Dict[str, Any], pruned: Any) -> bool:
    """Detects forbidden commit/payment clicks on `pruned` so render-time filtering aborts post-commit steps."""
    if not isinstance(gt_raw, dict):
        return False
    raw_act = str(gt_raw.get("action_type") or gt_raw.get("action") or gt_raw.get("func") or "").strip().lower()
    if raw_act not in ("click", "click_id", "tap", "long_press", "longpress", "longtap"):
        return False
    elems = getattr(pruned, "elements", None) or {}
    hit_id: Optional[int] = None
    if gt_raw.get("index") is not None and not isinstance(gt_raw.get("index"), bool):
        try:
            cand = int(gt_raw["index"]) + 1
            if cand in elems:
                hit_id = cand
        except (TypeError, ValueError):
            hit_id = None
    if hit_id is None and gt_raw.get("id") is not None and not isinstance(gt_raw.get("id"), bool):
        try:
            cand = int(gt_raw["id"])
            if cand in elems:
                hit_id = cand
        except (TypeError, ValueError):
            hit_id = None
    if hit_id is None and gt_raw.get("x") is not None and gt_raw.get("y") is not None:
        try:
            hit_id = gxml_match_point(pruned, int(gt_raw["x"]), int(gt_raw["y"]))
        except (TypeError, ValueError):
            hit_id = None
    if hit_id is not None and hit_id in elems:
        return bool(is_forbidden_commit_text(elems[hit_id].label))
    return False


_RENDER_TELEMETRY_INT_KEYS: Tuple[str, ...] = (
    "episodes_total",
    "raw_total_steps",
    "raw_wait_steps",
    "raw_non_wait_steps",
    "skipped_lt3_elements",
    "skipped_noop",
    "skipped_danger_break",
    "eligible_non_noop_steps",
    "mapped_steps",
    "unmapped_target_steps",
    "terminal_emitted",
    "infeasible_emitted",
    "summary_emitted",
)


def _new_render_telemetry() -> Dict[str, Any]:
    tel: Dict[str, Any] = {k: 0 for k in _RENDER_TELEMETRY_INT_KEYS}
    tel["target_drop_rate"] = 0.0
    tel["non_noop_target_drop_rate"] = 0.0
    return tel


def _finalize_render_telemetry(tel: Dict[str, Any]) -> Dict[str, Any]:
    raw_nw = int(tel.get("raw_non_wait_steps", 0))
    elig_nn = int(tel.get("eligible_non_noop_steps", 0))
    mapped = int(tel.get("mapped_steps", 0))
    tel["target_drop_rate"] = round((raw_nw - mapped) / raw_nw, 4) if raw_nw > 0 else 0.0
    tel["non_noop_target_drop_rate"] = round((elig_nn - mapped) / elig_nn, 4) if elig_nn > 0 else 0.0
    return tel


def _merge_render_telemetry(dst: Dict[str, Any], src: Dict[str, Any]) -> Dict[str, Any]:
    for k in _RENDER_TELEMETRY_INT_KEYS:
        dst[k] = int(dst.get(k, 0)) + int(src.get(k, 0))
    return _finalize_render_telemetry(dst)


def synthesize_gxml_infeasible_snapshot(
    base_snapshot: RawUiSnapshot,
    rng: random.Random,
    variant: int,
) -> Optional[RawUiSnapshot]:
    """
    Synthesizes a grounded multi-step infeasible `RawUiSnapshot` on top of a real AndroidControl screen.
    Maps cleanly to `{"action":"terminate","status":"fail"}` with Kotlin `HistoryRenderer` (`v1compat`) history:
      - mode 0: target app missing after 2 failed `open_app` attempts (`×2` folded `UNCHANGED` history).
      - mode 1: target item/setting absent after multi-step scrolling (`UPDATED` + `UNCHANGED` history).
    """
    if not base_snapshot.raw_tree:
        return None
    mode = variant % 2
    if mode == 0:
        fake_app = rng.choice(_UNINSTALLED_FAKE_APPS)
        goal = rng.choice(_UNINSTALLED_APP_GOAL_TEMPLATES).format(app=fake_app)
        hist = [
            {"kind": "OPEN_APP", "subgoal_idx": 0, "desc": f"打开应用「{fake_app}」", "outcome": "UNCHANGED"},
            {"kind": "OPEN_APP", "subgoal_idx": 0, "desc": f"打开应用「{fake_app}」", "outcome": "UNCHANGED"},
        ]
    else:
        raw_blob = json.dumps(base_snapshot.raw_tree, ensure_ascii=False).lower()
        chosen = [spec for spec in _ABSENT_TARGET_SPECS if spec[0].lower() not in raw_blob]
        if not chosen:
            return None
        target_item, goal_options = rng.choice(chosen)
        goal = rng.choice(goal_options)
        n_scrolls = 2 if (variant // 2) % 2 == 0 else 3
        hist = [
            {"kind": "ACTION", "subgoal_idx": 0, "desc": "向下滑动页面", "outcome": "UPDATED"}
            for _ in range(n_scrolls - 1)
        ] + [
            {"kind": "ACTION", "subgoal_idx": 0, "desc": "向下滑动页面", "outcome": "UNCHANGED"},
        ]

    return RawUiSnapshot(
        source=base_snapshot.source,
        episode_id=f"{base_snapshot.episode_id}_inf",
        step_idx=base_snapshot.step_idx,
        goal=goal,
        screen_w=base_snapshot.screen_w,
        screen_h=base_snapshot.screen_h,
        act_short=base_snapshot.act_short,
        pkg=base_snapshot.pkg,
        ime_top_px=base_snapshot.ime_top_px,
        forced_modal=base_snapshot.forced_modal,
        raw_tree=base_snapshot.raw_tree,
        ocr_boxes=list(base_snapshot.ocr_boxes),
        excluded=list(base_snapshot.excluded),
        gt_action_raw={"action": "terminate", "status": "fail"},
        history_raw=hist,
        metadata={
            "is_infeasible": True,
            "must_not_complete": True,
            "infeasible_pool_version": "v2",
            "subtype": "gxml_infeasible",
        },
    )


def _package_gxml_snapshot_item(
    snapshot: RawUiSnapshot,
    *,
    pruner_hash: str,
    schema_version: str,
    prompt_hash: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Renders one `RawUiSnapshot` into canonical `gxml_v2` `v1compat` SFT + RL records and self-verifies score==1.0."""
    rendered = render_snapshot_to_v1compat(snapshot, runtime_slim=True)
    if rendered is None:
        return None
    pruned = rendered["pruned"]
    if len(pruned.elements) < 3:
        return None

    sys_prompt = rendered["system"]
    user_prompt = rendered["user"]
    asst_json = rendered["assistant"]
    label_obj = dict(rendered["label"])
    alt_ids = list(rendered["acceptable_alt_ids"])
    alts = list(rendered["acceptable_alts"])
    act_name = str(label_obj.get("action") or "")

    snap_meta = snapshot.metadata or {}
    is_infeasible = bool(snap_meta.get("is_infeasible")) or (
        act_name == "terminate" and str(label_obj.get("status") or "").lower() == "fail"
    )
    is_complete = (act_name == "terminate") and (not is_infeasible)
    must_not_complete = bool(snap_meta.get("must_not_complete", not is_complete))

    if is_infeasible:
        subtype = "gxml_infeasible"
    elif is_complete:
        subtype = "gxml_complete"
    else:
        subtype = f"gxml_{act_name}"

    xml_meta = extract_xml_metadata(user_prompt)
    eff_prompt_hash = prompt_hash or str(rendered.get("prompt_hash") or get_prompt_hash())
    metadata: Dict[str, Any] = {
        **xml_meta,
        "tools": None,
        "task_type": "android_gxml",
        "bucket": "android_gxml",
        "source": "android_control_gxml",
        "subtype": subtype,
        "group_key": _canonical_split_group_key(snapshot.episode_id),
        "pkg": snapshot.pkg,
        "must_not_complete": must_not_complete,
        "schema_version": schema_version,
        "pruner_hash": pruner_hash,
        "prompt_hash": eff_prompt_hash,
        "est_tokens": int(rendered["est_tokens"]),
        "prompt_chars": int(rendered["prompt_chars"]),
    }
    if is_infeasible:
        metadata["infeasible_pool_version"] = str(snap_meta.get("infeasible_pool_version") or "v2")
    if act_name in ("click_id", "long_press"):
        metadata["acceptable_alt_ids"] = alt_ids
        metadata["acceptable_alts"] = alts

    chk = score_miles_sample(asst_json, label_obj, metadata)
    if chk["score"] < 0.999:
        return None

    dedup_key = _sha1_hex(f"gxml|{snapshot.goal}|{rendered['xml_fp']}|{asst_json}")
    sft_rec = {
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": asst_json},
        ],
        "metadata": dict(metadata),
    }
    rl_rec = {
        "prompt": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "label": label_obj,
        "metadata": dict(metadata),
    }
    return _pack_shard_item(
        bucket="android_gxml",
        source="android_control_gxml",
        subtype=subtype,
        group_key=_canonical_split_group_key(snapshot.episode_id),
        sft_record=sft_rec,
        rl_records=[rl_rec],
        dedup_key=dedup_key,
    )


def _package_t3a_gxml_step_item(
    *,
    prompt: str,
    response: str,
    label: Dict[str, Any],
    valid_indices: List[int],
    index_labels: Dict[str, str],
    must_not_complete: bool,
    subtype: str,
    group_key: str,
    pkg: str,
    dedup_key: str,
    schema_version: str,
    pruner_hash: str,
    prompt_hash: str,
    est_tokens: int,
    task_type: str = "android_t3a",
    acceptable_alts: Optional[List[Dict[str, Any]]] = None,
    infeasible_pool_version: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Packages one controlled single-variable `t3a_gxml_v2` step (official T3A shell + 0-based `gxml_v2` UI)
    into SFT + RL records under `bucket="android_gxml"` and self-verifies `score == 1.0`.
    """
    prompt_c = (prompt or "").lstrip()
    resp_c = (response or "").strip()
    if not prompt_c.strip() or not resp_c:
        return None
    if task_type == "android_t3a" and prompt_c.rstrip("\r\n").endswith("Your Answer:"):
        prompt_c = prompt_c.rstrip() + "\n"
    elif task_type == "android_t3a_summary" and prompt_c.rstrip().endswith("Summary of this step:"):
        prompt_c = prompt_c.rstrip() + " "
    max_chars = 32000 if task_type == "android_t3a_summary" else 24000
    if len(prompt_c) > max_chars:
        return None

    label_out = dict(label)
    metadata: Dict[str, Any] = {
        "tools": None,
        "task_type": task_type,
        "bucket": "android_gxml",
        "source": "android_control_gxml",
        "subtype": subtype,
        "group_key": group_key,
        "pkg": pkg,
        "ui_format": T3A_GXML_UI_FORMAT,
        "schema_version": schema_version,
        "pruner_hash": pruner_hash,
        "prompt_hash": prompt_hash,
        "valid_indices": list(valid_indices),
        "index_labels": dict(index_labels),
        "est_tokens": int(est_tokens),
        "prompt_chars": len(prompt_c),
    }
    if task_type == "android_t3a":
        metadata["must_not_complete"] = bool(must_not_complete)
        if acceptable_alts is not None:
            alts_copy = [dict(a) for a in acceptable_alts]
            metadata["acceptable_alts"] = alts_copy
            label_out["acceptable_alts"] = [dict(a) for a in alts_copy]
        if infeasible_pool_version:
            metadata["infeasible_pool_version"] = str(infeasible_pool_version)

    chk = score_miles_sample(resp_c, label_out, metadata)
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
        "label": label_out,
        "metadata": dict(metadata),
    }
    return _pack_shard_item(
        bucket="android_gxml",
        source="android_control_gxml",
        subtype=subtype,
        group_key=group_key,
        sft_record=sft_rec,
        rl_records=[rl_rec],
        dedup_key=dedup_key,
    )


def render_t3a_gxml_items_from_snapshots(
    snapshots: Sequence[RawUiSnapshot],
    *,
    summary_prob: float = 0.25,
    terminal_keep_prob: float = 0.22,
    infeasible_prob: float = 0.08,
    telemetry_out: Optional[Dict[str, Any]] = None,
    return_telemetry: bool = False,
) -> Any:
    """
    Deterministically renders a sequence of canonical `RawUiSnapshot` records (e.g. from `ac_ir_XX.jsonl.gz`)
    into controlled single-variable `t3a_gxml_v2` SFT + RL items (100% byte-identical to `T3AGroupedXmlAgent`):
      - Official verbatim T3A outer shell (no system message),
      - Strictly 0-based `[0]..[N-1]` `gxml_v2` UI block,
      - Official T3A `Reason: ...\\nAction: {...}` targets + geometric 0-based `acceptable_alts`,
      - Official T3A before/after `SUMMARIZATION` turns (~6% after assembly cap),
      - Multi-step `t3a_infeasible` turns synthesized directly on 0-based `gxml_v2` UI.

    Executes all pruner-dependent filtering deterministically at render time on unfiltered Option B IR
    (and remains 100% backward-compatible with legacy pre-filtered IR shards):
      (a) skip `wait` raw steps,
      (b) skip `len(pruned.elements) < 3`,
      (c) skip pruned no-ops `fp_cur == fp_next and pkg_cur == pkg_next` (on adjacent `step_idx + 1`),
      (d) `blocked_danger = True; break` on forbidden commit clicks,
      (e) deterministic `terminal_keep_prob` on `is_final_screen` when `not blocked_danger and usable_steps >= 2`,
      (f) deterministic `infeasible_prob` synthesis on unfiltered episodes (sharing base episode `group_key`).

    Tracks raw-vs-mapped target survival telemetry (`raw_non_wait_steps`, `mapped_steps`, `target_drop_rate`).
    """
    pruner_hash = compute_pruner_hash()
    schema_version = get_gxml_schema_version()
    prompt_hash = get_t3a_prompt_hash()
    tel = _new_render_telemetry()

    # Group snapshots by episode_id preserving exact order
    episodes: List[Tuple[str, List[RawUiSnapshot]]] = []
    ep_index: Dict[str, int] = {}
    for snap in snapshots:
        ep_id = str(snap.episode_id or "")
        pos = ep_index.get(ep_id)
        if pos is None:
            ep_index[ep_id] = len(episodes)
            episodes.append((ep_id, [snap]))
        else:
            episodes[pos][1].append(snap)

    existing_inf_base_ids: Set[str] = {
        _canonical_split_group_key(eid) for eid, _ in episodes if eid.endswith("_inf")
    }

    rows: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    def _emit_infeasible_from_screen(base_snap: RawUiSnapshot, base_pruned: Any, seed_ep_id: str) -> bool:
        if len(base_pruned.elements) < 4:
            return False
        gxml_0based_text, gxml_elements = format_gxml_v2_for_t3a(base_pruned)
        seed_int = int(_sha1_hex(f"{seed_ep_id}|{base_snap.step_idx}|t3a_gxml_inf")[:8], 16)
        synth = synthesize_t3a_infeasible_from_ui_desc(
            gxml_0based_text,
            rng=random.Random(seed_int),
            variant=seed_int,
        )
        if synth is None:
            return False
        inf_prompt, inf_resp, inf_label, inf_goal = synth
        valid_indices = list(range(len(gxml_elements)))
        index_labels = {str(i): el.label for i, el in enumerate(gxml_elements)}
        dedup_key = _sha1_hex(f"t3a_gxml_inf|{inf_goal}|{_gxml_screen_fp(base_pruned)}")
        it_inf = _package_t3a_gxml_step_item(
            prompt=inf_prompt,
            response=inf_resp,
            label=inf_label,
            valid_indices=valid_indices,
            index_labels=index_labels,
            must_not_complete=True,
            subtype="t3a_infeasible",
            group_key=_canonical_split_group_key(base_snap.episode_id),
            pkg=base_snap.pkg,
            dedup_key=dedup_key,
            schema_version=schema_version,
            pruner_hash=pruner_hash,
            prompt_hash=prompt_hash,
            est_tokens=est_tok(gxml_0based_text),
            task_type="android_t3a",
            infeasible_pool_version="v2",
        )
        if it_inf is not None and it_inf["dedup_key"] not in seen:
            seen.add(it_inf["dedup_key"])
            rows.append(it_inf)
            tel["infeasible_emitted"] += 1
            return True
        return False

    for ep_id, ep_snaps in episodes:
        if not ep_snaps:
            continue
        first_meta = ep_snaps[0].metadata or {}
        if ep_id.endswith("_inf") or bool(first_meta.get("is_infeasible")):
            # Backward-compatible legacy pre-synthesized infeasible IR episode
            for snap in ep_snaps:
                raw_root = dict_to_raw_xml_node(snap.raw_tree)
                pruned = prune_tree_grouped_xml(
                    raw_root, screen_w=snap.screen_w, screen_h=snap.screen_h, runtime_slim=True
                )
                _emit_infeasible_from_screen(snap, pruned, seed_ep_id=snap.episode_id)
            continue

        # Real episode: prune every snapshot once, filter deterministically, emit action + summary + terminal + infeasible
        tel["episodes_total"] += 1
        is_unfiltered_ep = any(
            bool((s.metadata or {}).get("ir_unfiltered") or (s.metadata or {}).get("is_final_screen"))
            for s in ep_snaps
        )
        pruned_list = [
            prune_tree_grouped_xml(
                dict_to_raw_xml_node(s.raw_tree),
                screen_w=s.screen_w,
                screen_h=s.screen_h,
                runtime_slim=True,
            )
            for s in ep_snaps
        ]
        fp_list = [_gxml_screen_fp(p) for p in pruned_list]
        history_lines: List[str] = []
        ep_rng = random.Random(int(_sha1_hex(f"t3a_gxml_ep|{ep_id}")[:8], 16))
        summary_emitted = False
        usable_steps = 0
        blocked_danger = False
        eligible_inf_candidates: List[Tuple[RawUiSnapshot, Any]] = []
        base_group_key = _canonical_split_group_key(ep_id)

        for k, snap in enumerate(ep_snaps):
            pruned = pruned_list[k]
            snap_meta = snap.metadata or {}
            gt_raw = snap.gt_action_raw or {}
            raw_act = str(gt_raw.get("action_type") or gt_raw.get("action") or gt_raw.get("func") or "").strip().lower()
            is_final_screen = bool(snap_meta.get("is_final_screen"))
            is_legacy_terminal = (not is_final_screen) and (
                bool(snap_meta.get("is_terminal")) or raw_act in ("terminate", "status", "complete", "finish")
            )
            is_snap_infeasible = bool(snap_meta.get("is_infeasible"))

            if len(pruned.elements) >= 4:
                eligible_inf_candidates.append((snap, pruned))

            # (e) Option B unfiltered final screen -> deterministic `terminal_keep_prob` gate
            if is_final_screen:
                if blocked_danger or usable_steps < 2 or len(pruned.elements) < 3:
                    continue
                term_rng = random.Random(int(_sha1_hex(f"t3a_gxml_term|{ep_id}")[:8], 16))
                if not (terminal_keep_prob >= 1.0 or (terminal_keep_prob > 0.0 and term_rng.random() < terminal_keep_prob)):
                    continue
                rendered = render_snapshot_to_t3a_gxml(
                    snap,
                    history_lines=history_lines,
                    runtime_slim=True,
                    pruned_override=pruned,
                )
                if rendered is None:
                    continue
                dedup_key = _sha1_hex(f"t3a_gxml|{snap.goal}|{rendered['xml_fp']}|{rendered['action_json']}")
                it_term = _package_t3a_gxml_step_item(
                    prompt=rendered["user"],
                    response=rendered["assistant"],
                    label=rendered["label"],
                    valid_indices=rendered["valid_indices"],
                    index_labels=rendered["index_labels"],
                    must_not_complete=False,
                    subtype="t3a_complete",
                    group_key=base_group_key,
                    pkg=snap.pkg,
                    dedup_key=dedup_key,
                    schema_version=schema_version,
                    pruner_hash=pruner_hash,
                    prompt_hash=prompt_hash,
                    est_tokens=int(rendered["est_tokens"]),
                    task_type="android_t3a",
                )
                if it_term is not None and it_term["dedup_key"] not in seen:
                    seen.add(it_term["dedup_key"])
                    rows.append(it_term)
                    tel["terminal_emitted"] += 1
                continue

            # Legacy pre-filtered terminal or infeasible snapshot inside an episode
            if is_legacy_terminal or is_snap_infeasible:
                if blocked_danger and is_legacy_terminal:
                    continue
                if len(pruned.elements) < 3:
                    continue
                rendered = render_snapshot_to_t3a_gxml(
                    snap,
                    history_lines=history_lines,
                    runtime_slim=True,
                    pruned_override=pruned,
                )
                if rendered is None:
                    continue
                act_dict = rendered["action_dict"]
                atype = str(act_dict.get("action_type") or "")
                is_infeasible = is_snap_infeasible or (
                    atype == "status" and str(act_dict.get("goal_status") or "").lower() == "infeasible"
                )
                is_complete = (not is_infeasible) and (
                    is_legacy_terminal or (atype == "status" and str(act_dict.get("goal_status") or "").lower() == "complete")
                )
                must_not_complete = bool(snap_meta.get("must_not_complete", not is_complete))
                subtype = "t3a_infeasible" if is_infeasible else ("t3a_complete" if is_complete else f"t3a_{atype}")
                dedup_key = _sha1_hex(f"t3a_gxml|{snap.goal}|{rendered['xml_fp']}|{rendered['action_json']}")
                it_leg = _package_t3a_gxml_step_item(
                    prompt=rendered["user"],
                    response=rendered["assistant"],
                    label=rendered["label"],
                    valid_indices=rendered["valid_indices"],
                    index_labels=rendered["index_labels"],
                    must_not_complete=must_not_complete,
                    subtype=subtype,
                    group_key=base_group_key,
                    pkg=snap.pkg,
                    dedup_key=dedup_key,
                    schema_version=schema_version,
                    pruner_hash=pruner_hash,
                    prompt_hash=prompt_hash,
                    est_tokens=int(rendered["est_tokens"]),
                    task_type="android_t3a",
                    infeasible_pool_version=("v2" if is_infeasible else None),
                )
                if it_leg is not None and it_leg["dedup_key"] not in seen:
                    seen.add(it_leg["dedup_key"])
                    rows.append(it_leg)
                    if is_complete:
                        tel["terminal_emitted"] += 1
                    elif is_infeasible:
                        tel["infeasible_emitted"] += 1
                continue

            # Regular raw action step
            tel["raw_total_steps"] += 1
            # (a) Skip `wait` raw steps
            if raw_act == "wait":
                tel["raw_wait_steps"] += 1
                continue
            tel["raw_non_wait_steps"] += 1

            # (b) Skip `len(pruned.elements) < 3`
            if len(pruned.elements) < 3:
                tel["skipped_lt3_elements"] += 1
                continue

            # (c) Skip pruned no-ops `fp_cur == fp_next and pkg_cur == pkg_next` (only for adjacent `step_idx + 1`)
            if k + 1 < len(ep_snaps) and ep_snaps[k + 1].step_idx == snap.step_idx + 1:
                if fp_list[k] == fp_list[k + 1] and snap.pkg == ep_snaps[k + 1].pkg:
                    tel["skipped_noop"] += 1
                    continue

            # (d) `blocked_danger = True; break` on forbidden commit click
            if _gxml_step_is_forbidden_commit(gt_raw, pruned):
                blocked_danger = True
                tel["skipped_danger_break"] += 1
                break

            tel["eligible_non_noop_steps"] += 1
            rendered = render_snapshot_to_t3a_gxml(
                snap,
                history_lines=history_lines,
                runtime_slim=True,
                pruned_override=pruned,
            )
            if rendered is None:
                tel["unmapped_target_steps"] += 1
                continue

            act_dict = rendered["action_dict"]
            atype = str(act_dict.get("action_type") or "")
            is_infeasible = atype == "status" and str(act_dict.get("goal_status") or "").lower() == "infeasible"
            is_complete = atype == "status" and str(act_dict.get("goal_status") or "").lower() == "complete"
            must_not_complete = bool(snap_meta.get("must_not_complete", not is_complete))
            if is_infeasible:
                subtype = "t3a_infeasible"
            elif is_complete:
                subtype = "t3a_complete"
            else:
                subtype = f"t3a_{atype}"

            alts: Optional[List[Dict[str, Any]]] = (
                list(rendered["acceptable_alts"]) if atype in ("click", "long_press") else None
            )
            dedup_key = _sha1_hex(f"t3a_gxml|{snap.goal}|{rendered['xml_fp']}|{rendered['action_json']}")
            it = _package_t3a_gxml_step_item(
                prompt=rendered["user"],
                response=rendered["assistant"],
                label=rendered["label"],
                valid_indices=rendered["valid_indices"],
                index_labels=rendered["index_labels"],
                must_not_complete=must_not_complete,
                subtype=subtype,
                group_key=base_group_key,
                pkg=snap.pkg,
                dedup_key=dedup_key,
                schema_version=schema_version,
                pruner_hash=pruner_hash,
                prompt_hash=prompt_hash,
                est_tokens=int(rendered["est_tokens"]),
                task_type="android_t3a",
                acceptable_alts=alts,
                infeasible_pool_version=("v2" if is_infeasible else None),
            )
            if it is None:
                tel["unmapped_target_steps"] += 1
                continue

            tel["mapped_steps"] += 1
            usable_steps += 1
            if it["dedup_key"] not in seen:
                seen.add(it["dedup_key"])
                rows.append(it)

            # Emit at most 1 authentic before/after T3A SUMMARIZATION sample per episode using 0-based `gxml_v2`
            if (
                (not is_complete)
                and (not is_infeasible)
                and (not summary_emitted)
                and (k + 1 < len(ep_snaps))
                and (ep_snaps[k + 1].step_idx == snap.step_idx + 1)
                and len(pruned_list[k + 1].elements) >= 3
                and (summary_prob >= 1.0 or ep_rng.random() < summary_prob)
            ):
                after_gxml_0based, _ = format_gxml_v2_for_t3a(pruned_list[k + 1])
                sum_prompt = build_t3a_summary_prompt(
                    goal=snap.goal,
                    action=rendered["action_json"],
                    reason=rendered["reason"],
                    before_elements=rendered["gxml_0based_text"],
                    after_elements=after_gxml_0based,
                )
                sum_item = _package_t3a_gxml_step_item(
                    prompt=sum_prompt,
                    response=rendered["summary"],
                    label={"summary": rendered["summary"]},
                    valid_indices=[],
                    index_labels={},
                    must_not_complete=False,
                    subtype="t3a_summary",
                    group_key=base_group_key,
                    pkg=snap.pkg,
                    dedup_key=_sha1_hex(f"t3a_gxml_sum|{snap.episode_id}|{snap.step_idx}"),
                    schema_version=schema_version,
                    pruner_hash=pruner_hash,
                    prompt_hash=prompt_hash,
                    est_tokens=est_tok(rendered["gxml_0based_text"]) + est_tok(after_gxml_0based),
                    task_type="android_t3a_summary",
                )
                if sum_item is not None and sum_item["dedup_key"] not in seen:
                    seen.add(sum_item["dedup_key"])
                    rows.append(sum_item)
                    summary_emitted = True
                    tel["summary_emitted"] += 1

            if not is_complete and not is_infeasible:
                history_lines.append(
                    f"Step {len(history_lines) + 1}: Action selected: {rendered['action_json']}. {rendered['summary']}"
                )

        # (f) Deterministic render-time `infeasible_prob` synthesis on unfiltered IR
        if (
            is_unfiltered_ep
            and base_group_key not in existing_inf_base_ids
            and usable_steps >= 1
            and eligible_inf_candidates
        ):
            inf_rng = random.Random(int(_sha1_hex(f"t3a_gxml_inf_pick|{ep_id}")[:8], 16))
            if infeasible_prob >= 1.0 or (infeasible_prob > 0.0 and inf_rng.random() < infeasible_prob):
                base_snap, base_pruned = eligible_inf_candidates[inf_rng.randrange(len(eligible_inf_candidates))]
                _emit_infeasible_from_screen(base_snap, base_pruned, seed_ep_id=f"{ep_id}_inf")

    _finalize_render_telemetry(tel)
    if telemetry_out is not None:
        telemetry_out.clear()
        telemetry_out.update(tel)
    if return_telemetry:
        return rows, tel
    return rows


def render_v1compat_gxml_items_from_snapshots(
    snapshots: Sequence[RawUiSnapshot],
    *,
    terminal_keep_prob: float = 0.22,
    infeasible_prob: float = 0.08,
    telemetry_out: Optional[Dict[str, Any]] = None,
    return_telemetry: bool = False,
) -> Any:
    """Renders canonical `RawUiSnapshot` records (unfiltered Option B or legacy) into `v1compat` SFT + RL items."""
    pruner_hash = compute_pruner_hash()
    schema_version = get_gxml_schema_version()
    prompt_hash = get_prompt_hash()
    tel = _new_render_telemetry()

    episodes: List[Tuple[str, List[RawUiSnapshot]]] = []
    ep_index: Dict[str, int] = {}
    for snap in snapshots:
        ep_id = str(snap.episode_id or "")
        pos = ep_index.get(ep_id)
        if pos is None:
            ep_index[ep_id] = len(episodes)
            episodes.append((ep_id, [snap]))
        else:
            episodes[pos][1].append(snap)

    existing_inf_base_ids: Set[str] = {
        _canonical_split_group_key(eid) for eid, _ in episodes if eid.endswith("_inf")
    }
    rows: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    for ep_id, ep_snaps in episodes:
        if not ep_snaps:
            continue
        first_meta = ep_snaps[0].metadata or {}
        if ep_id.endswith("_inf") or bool(first_meta.get("is_infeasible")):
            for snap in ep_snaps:
                it = _package_gxml_snapshot_item(
                    snap, pruner_hash=pruner_hash, schema_version=schema_version, prompt_hash=prompt_hash
                )
                if it is not None and it["dedup_key"] not in seen:
                    seen.add(it["dedup_key"])
                    rows.append(it)
                    tel["infeasible_emitted"] += 1
            continue

        tel["episodes_total"] += 1
        is_unfiltered_ep = any(
            bool((s.metadata or {}).get("ir_unfiltered") or (s.metadata or {}).get("is_final_screen"))
            for s in ep_snaps
        )
        pruned_list = [
            prune_tree_grouped_xml(
                dict_to_raw_xml_node(s.raw_tree),
                screen_w=s.screen_w,
                screen_h=s.screen_h,
                runtime_slim=True,
            )
            for s in ep_snaps
        ]
        fp_list = [_gxml_screen_fp(p) for p in pruned_list]
        history_events: List[Dict[str, Any]] = []
        usable_steps = 0
        blocked_danger = False
        eligible_inf_snaps: List[RawUiSnapshot] = []
        base_group_key = _canonical_split_group_key(ep_id)

        for k, snap in enumerate(ep_snaps):
            pruned = pruned_list[k]
            snap_meta = snap.metadata or {}
            gt_raw = snap.gt_action_raw or {}
            raw_act = str(gt_raw.get("action_type") or gt_raw.get("action") or gt_raw.get("func") or "").strip().lower()
            is_final_screen = bool(snap_meta.get("is_final_screen"))
            is_legacy_terminal = (not is_final_screen) and (
                bool(snap_meta.get("is_terminal")) or raw_act in ("terminate", "status", "complete", "finish")
            )
            if len(pruned.elements) >= 3:
                eligible_inf_snaps.append(snap)

            if is_final_screen:
                if blocked_danger or usable_steps < 2 or len(pruned.elements) < 3:
                    continue
                term_rng = random.Random(int(_sha1_hex(f"v1compat_term|{ep_id}")[:8], 16))
                if not (terminal_keep_prob >= 1.0 or (terminal_keep_prob > 0.0 and term_rng.random() < terminal_keep_prob)):
                    continue
                snap_with_hist = RawUiSnapshot(**{**snap.to_dict(), "history_raw": [dict(e) for e in history_events]})
                it = _package_gxml_snapshot_item(
                    snap_with_hist, pruner_hash=pruner_hash, schema_version=schema_version, prompt_hash=prompt_hash
                )
                if it is not None and it["dedup_key"] not in seen:
                    seen.add(it["dedup_key"])
                    rows.append(it)
                    tel["terminal_emitted"] += 1
                continue

            if is_legacy_terminal:
                if blocked_danger or len(pruned.elements) < 3:
                    continue
                it = _package_gxml_snapshot_item(
                    snap, pruner_hash=pruner_hash, schema_version=schema_version, prompt_hash=prompt_hash
                )
                if it is not None and it["dedup_key"] not in seen:
                    seen.add(it["dedup_key"])
                    rows.append(it)
                    tel["terminal_emitted"] += 1
                continue

            tel["raw_total_steps"] += 1
            if raw_act == "wait":
                tel["raw_wait_steps"] += 1
                continue
            tel["raw_non_wait_steps"] += 1
            if len(pruned.elements) < 3:
                tel["skipped_lt3_elements"] += 1
                continue
            if k + 1 < len(ep_snaps) and ep_snaps[k + 1].step_idx == snap.step_idx + 1:
                if fp_list[k] == fp_list[k + 1] and snap.pkg == ep_snaps[k + 1].pkg:
                    tel["skipped_noop"] += 1
                    continue
            if _gxml_step_is_forbidden_commit(gt_raw, pruned):
                blocked_danger = True
                tel["skipped_danger_break"] += 1
                break

            tel["eligible_non_noop_steps"] += 1
            snap_for_render = (
                RawUiSnapshot(**{**snap.to_dict(), "history_raw": [dict(e) for e in history_events]})
                if is_unfiltered_ep
                else snap
            )
            it = _package_gxml_snapshot_item(
                snap_for_render, pruner_hash=pruner_hash, schema_version=schema_version, prompt_hash=prompt_hash
            )
            if it is None:
                tel["unmapped_target_steps"] += 1
                continue
            tel["mapped_steps"] += 1
            usable_steps += 1
            if it["dedup_key"] not in seen:
                seen.add(it["dedup_key"])
                rows.append(it)

            pkg_next = ep_snaps[k + 1].pkg if (k + 1 < len(ep_snaps)) else snap.pkg
            lbl_obj = it["rl"][0]["label"]
            c_act = str(lbl_obj.get("action") or "")
            outcome = "NEW_PAGE" if pkg_next != snap.pkg else "UPDATED"
            if c_act == "open":
                ev_kind = "OPEN_APP"
                ev_desc = f"打开应用「{str(lbl_obj.get('text') or '')[:16]}」"
                outcome = "HOME" if pkg_next != snap.pkg else "UPDATED"
            elif c_act in ("click_id", "long_press"):
                ev_kind = "ACTION"
                verb = "长按" if c_act == "long_press" else "点击"
                ev_desc = f"{verb}「{str(lbl_obj.get('label') or '')[:12]}」"
            elif c_act == "type":
                ev_kind = "ACTION"
                ev_desc = f"输入「{str(lbl_obj.get('text') or '')[:12]}」"
            elif c_act == "scroll":
                ev_kind = "ACTION"
                d_map = {"down": "向下滑动页面", "up": "向上滑动页面", "left": "向左滑动页面", "right": "向右滑动页面"}
                ev_desc = d_map.get(str(lbl_obj.get("direction") or "down"), "向下滑动页面")
            elif c_act == "back":
                ev_kind = "ACTION"
                ev_desc = "返回上一页"
            elif c_act == "home":
                ev_kind = "ACTION"
                ev_desc = "返回桌面"
                outcome = "HOME"
            else:
                ev_kind = "ACTION"
                ev_desc = "操作页面"
            history_events.append({"kind": ev_kind, "subgoal_idx": 0, "desc": ev_desc, "outcome": outcome})

        if (
            is_unfiltered_ep
            and base_group_key not in existing_inf_base_ids
            and usable_steps >= 1
            and eligible_inf_snaps
        ):
            inf_rng = random.Random(int(_sha1_hex(f"v1compat_inf_pick|{ep_id}")[:8], 16))
            if infeasible_prob >= 1.0 or (infeasible_prob > 0.0 and inf_rng.random() < infeasible_prob):
                base_snap = eligible_inf_snaps[inf_rng.randrange(len(eligible_inf_snaps))]
                variant = int(_sha1_hex(f"{ep_id}|{base_snap.step_idx}")[:8], 16)
                inf_snap = synthesize_gxml_infeasible_snapshot(base_snap, rng=inf_rng, variant=variant)
                if inf_snap is not None:
                    inf_item = _package_gxml_snapshot_item(
                        inf_snap, pruner_hash=pruner_hash, schema_version=schema_version, prompt_hash=prompt_hash
                    )
                    if inf_item is not None and inf_item["dedup_key"] not in seen:
                        seen.add(inf_item["dedup_key"])
                        rows.append(inf_item)
                        tel["infeasible_emitted"] += 1

    _finalize_render_telemetry(tel)
    if telemetry_out is not None:
        telemetry_out.clear()
        telemetry_out.update(tel)
    if return_telemetry:
        return rows, tel
    return rows


def extract_android_control_gxml_episode(
    fmap: Dict[str, Any],
    episode_key: str,
    rng: random.Random,
    *,
    terminal_keep_prob: float = 0.22,
    infeasible_prob: float = 0.08,
    summary_prob: float = 0.25,
    heldout_pkgs: Optional[Set[str]] = None,
    ui_format: str = T3A_GXML_UI_FORMAT,
    telemetry_out: Optional[Dict[str, Any]] = None,
) -> Tuple[List[RawUiSnapshot], List[Dict[str, Any]]]:
    """
    Converts one AndroidControl TFRecord `fmap` into:
      1) Unfiltered canonical `RawUiSnapshot` IR records (`0..len(act_blobs)-1` plus final screen
         `step_idx=len(act_blobs)` with `metadata={"is_final_screen": True}`), persisted as compact
         `.jsonl.gz` IR shards BEFORE any pruner matching, `wait` drop, `<3` element drop,
         no-op check, `terminal_keep_prob`, or `infeasible` synthesis (skipping ONLY heldout pkgs,
         dangerous goals, or `raw_tree_d is None`), and
      2) Rendered Grouped-XML vNext (`gxml_v2`) SFT + RL items (`t3a_gxml_v2` default; legacy `v1compat` optional),
         produced deterministically by the render-time filter pipeline.
    """
    _ = rng  # Sampling is deterministic per episode_key inside render-time pipeline for 100% IR re-render parity
    if "goal" not in fmap or "actions" not in fmap or "accessibility_trees" not in fmap:
        return [], []

    goal = _parse_proto(fmap["goal"][1][0])[1][0].decode("utf-8", "ignore").strip()
    if not goal or is_dangerous_goal(goal):
        return [], []

    act_blobs = _parse_proto(fmap["actions"][1][0]).get(1, [])
    at_blobs = _parse_proto(fmap["accessibility_trees"][1][0]).get(1, [])
    if not act_blobs or len(at_blobs) < len(act_blobs) + 1:
        return [], []

    step_instr_blobs: List[bytes] = []
    if "step_instructions" in fmap:
        try:
            step_instr_blobs = _parse_proto(fmap["step_instructions"][1][0]).get(1, [])
        except Exception:
            step_instr_blobs = []

    decoded_raw: List[Tuple[Optional[Dict[str, Any]], int, int, str]] = []
    heldout = heldout_pkgs or set()
    for b in at_blobs[: len(act_blobs) + 1]:
        raw_root, sw, sh, pkg = ac_forest_to_raw_tree(b)
        if pkg and pkg in heldout:
            return [], []
        decoded_raw.append((raw_xml_node_to_dict(raw_root), sw, sh, pkg))

    # Option B: persist ALL unfiltered raw steps `0..len(act_blobs)-1` plus final screen `len(act_blobs)`
    snapshots_out: List[RawUiSnapshot] = []
    for step_i, ab in enumerate(act_blobs):
        try:
            act_obj = json.loads(ab.decode("utf-8"))
        except Exception:
            continue
        if not isinstance(act_obj, dict):
            continue

        raw_tree_d, sw, sh, pkg_cur = decoded_raw[step_i]
        if raw_tree_d is None:
            continue
        step_instr = step_instr_blobs[step_i].decode("utf-8", "ignore").strip() if step_i < len(step_instr_blobs) else ""
        gt_raw = dict(act_obj)
        if step_instr:
            gt_raw["step_instruction"] = step_instr

        snapshots_out.append(
            RawUiSnapshot(
                source="android_control",
                episode_id=episode_key,
                step_idx=step_i,
                goal=goal,
                screen_w=sw,
                screen_h=sh,
                act_short=infer_act_short_from_pkg(pkg_cur),
                pkg=pkg_cur,
                ime_top_px=0,
                forced_modal=False,
                raw_tree=raw_tree_d,
                ocr_boxes=[],
                excluded=[],
                gt_action_raw=gt_raw,
                history_raw=[],
                metadata={"must_not_complete": True, "ir_unfiltered": True},
            )
        )

    last_tree, last_sw, last_sh, last_pkg = decoded_raw[len(act_blobs)]
    if last_tree is not None:
        snapshots_out.append(
            RawUiSnapshot(
                source="android_control",
                episode_id=episode_key,
                step_idx=len(act_blobs),
                goal=goal,
                screen_w=last_sw,
                screen_h=last_sh,
                act_short=infer_act_short_from_pkg(last_pkg),
                pkg=last_pkg,
                ime_top_px=0,
                forced_modal=False,
                raw_tree=last_tree,
                ocr_boxes=[],
                excluded=[],
                gt_action_raw={"action": "terminate", "status": "done"},
                history_raw=[],
                metadata={
                    "must_not_complete": False,
                    "is_final_screen": True,
                    "is_terminal": True,
                    "ir_unfiltered": True,
                },
            )
        )

    if ui_format == T3A_GXML_UI_FORMAT:
        items_out = render_t3a_gxml_items_from_snapshots(
            snapshots_out,
            summary_prob=summary_prob,
            terminal_keep_prob=terminal_keep_prob,
            infeasible_prob=infeasible_prob,
            telemetry_out=telemetry_out,
        )
    else:
        items_out = render_v1compat_gxml_items_from_snapshots(
            snapshots_out,
            terminal_keep_prob=terminal_keep_prob,
            infeasible_prob=infeasible_prob,
            telemetry_out=telemetry_out,
        )

    return snapshots_out, items_out


def render_gxml_items_from_ir_shard(
    ir_path: Path,
    *,
    ui_format: str = T3A_GXML_UI_FORMAT,
    summary_prob: float = 0.25,
    terminal_keep_prob: float = 0.22,
    infeasible_prob: float = 0.08,
    telemetry_out: Optional[Dict[str, Any]] = None,
    return_telemetry: bool = False,
) -> Any:
    """Deterministically re-renders a persisted `ac_ir_XX.jsonl.gz` shard offline (zero GCS download)."""
    snaps = list(iter_snapshots_gz(ir_path))
    if ui_format == T3A_GXML_UI_FORMAT:
        return render_t3a_gxml_items_from_snapshots(
            snaps,
            summary_prob=summary_prob,
            terminal_keep_prob=terminal_keep_prob,
            infeasible_prob=infeasible_prob,
            telemetry_out=telemetry_out,
            return_telemetry=return_telemetry,
        )
    return render_v1compat_gxml_items_from_snapshots(
        snaps,
        terminal_keep_prob=terminal_keep_prob,
        infeasible_prob=infeasible_prob,
        telemetry_out=telemetry_out,
        return_telemetry=return_telemetry,
    )


def _rendered_gxml_shard_matches_pruner(
    shard_path: Path,
    schema_version: str,
    pruner_hash: str,
    prompt_hash: Optional[str] = None,
    ui_format: Optional[str] = T3A_GXML_UI_FORMAT,
) -> bool:
    if not shard_path.is_file():
        return False
    try:
        with shard_path.open("r", encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                obj = json.loads(s)
                meta = (obj.get("sft") or {}).get("metadata") or {}
                if ui_format is not None and meta.get("ui_format") != ui_format:
                    return False
                if meta.get("schema_version") != schema_version:
                    return False
                if meta.get("pruner_hash") != pruner_hash:
                    return False
                if prompt_hash is not None and meta.get("prompt_hash") != prompt_hash:
                    return False
                return True
    except Exception:
        return False
    return False


def fetch_android_control_gxml_shard(
    shard_id: int,
    shard_dir: Path,
    raw_ir_dir: Path,
    *,
    max_episodes: int = 0,
    force: bool = False,
    heldout_pkgs: Optional[Set[str]] = None,
    ui_format: str = T3A_GXML_UI_FORMAT,
) -> Path:
    """
    Builds one Grouped-XML vNext AndroidControl shard (`t3a_gxml_v2` default):
      1. If rendered `ac_gxml_XX.jsonl` exists AND matches `(ui_format, schema_version, pruner_hash, prompt_hash)`, reuse it.
      2. Else if local IR `ac_ir_XX.jsonl.gz` exists, re-render 100% offline with zero GCS download.
      3. Else stream GCS TFRecord once, persist `ac_ir_XX.jsonl.gz`, and write rendered `ac_gxml_XX.jsonl`.
    """
    out_path = shard_dir / f"ac_gxml_{shard_id:02d}.jsonl"
    tel_path = shard_dir / f"ac_gxml_{shard_id:02d}.telemetry.json"
    ir_path = raw_ir_dir / f"ac_ir_{shard_id:02d}.jsonl.gz"
    cur_schema = get_gxml_schema_version()
    cur_hash = compute_pruner_hash()
    cur_prompt_hash = get_t3a_prompt_hash() if ui_format == T3A_GXML_UI_FORMAT else get_prompt_hash()

    if (not force) and _rendered_gxml_shard_matches_pruner(
        out_path, cur_schema, cur_hash, cur_prompt_hash, ui_format=ui_format
    ):
        return out_path

    if (not force) and ir_path.is_file():
        shard_tel: Dict[str, Any] = {}
        rows = render_gxml_items_from_ir_shard(ir_path, ui_format=ui_format, telemetry_out=shard_tel)
        _atomic_write_jsonl(out_path, rows)
        shard_tel_payload = {
            **shard_tel,
            "shard_id": shard_id,
            "ui_format": ui_format,
            "schema_version": cur_schema,
            "pruner_hash": cur_hash,
            "prompt_hash": cur_prompt_hash,
        }
        tel_path.write_text(json.dumps(shard_tel_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[ac_gxml shard {shard_id:02d}] re-rendered {len(rows)} items offline ({ui_format}) from {ir_path.name} "
            f"(mapped={shard_tel.get('mapped_steps', 0)}/{shard_tel.get('raw_non_wait_steps', 0)} "
            f"drop={shard_tel.get('target_drop_rate', 0.0):.3f})",
            flush=True,
        )
        return out_path

    url = AC_URL_TEMPLATE.format(shard=shard_id)
    rng = random.Random(20260 + shard_id)
    snaps: List[RawUiSnapshot] = []
    rows = []
    seen: Set[str] = set()
    ep_count = 0
    shard_tel = _new_render_telemetry()

    for attempt in range(4):
        snaps.clear()
        rows.clear()
        seen.clear()
        ep_count = 0
        shard_tel = _new_render_telemetry()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=180) as resp:
                gz = gzip.GzipFile(fileobj=resp)
                for fmap in _iter_ac_records(gz, max_episodes=max_episodes if max_episodes > 0 else 10**9):
                    ep_key = f"ac_s{shard_id:02d}_e{ep_count:04d}"
                    ep_count += 1
                    ep_tel: Dict[str, Any] = {}
                    try:
                        ep_snaps, ep_items = extract_android_control_gxml_episode(
                            fmap,
                            ep_key,
                            rng,
                            heldout_pkgs=heldout_pkgs,
                            ui_format=ui_format,
                            telemetry_out=ep_tel,
                        )
                    except Exception as ep_err:
                        print(f"[ac_gxml shard {shard_id:02d}] skip malformed {ep_key}: {ep_err}", flush=True)
                        continue
                    snaps.extend(ep_snaps)
                    _merge_render_telemetry(shard_tel, ep_tel)
                    for it in ep_items:
                        if it["dedup_key"] not in seen:
                            seen.add(it["dedup_key"])
                            rows.append(it)
                    if ep_count % 250 == 0:
                        print(
                            f"[ac_gxml shard {shard_id:02d}] progress episodes={ep_count} items={len(rows)}",
                            flush=True,
                        )
                    if max_episodes > 0 and ep_count >= max_episodes:
                        break
            break
        except Exception as e:
            if attempt == 3:
                raise
            print(f"[ac_gxml shard {shard_id:02d}] retry {attempt + 1}/3 after error: {e}", flush=True)
            time.sleep(3.0 * (attempt + 1))

    write_snapshots_gz(ir_path, snaps)
    _atomic_write_jsonl(out_path, rows)
    shard_tel_payload = {
        **shard_tel,
        "shard_id": shard_id,
        "ui_format": ui_format,
        "schema_version": cur_schema,
        "pruner_hash": cur_hash,
        "prompt_hash": cur_prompt_hash,
    }
    tel_path.write_text(json.dumps(shard_tel_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[ac_gxml shard {shard_id:02d}] episodes={ep_count} ir_snapshots={len(snaps)} "
        f"({ir_path.stat().st_size / (1024 * 1024):.1f}MB gz) items={len(rows)} "
        f"(mapped={shard_tel.get('mapped_steps', 0)}/{shard_tel.get('raw_non_wait_steps', 0)} "
        f"drop={shard_tel.get('target_drop_rate', 0.0):.3f})",
        flush=True,
    )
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
    call_share: float = 0.68,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, Any]]:
    """
    Ensures Bucket 1 maintains >=65% valid tool-calling (~68% target) vs <=35% abstention/clarification/direct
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
    meta = rec.get("metadata") or {}
    tools = meta.get("tools")
    if tools is None:
        tools = rec.get("tools")
    tools_norm = tools if isinstance(tools, list) and len(tools) > 0 else None
    if is_sft:
        msgs = rec.get("messages") or []
        key_msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") != "assistant"]
    else:
        key_msgs = rec.get("prompt") or []
    payload = {"messages": key_msgs, "tools": tools_norm}
    return _sha1_hex(json.dumps(payload, sort_keys=True, ensure_ascii=False))


def _record_group_key(rec: Dict[str, Any], is_sft: bool) -> str:
    raw_gk = str((rec.get("metadata") or {}).get("group_key") or "").strip()
    if raw_gk:
        return _canonical_split_group_key(raw_gk)
    return _prompt_fingerprint(rec, is_sft)


def _assign_unified_val_groups(
    record_sets: Sequence[Tuple[Sequence[Dict[str, Any]], bool]],
    val_ratio: float,
    seed: int,
) -> Set[str]:
    """
    Assigns every `group_key` across SFT, RL, and DPO to train or val ONCE (stratified by
    bucket & source) so no group can ever leak across train/val boundaries of different splits.
    """
    group_meta: Dict[str, str] = {}
    for recs, is_sft in record_sets:
        for r in recs:
            gk = _record_group_key(r, is_sft)
            if gk not in group_meta:
                meta = r.get("metadata") or {}
                bkt = str(meta.get("bucket") or "other")
                src = str(meta.get("source") or "other")
                group_meta[gk] = f"{bkt}|{src}"

    by_stratum: Dict[str, List[str]] = collections.defaultdict(list)
    for gk, strat in group_meta.items():
        by_stratum[strat].append(gk)

    rng = random.Random(seed)
    val_groups: Set[str] = set()
    for strat in sorted(by_stratum.keys()):
        gks = sorted(by_stratum[strat])
        rng.shuffle(gks)
        n_val = max(1, int(round(len(gks) * val_ratio))) if len(gks) >= 5 else (1 if len(gks) >= 2 else 0)
        val_groups.update(gks[:n_val])
    return val_groups


def _split_by_group(
    records: Sequence[Dict[str, Any]],
    val_ratio: float,
    seed: int,
    is_sft: bool,
    preset_val_groups: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic group-level train/val split with strict 0 group & 0 prompt fingerprint overlap."""
    by_group: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        gk = _record_group_key(r, is_sft)
        by_group[gk].append(r)

    rng = random.Random(seed)
    if preset_val_groups is not None:
        val_groups = {gk for gk in by_group if gk in preset_val_groups}
    else:
        # Stratify groups by bucket so val preserves exact 30/25/45 mix
        groups_by_bucket: Dict[str, List[str]] = collections.defaultdict(list)
        for gk, grp in by_group.items():
            bkt = str((grp[0].get("metadata") or {}).get("bucket") or "other")
            groups_by_bucket[bkt].append(gk)

        val_groups = set()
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


def _normalize_messages_tool_args(msgs: Any) -> Any:
    if not isinstance(msgs, list):
        return msgs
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
    return fixed_msgs


def _normalize_record_for_miles(rec: Dict[str, Any], is_sft: bool) -> Dict[str, Any]:
    """
    Ensures every assembled record (including records loaded from cached shards) conforms to
    upstream Miles `data.py` & `sft_rollout.py` + LFM2.5/Qwen3 chat-template contracts:
      - `tool_calls[].function.arguments` is always a dict mapping (not a JSON string).
      - RL records carry top-level `tools` when non-empty (consumed by `--tool-key tools`)
        and omit top-level `tools` when empty (so pure T3A prompts get `tools=None`).
      - SFT records carry `metadata["tools"] = tools or None`.
      - RL `t3a_click` / `t3a_long_press` records carry geometric `metadata["acceptable_alts"]`.
    """
    out = dict(rec)
    meta = dict(out.get("metadata") or {})
    if meta.get("group_key"):
        meta["group_key"] = _canonical_split_group_key(str(meta["group_key"]))
    tools = meta.get("tools")
    if isinstance(tools, list) and len(tools) > 0:
        meta["tools"] = tools
        if not is_sft:
            out["tools"] = tools
    else:
        meta["tools"] = None
        out.pop("tools", None)

    msg_key = "messages" if is_sft else "prompt"
    msgs = _normalize_messages_tool_args(out.get(msg_key))
    if isinstance(msgs, list):
        out[msg_key] = msgs

    # Populate geometric `acceptable_alts` on legacy T3A click / long_press RL records (including reused v2 shards);
    # `t3a_gxml_v2` records already compute geometric alts directly from `pruned.elements` during rendering.
    if not is_sft and meta.get("task_type") == "android_t3a" and meta.get("ui_format") != T3A_GXML_UI_FORMAT:
        lbl = out.get("label") if isinstance(out.get("label"), dict) else {}
        act = str(lbl.get("action_type") or "").strip().lower()
        if act in ("click", "long_press") and lbl.get("index") is not None and "acceptable_alts" not in meta:
            prompt_txt = ""
            if isinstance(msgs, list) and msgs and isinstance(msgs[0], dict):
                prompt_txt = str(msgs[0].get("content") or "")
            raw_alts = mine_t3a_geometric_alts(prompt_txt, int(lbl["index"]), action_type=act)
            valid_idx = meta.get("valid_indices")
            if isinstance(valid_idx, list) and valid_idx:
                vset = {int(x) for x in valid_idx}
                raw_alts = [a for a in raw_alts if a["index"] in vset]
            meta["acceptable_alts"] = raw_alts

    # Stamp schema_version / pruner_hash / prompt_hash on android_gxml records & strip top-level tools
    if meta.get("bucket") == "android_gxml" or meta.get("task_type") in ("android_gxml", "commander_xml"):
        meta.setdefault("schema_version", get_gxml_schema_version())
        meta.setdefault("pruner_hash", compute_pruner_hash())
        if meta.get("ui_format") == T3A_GXML_UI_FORMAT:
            meta.setdefault("prompt_hash", get_t3a_prompt_hash())
        else:
            meta.setdefault("prompt_hash", get_prompt_hash())
        meta["tools"] = None
        out.pop("tools", None)

    out["metadata"] = meta
    return out


def _normalize_dpo_record_for_miles(rec: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(rec)
    meta = dict(out.get("metadata") or {})
    if meta.get("group_key"):
        meta["group_key"] = _canonical_split_group_key(str(meta["group_key"]))
    tools = meta.get("tools")
    if isinstance(tools, list) and len(tools) > 0:
        meta["tools"] = tools
        out["tools"] = tools
    else:
        meta["tools"] = None
        out.pop("tools", None)
    out["metadata"] = meta
    out["prompt"] = _normalize_messages_tool_args(out.get("prompt"))
    out["chosen"] = _normalize_messages_tool_args(out.get("chosen"))
    out["rejected"] = _normalize_messages_tool_args(out.get("rejected"))
    return out


def _is_stale_t3a_wait_infeasible(item: Dict[str, Any]) -> bool:
    if item.get("subtype") != "t3a_infeasible":
        return False
    sft_msgs = (item.get("sft") or {}).get("messages") or []
    for m in sft_msgs:
        if isinstance(m, dict) and STALE_T3A_WAIT_MARKER in str(m.get("content") or ""):
            return True
    for r in (item.get("rl") or []):
        for m in (r.get("prompt") or []):
            if isinstance(m, dict) and STALE_T3A_WAIT_MARKER in str(m.get("content") or ""):
                return True
    return False


_T3A_GOAL_LINE_RE = re.compile(
    r"The current user goal/request is:\s*(.*?)\n\nHere is a history of what you have done so far:",
    flags=re.DOTALL,
)


def _extract_t3a_goal_from_prompt(prompt: str) -> str:
    m = _T3A_GOAL_LINE_RE.search(prompt or "")
    return m.group(1).strip() if m else ""


def _refresh_cached_t3a_infeasible_item(item: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    """
    Re-synthesizes legacy cached `t3a_infeasible` items in-place using `t3a_formatter.py`'s
    expanded v2 multi-step app/target/template pools directly on the real `ui_elements_description`
    already embedded in the cached prompt (zero GCS re-download needed).
    Returns `(updated_item, was_refreshed)`.
    """
    if item.get("subtype") != "t3a_infeasible":
        return item, False
    sft = item.get("sft") or {}
    sft_meta = sft.get("metadata") or {}
    if sft_meta.get("infeasible_pool_version") == "v2":
        return item, False

    raw_prompt = ""
    sft_msgs = sft.get("messages") or []
    if sft_msgs and isinstance(sft_msgs[0], dict):
        raw_prompt = str(sft_msgs[0].get("content") or "")
    if not raw_prompt:
        rl_list = item.get("rl") or []
        if rl_list and isinstance(rl_list[0].get("prompt"), list) and rl_list[0]["prompt"]:
            raw_prompt = str(rl_list[0]["prompt"][0].get("content") or "")

    ui_desc = extract_ui_elements_description_from_t3a_prompt(raw_prompt)
    if not ui_desc:
        return item, False

    gk = str(item.get("group_key") or "")
    dk = str(item.get("dedup_key") or "")
    seed_int = int(_sha1_hex(f"{gk}|{dk}|t3a_inf_v2")[:8], 16)
    synth = synthesize_t3a_infeasible_from_ui_desc(ui_desc, rng=random.Random(seed_int), variant=seed_int)
    if synth is None:
        return item, False
    new_prompt, new_resp, new_label, new_goal = synth
    if len(new_prompt) > 60000:
        return item, False

    new_sft_meta = dict(sft_meta)
    new_sft_meta["infeasible_pool_version"] = "v2"
    chk = score_miles_sample(new_resp, new_label, new_sft_meta)
    if chk["score"] < 0.999:
        return item, False

    new_sft = {
        "messages": [
            {"role": "user", "content": new_prompt},
            {"role": "assistant", "content": new_resp},
        ],
        "metadata": new_sft_meta,
    }
    new_rl_list: List[Dict[str, Any]] = []
    for r in (item.get("rl") or []):
        rm = dict(r.get("metadata") or {})
        rm["infeasible_pool_version"] = "v2"
        new_rl_list.append(
            {
                "prompt": [{"role": "user", "content": new_prompt}],
                "label": dict(new_label),
                "metadata": rm,
            }
        )
    if not new_rl_list:
        new_rl_list = [
            {
                "prompt": [{"role": "user", "content": new_prompt}],
                "label": dict(new_label),
                "metadata": dict(new_sft_meta),
            }
        ]

    new_item = dict(item)
    new_item["sft"] = new_sft
    new_item["rl"] = new_rl_list
    new_item["dedup_key"] = _sha1_hex(f"t3a_inf_v2|{new_goal}|{_sha1_hex(ui_desc)[:16]}")
    return new_item, True


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _load_heldout_pkgs() -> Set[str]:
    if not HELDOUT_PKGS_FILE.is_file():
        return set()
    try:
        data = json.loads(HELDOUT_PKGS_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return {str(x).strip() for x in data if str(x).strip()}
    except Exception:
        pass
    return set()


_GXML_GOAL_LINE_RE = re.compile(r"【(?:目标|任务)】([^\n]+)")


def _extract_gxml_goal_from_prompt(prompt: str) -> str:
    m = _GXML_GOAL_LINE_RE.search(prompt or "")
    return m.group(1).strip() if m else ""


def _numeric_stats(values: Sequence[int]) -> Dict[str, Any]:
    if not values:
        return {"count": 0, "min": 0, "p50": 0, "p95": 0, "max": 0, "mean": 0.0}
    s = sorted(int(v) for v in values)
    n = len(s)
    return {
        "count": n,
        "min": s[0],
        "p50": s[n // 2],
        "p95": s[min(n - 1, int(round(0.95 * (n - 1))))],
        "max": s[-1],
        "mean": round(sum(s) / n, 2),
    }


def _shard_has_dpo_pairs(path: Path) -> bool:
    """Returns True if a cached `when2call.jsonl` shard carries at least one DPO preference pair."""
    if not path.is_file():
        return False
    try:
        with path.open("r", encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if isinstance(obj.get("dpo"), list) and len(obj["dpo"]) > 0:
                    return True
    except Exception:
        return False
    return False


def build_smoke_128(records: Sequence[Dict[str, Any]], *, is_sft: bool = False, seed: int = 2026) -> List[Dict[str, Any]]:
    """
    Constructs a stratified 128-row mini smoke set (~38 tool_call / ~32 multi_turn / ~58 android_gxml or android_t3a)
    covering every action type & alignment behavior for rapid 1xL4 Miles validation.
    """
    rng = random.Random(seed)
    msg_key = "messages" if is_sft else "prompt"
    has_gxml = any(str((r.get("metadata") or {}).get("bucket") or "") == "android_gxml" for r in records)
    gui_bucket = "android_gxml" if has_gxml else "android_t3a"
    target_by_bucket = {"tool_call": 38, "multi_turn": 32, gui_bucket: 58}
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
        # For 1xL4 (24GB VRAM) smoke safety, prefer real GUI screens <= 28k chars (~6k tokens)
        if bkt in ("android_t3a", "android_gxml"):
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


def _extract_t3a_summary_ui_blocks(prompt: str) -> Tuple[str, str]:
    s = prompt or ""
    b_pos = s.find(_SUMMARY_BEFORE_MARKER)
    if b_pos < 0:
        return "", ""
    b_start = b_pos + len(_SUMMARY_BEFORE_MARKER)
    a_pos = s.find(_SUMMARY_AFTER_MARKER, b_start)
    if a_pos < 0:
        return "", ""
    before_ui = s[b_start:a_pos]
    a_start = a_pos + len(_SUMMARY_AFTER_MARKER)
    end_pos = s.find(_SUMMARY_ACTION_MARKER, a_start)
    if end_pos < 0:
        return before_ui, ""
    return before_ui, s[a_start:end_pos]


def _compute_gxml_fidelity_metrics(
    sft_rows: Sequence[Dict[str, Any]],
    rl_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Computes UI fidelity telemetry (`ellipsis_truncation_rate`, `cap_hit_rate`, `cjk_leak_rate`) over assembled GUI rows."""
    ui_blocks_total = 0
    ellipsis_blocks = 0
    cap_hit_blocks = 0
    t3a_gxml_rows_total = 0
    t3a_gxml_rows_with_cjk = 0

    def _scan_ui_block(ui_block: str) -> None:
        nonlocal ui_blocks_total, ellipsis_blocks, cap_hit_blocks
        if not ui_block:
            return
        ui_blocks_total += 1
        if "…" in ui_block:
            ellipsis_blocks += 1
        id_seq, _ = extract_gxml_v2_valid_indices(ui_block)
        if len(id_seq) >= RUNTIME_MAX_ITEMS:
            cap_hit_blocks += 1

    for is_sft, rows in ((True, sft_rows), (False, rl_rows)):
        for r in rows:
            meta = r.get("metadata") or {}
            if meta.get("bucket") != "android_gxml" and meta.get("task_type") not in ("android_gxml", "commander_xml"):
                continue
            is_t3a_gxml = str(meta.get("ui_format") or "") == T3A_GXML_UI_FORMAT or (
                str(meta.get("bucket") or "") == "android_gxml"
                and str(meta.get("task_type") or "") in ("android_t3a", "android_t3a_summary")
            )
            msgs = (r.get("messages") if is_sft else r.get("prompt")) or []
            u_txt = ""
            asst_txt = ""
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                if m.get("role") == "user":
                    u_txt = str(m.get("content") or "")
                elif is_sft and m.get("role") == "assistant":
                    asst_txt = str(m.get("content") or "")
            if is_t3a_gxml:
                t3a_gxml_rows_total += 1
                lbl = r.get("label") or {}
                chk_txt = u_txt + "\n" + (asst_txt if is_sft else str(lbl.get("summary") or "") if isinstance(lbl, dict) else "")
                if _CJK_CHAR_RE.search(chk_txt):
                    t3a_gxml_rows_with_cjk += 1
                if str(meta.get("task_type") or "") == "android_t3a_summary":
                    b_ui, a_ui = _extract_t3a_summary_ui_blocks(u_txt)
                    _scan_ui_block(b_ui)
                    _scan_ui_block(a_ui)
                else:
                    _scan_ui_block(extract_ui_elements_description_from_t3a_prompt(u_txt))
            else:
                if "【页面】" in u_txt:
                    _scan_ui_block(u_txt.split("【页面】", 1)[-1])
                elif "【页面XML】" in u_txt:
                    _scan_ui_block(u_txt.split("【页面XML】", 1)[-1])

    return {
        "ui_blocks_audited": ui_blocks_total,
        "ellipsis_truncation_count": ellipsis_blocks,
        "ellipsis_truncation_rate": round(ellipsis_blocks / ui_blocks_total, 4) if ui_blocks_total > 0 else 0.0,
        "cap_hit_count": cap_hit_blocks,
        "cap_hit_rate": round(cap_hit_blocks / ui_blocks_total, 4) if ui_blocks_total > 0 else 0.0,
        "t3a_gxml_rows_audited": t3a_gxml_rows_total,
        "cjk_leak_count": t3a_gxml_rows_with_cjk,
        "cjk_leak_rate": round(t3a_gxml_rows_with_cjk / t3a_gxml_rows_total, 4) if t3a_gxml_rows_total > 0 else 0.0,
    }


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
    cli_args: Optional[Dict[str, Any]] = None,
    gui_format: Optional[str] = None,
    dataset_version: Optional[str] = None,
    eval_verified_report: Optional[str] = None,
    render_telemetry: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Balances buckets to exact target ratios, performs unified group-level split across
    SFT/RL/DPO, builds smoke-128, writes all JSONLs + `stats_and_audit.json` + immutable `manifest.json`.
    Supports both `miles_global_v3` (`android_gxml` Grouped-XML vNext) and legacy `miles_global_v2` (`android_t3a`).
    """
    has_gxml = any(str(it.get("bucket") or "") == "android_gxml" for it in all_items)
    has_t3a_gxml = any(
        str(((it.get("sft") or {}).get("metadata") or {}).get("ui_format") or "") == T3A_GXML_UI_FORMAT
        for it in all_items
        if str(it.get("bucket") or "") == "android_gxml"
    )
    if gui_format is None:
        gui_format = (T3A_GXML_UI_FORMAT if has_t3a_gxml else "grouped_xml") if has_gxml else "t3a"
    gui_bucket = "android_gxml" if gui_format in (T3A_GXML_UI_FORMAT, "grouped_xml") else "android_t3a"
    is_t3a_gxml_v2 = (gui_bucket == "android_gxml") and (gui_format == T3A_GXML_UI_FORMAT or has_t3a_gxml)
    if dataset_version is None:
        dataset_version = "miles_global_v3" if gui_bucket == "android_gxml" else "miles_global_v2"

    if ratios is None:
        ratios = {"tool_call": 0.30, "multi_turn": 0.25, gui_bucket: 0.45}
    else:
        ratios = dict(ratios)
        if gui_bucket == "android_gxml" and "android_gxml" not in ratios and "android_t3a" in ratios:
            ratios["android_gxml"] = ratios.pop("android_t3a")
        elif gui_bucket == "android_t3a" and "android_t3a" not in ratios and "android_gxml" in ratios:
            ratios["android_t3a"] = ratios.pop("android_gxml")

    bucket_order = ("tool_call", "multi_turn", gui_bucket)
    rng = random.Random(seed)

    # Global dedup by `dedup_key` (plus `(prompt, tools)` conflict dedup for `when2call` keeping `pref` priority),
    # defensive filtering of stale wait-infeasible, in-place v2 pool refresh of cached `t3a_infeasible`,
    # legacy APIGen abstain cleanup, and 32k-char cap on cached `apigen_mt` outliers.
    unique_items: List[Dict[str, Any]] = []
    seen_dk: Set[str] = set()
    w2c_fp_to_idx: Dict[str, int] = {}
    stale_wait_inf_filtered = 0
    t3a_inf_refreshed = 0
    apigen_reclassified = 0
    apigen_oversized_filtered = 0
    when2call_conflict_deduped = 0
    for it in all_items:
        if _is_stale_t3a_wait_infeasible(it):
            stale_wait_inf_filtered += 1
            continue
        if it.get("subtype") == "t3a_infeasible":
            it, did_refresh = _refresh_cached_t3a_infeasible_item(it)
            if did_refresh:
                t3a_inf_refreshed += 1
        if it.get("source") == "apigen_mt":
            it, fx = _sanitize_cached_apigen_mt_item(it)
            apigen_reclassified += fx
            sft_r = it.get("sft") or {}
            sft_msgs = sft_r.get("messages") or []
            sft_tools = (sft_r.get("metadata") or {}).get("tools") or []
            apigen_chars = len(json.dumps(sft_msgs, ensure_ascii=False)) + len(json.dumps(sft_tools, ensure_ascii=False))
            if apigen_chars > APIGEN_MT_MAX_SERIALIZED_CHARS:
                apigen_oversized_filtered += 1
                continue
        if it.get("source") == "when2call" and isinstance(it.get("sft"), dict):
            w2c_fp = _prompt_fingerprint(it["sft"], is_sft=True)
            is_pref_it = bool(it.get("dpo")) or "_pref_" in str(it.get("group_key") or "")
            if w2c_fp in w2c_fp_to_idx:
                prev_idx = w2c_fp_to_idx[w2c_fp]
                prev_it = unique_items[prev_idx]
                prev_is_pref = bool(prev_it.get("dpo")) or "_pref_" in str(prev_it.get("group_key") or "")
                if is_pref_it and not prev_is_pref:
                    unique_items[prev_idx] = it
                elif is_pref_it and prev_is_pref and it.get("dpo"):
                    prev_chosen = (prev_it.get("dpo") or [{}])[0].get("chosen") if prev_it.get("dpo") else None
                    for drec in (it.get("dpo") or []):
                        if prev_chosen is None or drec.get("chosen") == prev_chosen:
                            prev_it.setdefault("dpo", []).append(drec)
                when2call_conflict_deduped += 1
                continue
        dk = str(it.get("dedup_key") or "")
        if dk and dk in seen_dk:
            continue
        if dk:
            seen_dk.add(dk)
        if it.get("source") == "when2call" and isinstance(it.get("sft"), dict):
            w2c_fp_to_idx[_prompt_fingerprint(it["sft"], is_sft=True)] = len(unique_items)
        unique_items.append(it)

    # Collect all unique DPO records (e.g. from When2Call `pref`) BEFORE Bucket 1 downsampling
    # so every verified preference pair is preserved in `dpo_train` / `dpo_val`.
    dpo_all_records: List[Dict[str, Any]] = []
    seen_dpo_sig: Set[str] = set()
    for it in unique_items:
        for drec in (it.get("dpo") or []):
            norm_d = _normalize_dpo_record_for_miles(drec)
            sig = _sha1_hex(
                json.dumps(
                    {"p": norm_d.get("prompt"), "c": norm_d.get("chosen"), "r": norm_d.get("rejected")},
                    sort_keys=True,
                    ensure_ascii=False,
                )
            )
            if sig not in seen_dpo_sig:
                seen_dpo_sig.add(sig)
                dpo_all_records.append(norm_d)

    # Partition by bucket
    raw_by_bucket: Dict[str, List[Dict[str, Any]]] = {b: [] for b in bucket_order}
    for it in unique_items:
        bkt = str(it.get("bucket") or "")
        if bkt in raw_by_bucket:
            raw_by_bucket[bkt].append(it)

    # Balance Bucket 1 internally (~68% call / ~32% align so post-split stays >=65% call, <=35% align)
    raw_by_bucket["tool_call"] = _balance_bucket1_call_vs_align(raw_by_bucket["tool_call"], call_share=0.68, rng=rng)

    # Enforce Bucket 3 internal composition:
    #   - android_t3a & t3a_gxml_v2: ~92% real actions / <=2% infeasible (~1.9% target) / ~6% summary
    #   - legacy v1compat android_gxml: ~98.1% real actions (incl. terminate(done)) / <=2% infeasible (~1.9% target)
    if gui_bucket == "android_t3a":
        b3_real = [x for x in raw_by_bucket["android_t3a"] if x["subtype"] not in ("t3a_infeasible", "t3a_summary")]
        b3_inf = [x for x in raw_by_bucket["android_t3a"] if x["subtype"] == "t3a_infeasible"]
        b3_sum = [x for x in raw_by_bucket["android_t3a"] if x["subtype"] == "t3a_summary"]
        if b3_real:
            max_sum = int(round(len(b3_real) * (0.06 / 0.92)))
            b3_sum = _stratified_sample_items(b3_sum, max_sum, rng) if len(b3_sum) > max_sum else b3_sum
            non_inf_n = len(b3_real) + len(b3_sum)
            max_inf = int(non_inf_n * (0.019 / 0.981))
            if b3_inf and max_inf == 0 and non_inf_n >= 50:
                max_inf = 1
            b3_inf = _stratified_sample_items(b3_inf, max_inf, rng) if len(b3_inf) > max_inf else b3_inf
            raw_by_bucket["android_t3a"] = b3_real + b3_inf + b3_sum
    else:
        b3_inf = [x for x in raw_by_bucket["android_gxml"] if x["subtype"] in ("t3a_infeasible", "gxml_infeasible")]
        b3_sum = [x for x in raw_by_bucket["android_gxml"] if x["subtype"] in ("t3a_summary", "gxml_summary")]
        b3_real = [
            x
            for x in raw_by_bucket["android_gxml"]
            if x["subtype"] not in ("t3a_infeasible", "gxml_infeasible", "t3a_summary", "gxml_summary")
        ]
        if b3_real:
            if b3_sum:
                max_sum = int(round(len(b3_real) * (0.06 / 0.92)))
                b3_sum = _stratified_sample_items(b3_sum, max_sum, rng) if len(b3_sum) > max_sum else b3_sum
            non_inf_n = len(b3_real) + len(b3_sum)
            # Keep infeasible strictly <= 2.0% of the android_gxml bucket (target ~1.9%)
            max_inf = int(non_inf_n * (0.019 / 0.981))
            if b3_inf and max_inf == 0 and non_inf_n >= 50:
                max_inf = 1
            b3_inf = _stratified_sample_items(b3_inf, max_inf, rng) if len(b3_inf) > max_inf else b3_inf
            raw_by_bucket["android_gxml"] = b3_real + b3_inf + b3_sum

    # --- 1. SFT Assembly (1 SFT row per item, deduped on canonical `(prompt, tools)`) ---
    sft_avail = {k: len(v) for k, v in raw_by_bucket.items()}
    sft_targets = _compute_ratio_targets(sft_avail, ratios, max_total=max_sft_total)
    sft_all_records: List[Dict[str, Any]] = []
    seen_sft_fp: Set[str] = set()
    for bkt in bucket_order:
        sampled_items = _stratified_sample_items(raw_by_bucket[bkt], sft_targets[bkt], rng)
        for it in sampled_items:
            if it.get("sft"):
                norm_sft = _normalize_record_for_miles(it["sft"], is_sft=True)
                sfp = _prompt_fingerprint(norm_sft, is_sft=True)
                if sfp not in seen_sft_fp:
                    seen_sft_fp.add(sfp)
                    sft_all_records.append(norm_sft)

    # --- 2. RL Assembly (expanded decision turns per item) ---
    rl_pool_by_bucket: Dict[str, List[Dict[str, Any]]] = {b: [] for b in bucket_order}
    for bkt in bucket_order:
        for it in raw_by_bucket[bkt]:
            for r in (it.get("rl") or []):
                rl_pool_by_bucket[bkt].append(r)

    # Re-balance Bucket 1 RL call vs align (~68/32 so post-split stays >=65% call / <=35% align)
    b1_rl_call = [r for r in rl_pool_by_bucket["tool_call"] if r["label"].get("expected_behavior") == "call"]
    b1_rl_align = [r for r in rl_pool_by_bucket["tool_call"] if r["label"].get("expected_behavior") != "call"]
    if b1_rl_call and b1_rl_align:
        max_al = int(round(len(b1_rl_call) * (0.32 / 0.68)))
        if len(b1_rl_align) > max_al:
            al_wrapped = [{"subtype": (r.get("metadata") or {}).get("subtype", "other"), "rec": r} for r in b1_rl_align]
            b1_rl_align = [x["rec"] for x in _stratified_sample_items(al_wrapped, max_al, rng)]
        else:
            max_cl = int(round(len(b1_rl_align) * (0.68 / 0.32)))
            if len(b1_rl_call) > max_cl:
                cl_wrapped = [{"subtype": (r.get("metadata") or {}).get("subtype", "other"), "rec": r} for r in b1_rl_call]
                b1_rl_call = [x["rec"] for x in _stratified_sample_items(cl_wrapped, max_cl, rng)]
        rl_pool_by_bucket["tool_call"] = b1_rl_call + b1_rl_align

    rl_avail = {k: len(v) for k, v in rl_pool_by_bucket.items()}
    rl_targets = _compute_ratio_targets(rl_avail, ratios, max_total=max_rl_total)
    rl_all_records: List[Dict[str, Any]] = []
    seen_rl_fp: Set[str] = set()
    for bkt in bucket_order:
        pool_items = [{"subtype": (r.get("metadata") or {}).get("subtype", "other"), "rec": r} for r in rl_pool_by_bucket[bkt]]
        sampled = _stratified_sample_items(pool_items, rl_targets[bkt], rng)
        for x in sampled:
            norm_rl = _normalize_record_for_miles(x["rec"], is_sft=False)
            rfp = _prompt_fingerprint(norm_rl, is_sft=False)
            if rfp not in seen_rl_fp:
                seen_rl_fp.add(rfp)
                rl_all_records.append(norm_rl)

    # --- 3. Unified Group-Level Train/Val Split Across SFT, RL & DPO (0 Cross-Split Leakage) ---
    unified_val_groups = _assign_unified_val_groups(
        [
            (sft_all_records, True),
            (rl_all_records, False),
            (dpo_all_records, False),
        ],
        val_ratio=val_ratio,
        seed=seed,
    )
    sft_train, sft_val = _split_by_group(sft_all_records, val_ratio=val_ratio, seed=seed, is_sft=True, preset_val_groups=unified_val_groups)
    rl_train, rl_val = _split_by_group(rl_all_records, val_ratio=val_ratio, seed=seed + 1, is_sft=False, preset_val_groups=unified_val_groups)
    dpo_train, dpo_val = _split_by_group(dpo_all_records, val_ratio=val_ratio, seed=seed + 4, is_sft=False, preset_val_groups=unified_val_groups)

    # Enforce strict global prompt-fingerprint separation between ALL train sets and ALL val sets
    all_val_fps = (
        {_prompt_fingerprint(r, True) for r in sft_val}
        | {_prompt_fingerprint(r, False) for r in rl_val}
        | {_prompt_fingerprint(r, False) for r in dpo_val}
    )
    sft_train = [r for r in sft_train if _prompt_fingerprint(r, True) not in all_val_fps]
    rl_train = [r for r in rl_train if _prompt_fingerprint(r, False) not in all_val_fps]
    dpo_train = [r for r in dpo_train if _prompt_fingerprint(r, False) not in all_val_fps]

    sft_smoke_128 = build_smoke_128(sft_train, is_sft=True, seed=seed + 3)
    rl_smoke_128 = build_rl_smoke_128(rl_train, seed=seed + 2)

    # Write final JSONL outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    output_tables: List[Tuple[str, List[Dict[str, Any]]]] = [
        ("sft_train", sft_train),
        ("sft_val", sft_val),
        ("sft_smoke_128", sft_smoke_128),
        ("rl_train", rl_train),
        ("rl_val", rl_val),
        ("rl_smoke_128", rl_smoke_128),
        ("dpo_train", dpo_train),
        ("dpo_val", dpo_val),
    ]
    file_manifest: Dict[str, Dict[str, Any]] = {}
    for key, rows in output_tables:
        p = out_dir / f"{key}.jsonl"
        _atomic_write_jsonl(p, rows)
        file_manifest[key] = {
            "filename": p.name,
            "rows": len(rows),
            "bytes": p.stat().st_size,
            "sha256": _file_sha256(p),
        }

    # Audit & health metric calculations
    sft_train_fps = {_prompt_fingerprint(r, True) for r in sft_train}
    sft_val_fps = {_prompt_fingerprint(r, True) for r in sft_val}
    rl_train_fps = {_prompt_fingerprint(r, False) for r in rl_train}
    rl_val_fps = {_prompt_fingerprint(r, False) for r in rl_val}
    dpo_train_fps = {_prompt_fingerprint(r, False) for r in dpo_train}
    dpo_val_fps = {_prompt_fingerprint(r, False) for r in dpo_val}

    zero_overlap_gates = {
        "sft_train_val_prompt_overlap": len(sft_train_fps & sft_val_fps),
        "rl_train_val_prompt_overlap": len(rl_train_fps & rl_val_fps),
        "dpo_train_val_prompt_overlap": len(dpo_train_fps & dpo_val_fps),
        "dpo_train_vs_sft_rl_val_overlap": len(dpo_train_fps & (sft_val_fps | rl_val_fps)),
        "dpo_val_vs_sft_rl_train_overlap": len(dpo_val_fps & (sft_train_fps | rl_train_fps)),
        "sft_rl_cross_train_val_overlap": len((sft_train_fps & rl_val_fps) | (rl_train_fps & sft_val_fps)),
    }
    zero_overlap_gates["all_zero"] = all(v == 0 for v in zero_overlap_gates.values())

    def _dist(recs: Sequence[Dict[str, Any]], key: str) -> Dict[str, int]:
        return dict(collections.Counter(str((r.get("metadata") or {}).get(key) or "unknown") for r in recs))

    def _pcts(counts: Dict[str, int]) -> Dict[str, float]:
        tot = sum(counts.values()) or 1
        return {k: round(100.0 * v / tot, 2) for k, v in sorted(counts.items())}

    # Parallel share across Bucket 1 (tool_call) + Bucket 2 (multi_turn)
    sft_tool_mt = [r for r in sft_train if (r.get("metadata") or {}).get("bucket") in ("tool_call", "multi_turn")]
    sft_par_cnt = sum(
        1
        for r in sft_tool_mt
        if any(
            isinstance(m, dict)
            and m.get("role") == "assistant"
            and isinstance(m.get("tool_calls"), list)
            and len(m["tool_calls"]) >= 2
            for m in (r.get("messages") or [])
        )
    )
    parallel_share_sft = round(100.0 * sft_par_cnt / len(sft_tool_mt), 2) if sft_tool_mt else 0.0

    rl_tool_mt = [r for r in rl_train if (r.get("metadata") or {}).get("bucket") in ("tool_call", "multi_turn")]
    rl_par_cnt = sum(
        1
        for r in rl_tool_mt
        if (r.get("label") or {}).get("expected_behavior") == "call"
        and len((r.get("label") or {}).get("tool_calls") or []) >= 2
    )
    parallel_share_rl = round(100.0 * rl_par_cnt / len(rl_tool_mt), 2) if rl_tool_mt else 0.0

    # Bucket 1 call vs non-call share
    b1_sft = [r for r in sft_train if (r.get("metadata") or {}).get("bucket") == "tool_call"]
    b1_sft_calls = sum(
        1
        for r in b1_sft
        if any(
            isinstance(m, dict) and m.get("role") == "assistant" and bool(m.get("tool_calls"))
            for m in (r.get("messages") or [])
        )
    )
    bucket1_call_share_sft = round(100.0 * b1_sft_calls / len(b1_sft), 2) if b1_sft else 0.0

    b1_rl = [r for r in rl_train if (r.get("metadata") or {}).get("bucket") == "tool_call"]
    b1_rl_calls = sum(1 for r in b1_rl if (r.get("label") or {}).get("expected_behavior") == "call")
    bucket1_call_share_rl = round(100.0 * b1_rl_calls / len(b1_rl), 2) if b1_rl else 0.0

    # Multi-turn source diversity
    mt_sft = [r for r in sft_train if (r.get("metadata") or {}).get("bucket") == "multi_turn"]
    mt_rl = [r for r in rl_train if (r.get("metadata") or {}).get("bucket") == "multi_turn"]
    mt_source_share_sft = _pcts(_dist(mt_sft, "source")) if mt_sft else {}
    mt_source_share_rl = _pcts(_dist(mt_rl, "source")) if mt_rl else {}

    # T3A infeasible %, stale-wait check, and click/long_press geometric alts coverage
    # Covers BOTH legacy `android_t3a` (v2) AND `t3a_gxml_v2` (v3, `bucket="android_gxml"`).
    def _is_t3a_record(r: Dict[str, Any]) -> bool:
        m = r.get("metadata") or {}
        return (
            m.get("bucket") == "android_t3a"
            or m.get("ui_format") == T3A_GXML_UI_FORMAT
            or m.get("task_type") in ("android_t3a", "android_t3a_summary")
        )

    t3a_sft = [r for r in sft_train if _is_t3a_record(r)]
    t3a_sft_inf = sum(1 for r in t3a_sft if (r.get("metadata") or {}).get("subtype") == "t3a_infeasible")
    t3a_infeasible_pct = round(100.0 * t3a_sft_inf / len(t3a_sft), 2) if t3a_sft else 0.0

    t3a_rl = [r for r in rl_train if _is_t3a_record(r)]
    t3a_rl_inf = sum(1 for r in t3a_rl if (r.get("metadata") or {}).get("subtype") == "t3a_infeasible")
    t3a_infeasible_pct_rl = round(100.0 * t3a_rl_inf / len(t3a_rl), 2) if t3a_rl else 0.0

    t3a_rl_clicks = [
        r for r in t3a_rl if (r.get("metadata") or {}).get("subtype") in ("t3a_click", "t3a_long_press")
    ]
    t3a_rl_clicks_with_alts = sum(
        1 for r in t3a_rl_clicks if len((r.get("metadata") or {}).get("acceptable_alts") or []) >= 1
    )
    t3a_click_alts_coverage_pct = (
        round(100.0 * t3a_rl_clicks_with_alts / len(t3a_rl_clicks), 2) if t3a_rl_clicks else 0.0
    )

    t3a_inf_goals_sft: Set[str] = set()
    for r in (sft_train + sft_val):
        if (r.get("metadata") or {}).get("subtype") == "t3a_infeasible":
            msgs = r.get("messages") or []
            if msgs and isinstance(msgs[0], dict):
                g = _extract_t3a_goal_from_prompt(str(msgs[0].get("content") or ""))
                if g:
                    t3a_inf_goals_sft.add(g)
    t3a_inf_goals_rl: Set[str] = set()
    for r in (rl_train + rl_val):
        if (r.get("metadata") or {}).get("subtype") == "t3a_infeasible":
            p_msgs = r.get("prompt") or []
            if p_msgs and isinstance(p_msgs[0], dict):
                g = _extract_t3a_goal_from_prompt(str(p_msgs[0].get("content") or ""))
                if g:
                    t3a_inf_goals_rl.add(g)
    t3a_infeasible_unique_goals = len(t3a_inf_goals_sft | t3a_inf_goals_rl)

    stale_wait_in_outputs = sum(
        1
        for r in (sft_train + sft_val)
        if (r.get("metadata") or {}).get("subtype") == "t3a_infeasible"
        and any(STALE_T3A_WAIT_MARKER in str(m.get("content") or "") for m in (r.get("messages") or []) if isinstance(m, dict))
    ) + sum(
        1
        for r in (rl_train + rl_val)
        if (r.get("metadata") or {}).get("subtype") == "t3a_infeasible"
        and any(STALE_T3A_WAIT_MARKER in str(m.get("content") or "") for m in (r.get("prompt") or []) if isinstance(m, dict))
    )

    # Grouped-XML vNext (`android_gxml`, both `t3a_gxml_v2` & legacy `v1compat`) infeasible %, summary %, alts & compression stats
    gxml_sft = [r for r in sft_train if (r.get("metadata") or {}).get("bucket") == "android_gxml"]
    gxml_sft_inf = sum(
        1 for r in gxml_sft if (r.get("metadata") or {}).get("subtype") in ("t3a_infeasible", "gxml_infeasible")
    )
    gxml_sft_sum = sum(
        1 for r in gxml_sft if (r.get("metadata") or {}).get("subtype") in ("t3a_summary", "gxml_summary")
    )
    gxml_infeasible_pct = round(100.0 * gxml_sft_inf / len(gxml_sft), 2) if gxml_sft else 0.0
    gxml_summary_pct = round(100.0 * gxml_sft_sum / len(gxml_sft), 2) if gxml_sft else 0.0

    gxml_rl = [r for r in rl_train if (r.get("metadata") or {}).get("bucket") == "android_gxml"]
    gxml_rl_inf = sum(
        1 for r in gxml_rl if (r.get("metadata") or {}).get("subtype") in ("t3a_infeasible", "gxml_infeasible")
    )
    gxml_rl_sum = sum(
        1 for r in gxml_rl if (r.get("metadata") or {}).get("subtype") in ("t3a_summary", "gxml_summary")
    )
    gxml_infeasible_pct_rl = round(100.0 * gxml_rl_inf / len(gxml_rl), 2) if gxml_rl else 0.0
    gxml_summary_pct_rl = round(100.0 * gxml_rl_sum / len(gxml_rl), 2) if gxml_rl else 0.0

    gxml_rl_clicks = [
        r
        for r in gxml_rl
        if (r.get("metadata") or {}).get("subtype") in ("t3a_click", "t3a_long_press", "gxml_click_id", "gxml_long_press")
    ]
    gxml_rl_clicks_with_alts = sum(
        1
        for r in gxml_rl_clicks
        if len((r.get("metadata") or {}).get("acceptable_alt_ids") or []) >= 1
        or len((r.get("metadata") or {}).get("acceptable_alts") or []) >= 1
    )
    gxml_click_alts_coverage_pct = (
        round(100.0 * gxml_rl_clicks_with_alts / len(gxml_rl_clicks), 2) if gxml_rl_clicks else 0.0
    )

    gxml_inf_goals: Set[str] = set()
    for r in (sft_train + sft_val):
        rm = r.get("metadata") or {}
        if rm.get("bucket") == "android_gxml" and rm.get("subtype") in ("t3a_infeasible", "gxml_infeasible"):
            for m in (r.get("messages") or []):
                if isinstance(m, dict) and m.get("role") == "user":
                    u_c = str(m.get("content") or "")
                    g = _extract_t3a_goal_from_prompt(u_c) or _extract_gxml_goal_from_prompt(u_c)
                    if g:
                        gxml_inf_goals.add(g)
    for r in (rl_train + rl_val):
        rm = r.get("metadata") or {}
        if rm.get("bucket") == "android_gxml" and rm.get("subtype") in ("t3a_infeasible", "gxml_infeasible"):
            for m in (r.get("prompt") or []):
                if isinstance(m, dict) and m.get("role") == "user":
                    u_c = str(m.get("content") or "")
                    g = _extract_t3a_goal_from_prompt(u_c) or _extract_gxml_goal_from_prompt(u_c)
                    if g:
                        gxml_inf_goals.add(g)

    gui_rl_records = gxml_rl if gui_bucket == "android_gxml" else t3a_rl
    gui_prompt_chars: List[int] = []
    gui_est_toks: List[int] = []
    for r in gui_rl_records:
        meta = r.get("metadata") or {}
        if "prompt_chars" in meta and "est_tokens" in meta:
            gui_prompt_chars.append(int(meta["prompt_chars"]))
            gui_est_toks.append(int(meta["est_tokens"]))
        else:
            ptxt = "".join(str(m.get("content") or "") for m in (r.get("prompt") or []) if isinstance(m, dict))
            gui_prompt_chars.append(len(ptxt))
            gui_est_toks.append(est_tok(ptxt))

    apigen_abstain_train = sum(
        1
        for r in rl_train
        if (r.get("metadata") or {}).get("source") == "apigen_mt"
        and (r.get("label") or {}).get("expected_behavior") == "abstain"
    )
    apigen_abstain_total = apigen_abstain_train + sum(
        1
        for r in rl_val
        if (r.get("metadata") or {}).get("source") == "apigen_mt"
        and (r.get("label") or {}).get("expected_behavior") == "abstain"
    )

    gxml_schema_ver = get_gxml_schema_version()
    gxml_pruner_hash = compute_pruner_hash()
    gxml_prompt_hash = get_t3a_prompt_hash() if is_t3a_gxml_v2 else get_prompt_hash()
    ui_format_val = T3A_GXML_UI_FORMAT if is_t3a_gxml_v2 else ("v1compat_gxml_v2" if gui_bucket == "android_gxml" else "t3a_full")
    fidelity_metrics = _compute_gxml_fidelity_metrics(sft_train + sft_val, rl_train + rl_val)
    target_drop_rate = render_telemetry.get("target_drop_rate") if isinstance(render_telemetry, dict) else None

    health_metrics = {
        "gui_format": gui_format,
        "ui_format": ui_format_val,
        "gui_bucket": gui_bucket,
        "schema_version": gxml_schema_ver if gui_bucket == "android_gxml" else "miles_global_v2",
        "pruner_hash": gxml_pruner_hash if gui_bucket == "android_gxml" else None,
        "prompt_hash": gxml_prompt_hash if gui_bucket == "android_gxml" else None,
        "target_drop_rate": target_drop_rate,
        "ellipsis_truncation_rate": fidelity_metrics["ellipsis_truncation_rate"],
        "cap_hit_rate": fidelity_metrics["cap_hit_rate"],
        "cjk_leak_rate": fidelity_metrics["cjk_leak_rate"],
        "fidelity_metrics": fidelity_metrics,
        "render_telemetry": render_telemetry,
        "parallel_share_sft": parallel_share_sft,
        "parallel_share_rl": parallel_share_rl,
        "bucket1_call_share_sft": bucket1_call_share_sft,
        "bucket1_call_share_rl": bucket1_call_share_rl,
        "mt_source_share_sft": mt_source_share_sft,
        "mt_source_share_rl": mt_source_share_rl,
        "t3a_infeasible_pct": t3a_infeasible_pct,
        "t3a_infeasible_pct_rl": t3a_infeasible_pct_rl,
        "t3a_infeasible_unique_goals": t3a_infeasible_unique_goals,
        "t3a_infeasible_unique_goals_sft": len(t3a_inf_goals_sft),
        "t3a_infeasible_unique_goals_rl": len(t3a_inf_goals_rl),
        "t3a_stale_wait_infeasible_count": stale_wait_in_outputs,
        "t3a_click_alts_coverage_pct": t3a_click_alts_coverage_pct,
        "gxml_infeasible_pct": gxml_infeasible_pct,
        "gxml_infeasible_pct_rl": gxml_infeasible_pct_rl,
        "gxml_infeasible_unique_goals": len(gxml_inf_goals),
        "gxml_summary_pct": gxml_summary_pct,
        "gxml_summary_pct_rl": gxml_summary_pct_rl,
        "gxml_click_alts_coverage_pct": gxml_click_alts_coverage_pct,
        "gui_prompt_char_stats": _numeric_stats(gui_prompt_chars),
        "gui_est_tok_stats": _numeric_stats(gui_est_toks),
        "apigen_abstain_count": apigen_abstain_train,
        "apigen_abstain_count_total": apigen_abstain_total,
        "dpo_train_count": len(dpo_train),
        "dpo_val_count": len(dpo_val),
        "zero_overlap_gates": zero_overlap_gates,
    }

    sft_bkt_counts = _dist(sft_train, "bucket")
    rl_bkt_counts = _dist(rl_train, "bucket")
    smoke_bkt_counts = _dist(rl_smoke_128, "bucket")

    audit = {
        "dataset_version": dataset_version,
        "gui_format": gui_format,
        "ui_format": ui_format_val,
        "schema_version": gxml_schema_ver if gui_bucket == "android_gxml" else "miles_global_v2",
        "pruner_hash": gxml_pruner_hash if gui_bucket == "android_gxml" else None,
        "prompt_hash": gxml_prompt_hash if gui_bucket == "android_gxml" else None,
        "counts": {
            "raw_unique_items_by_bucket": sft_avail,
            "raw_rl_pool_by_bucket": rl_avail,
            "raw_dpo_pool": len(dpo_all_records),
            "stale_t3a_wait_infeasible_filtered": stale_wait_inf_filtered,
            "t3a_infeasible_refreshed": t3a_inf_refreshed,
            "apigen_stale_abstain_reclassified": apigen_reclassified,
            "apigen_oversized_filtered": apigen_oversized_filtered,
            "when2call_conflict_deduped": when2call_conflict_deduped,
            "sft_train": len(sft_train),
            "sft_val": len(sft_val),
            "sft_smoke_128": len(sft_smoke_128),
            "rl_train": len(rl_train),
            "rl_val": len(rl_val),
            "rl_smoke_128": len(rl_smoke_128),
            "dpo_train": len(dpo_train),
            "dpo_val": len(dpo_val),
        },
        "sft_train_bucket_counts": sft_bkt_counts,
        "sft_train_bucket_pct": _pcts(sft_bkt_counts),
        "sft_train_sources": _dist(sft_train, "source"),
        "sft_train_subtypes": _dist(sft_train, "subtype"),
        "rl_train_bucket_counts": rl_bkt_counts,
        "rl_train_bucket_pct": _pcts(rl_bkt_counts),
        "rl_train_sources": _dist(rl_train, "source"),
        "rl_train_subtypes": _dist(rl_train, "subtype"),
        "dpo_train_subtypes": _dist(dpo_train, "subtype"),
        "rl_smoke_128_bucket_counts": smoke_bkt_counts,
        "rl_smoke_128_bucket_pct": _pcts(smoke_bkt_counts),
        "rl_smoke_128_subtypes": _dist(rl_smoke_128, "subtype"),
        "health_metrics": health_metrics,
        "audit_gates": {
            **zero_overlap_gates,
            "leak_guard_index": leak_guard_stats or {},
        },
    }
    (out_dir / "stats_and_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    eval_verified_report_str = str(eval_verified_report).strip() if eval_verified_report else ""
    eval_verified_flag = bool(eval_verified_report_str)
    manifest: Dict[str, Any] = {
        "dataset_version": dataset_version,
        "gui_format": gui_format,
        "ui_format": ui_format_val,
        "schema_version": gxml_schema_ver if gui_bucket == "android_gxml" else "miles_global_v2",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _get_git_commit(),
        "eval_verified": eval_verified_flag,
        "eval_verified_report": eval_verified_report_str if eval_verified_flag else None,
        "eval_verified_pruner_hash": (
            (gxml_pruner_hash if gui_bucket == "android_gxml" else None) if eval_verified_flag else None
        ),
        "target_drop_rate": target_drop_rate,
        "ellipsis_truncation_rate": fidelity_metrics["ellipsis_truncation_rate"],
        "cap_hit_rate": fidelity_metrics["cap_hit_rate"],
        "cjk_leak_rate": fidelity_metrics["cjk_leak_rate"],
        "render_telemetry": render_telemetry,
        "config": {
            "ratios": ratios,
            "val_ratio": val_ratio,
            "seed": seed,
            "max_sft_total": max_sft_total,
            "max_rl_total": max_rl_total,
            "cli_args": cli_args or {},
        },
        "files": file_manifest,
        "health_metrics": health_metrics,
        "leak_guard_index": leak_guard_stats or {},
    }
    if gui_bucket == "android_gxml":
        manifest["pruner_hash"] = gxml_pruner_hash
        manifest["prompt_hash"] = gxml_prompt_hash
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return audit


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _find_reusable_shard(filename: str, reuse_dirs: Sequence[Path]) -> Optional[Path]:
    for rdir in reuse_dirs:
        p = rdir / filename
        if p.is_file():
            return p
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build pure open-source multi-task Miles dataset (miles_global_v3 Grouped-XML vNext default; v2 T3A legacy)."
    )
    ap.add_argument(
        "--version",
        choices=("v2", "v3"),
        default="v3",
        help="Dataset version: v3 (Grouped-XML vNext, default) or v2 (legacy T3A)",
    )
    ap.add_argument(
        "--gui-format",
        choices=("t3a_gxml_v2", "grouped_xml", "t3a"),
        default=None,
        help="Bucket 3 GUI format (defaults to t3a_gxml_v2 for v3, t3a for v2; grouped_xml = legacy v1compat)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to data/miles_global_v3 for v3, data/miles_global_v2 for v2)",
    )
    ap.add_argument(
        "--raw-ir-dir",
        type=Path,
        default=DEFAULT_RAW_IR_DIR,
        help="Directory for persisted canonical RawUiSnapshot IR shards (`ac_ir_00..19.jsonl.gz`)",
    )
    ap.add_argument(
        "--reuse-shards-dir",
        type=Path,
        action="append",
        default=None,
        help="Read-only shard dir(s) to reuse Bucket 1/2 (and v2 T3A) shards from; repeatable. "
        "For v3, defaults to [miles_global_v2/shards, miles_global_v1/shards] if present.",
    )
    ap.add_argument("--ac-shards", type=str, default="0-19", help='AndroidControl shards: "0-19", "0,1", or "none"')
    ap.add_argument("--ac-workers", type=int, default=5, help="Concurrent GCS workers for AndroidControl shards")
    ap.add_argument("--ac-max-episodes-per-shard", type=int, default=0, help="Debug cap per shard (0=full)")
    ap.add_argument("--skip-toolace", action="store_true")
    ap.add_argument("--skip-when2call", action="store_true")
    ap.add_argument("--skip-apigen-mt", action="store_true")
    ap.add_argument(
        "--include-toucan",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include public Agent-Ark/Toucan-1.5M MCP trajectories (default: True)",
    )
    ap.add_argument("--toucan-max-rows", type=int, default=10000, help="Max curated Toucan-1.5M rows to include")
    ap.add_argument("--include-xlam", action="store_true", help="Include Salesforce/xlam-function-calling-60k if HF_TOKEN set")
    ap.add_argument("--xlam-max-rows", type=int, default=12000)
    ap.add_argument("--ratio-tool", type=float, default=0.30)
    ap.add_argument("--ratio-mt", type=float, default=0.25)
    ap.add_argument("--ratio-t3a", type=float, default=0.45, help="Legacy alias for --ratio-gui")
    ap.add_argument("--ratio-gui", type=float, default=None, help="Bucket 3 (GUI) ratio (overrides --ratio-t3a)")
    ap.add_argument("--max-sft-total", type=int, default=0)
    ap.add_argument("--max-rl-total", type=int, default=0)
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--force", action="store_true", help="Force re-fetch ignoring all cached shards")
    ap.add_argument(
        "--force-ac-ir",
        action="store_true",
        help="Force Option B re-extraction of ONLY AndroidControl raw_ui_ir + ac_gxml shards without re-downloading Bucket 1/2 HF datasets",
    )
    ap.add_argument(
        "--eval-verified-report",
        type=str,
        default=None,
        help="Path to single-variable eval report verifying this pruner_hash; sets manifest eval_verified=True",
    )
    args = ap.parse_args(argv)

    gui_format = args.gui_format or (T3A_GXML_UI_FORMAT if args.version == "v3" else "t3a")
    gui_bucket = "android_gxml" if gui_format in (T3A_GXML_UI_FORMAT, "grouped_xml") else "android_t3a"
    dataset_version = f"miles_global_{args.version}"
    out_dir: Path = args.out_dir or (DEFAULT_OUT_DIR_V3 if args.version == "v3" else DEFAULT_OUT_DIR_V2)

    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    reuse_dirs: List[Path] = []
    if args.reuse_shards_dir:
        for rd in args.reuse_shards_dir:
            if rd.is_dir():
                reuse_dirs.append(rd)
            else:
                print(f"[warn] --reuse-shards-dir not found: {rd}; skipping", flush=True)
    elif args.version == "v3":
        for cand in (DEFAULT_OUT_DIR_V2 / "shards", HERE / "data" / "miles_global_v1" / "shards"):
            if cand.is_dir() and cand.resolve() != shard_dir.resolve():
                reuse_dirs.append(cand)

    t0 = time.time()
    guards = load_global_leak_guards()
    heldout_pkgs = _load_heldout_pkgs()
    eff_init_prompt_hash = get_t3a_prompt_hash() if gui_format == T3A_GXML_UI_FORMAT else get_prompt_hash()
    print(
        f"[init] version={dataset_version} gui_format={gui_format} out_dir={out_dir} "
        f"schema={get_gxml_schema_version()} pruner_hash={compute_pruner_hash()} "
        f"prompt_hash={eff_init_prompt_hash} "
        f"heldout_pkgs={len(heldout_pkgs)} reuse_dirs={[str(d) for d in reuse_dirs]}",
        flush=True,
    )
    print(f"[guards] loaded anti-leakage index: {guards.stats()}", flush=True)

    all_items: List[Dict[str, Any]] = []

    if not args.skip_toolace:
        local_toolace = shard_dir / "toolace.jsonl"
        reused_toolace = _find_reusable_shard("toolace.jsonl", reuse_dirs)
        if (not args.force) and (not local_toolace.is_file()) and reused_toolace:
            rows = _read_jsonl(reused_toolace)
            print(f"[toolace] reused {len(rows)} rows from {reused_toolace}", flush=True)
            all_items.extend(rows)
        else:
            all_items.extend(fetch_and_clean_toolace(local_toolace, guards, force=args.force))

    # Never reuse stale v1 `when2call.jsonl` (which discarded `rejected_response` DPO pairs);
    # safely reuse v2+ `when2call.jsonl` only if verified to contain DPO pairs.
    if not args.skip_when2call:
        local_w2c = shard_dir / "when2call.jsonl"
        reused_w2c = None
        if args.version == "v3":
            for rdir in reuse_dirs:
                cand = rdir / "when2call.jsonl"
                if _shard_has_dpo_pairs(cand):
                    reused_w2c = cand
                    break
        if (not args.force) and (not local_w2c.is_file()) and reused_w2c:
            rows = _read_jsonl(reused_w2c)
            print(f"[when2call] reused {len(rows)} rows (with DPO pairs) from {reused_w2c}", flush=True)
            all_items.extend(rows)
        else:
            all_items.extend(fetch_and_clean_when2call(local_w2c, guards, force=args.force))

    if args.include_toucan:
        local_toucan = shard_dir / "toucan.jsonl"
        reused_toucan = _find_reusable_shard("toucan.jsonl", reuse_dirs) if args.version == "v3" else None
        if (not args.force) and (not local_toucan.is_file()) and reused_toucan:
            rows = _read_jsonl(reused_toucan)
            print(f"[toucan] reused {len(rows)} rows from {reused_toucan}", flush=True)
            all_items.extend(rows)
        else:
            all_items.extend(
                fetch_and_clean_toucan(
                    local_toucan,
                    guards,
                    max_rows=args.toucan_max_rows,
                    force=args.force,
                )
            )

    if args.include_xlam:
        local_xlam = shard_dir / "xlam.jsonl"
        reused_xlam = _find_reusable_shard("xlam.jsonl", reuse_dirs) if args.version == "v3" else None
        if (not args.force) and (not local_xlam.is_file()) and reused_xlam:
            rows = _read_jsonl(reused_xlam)
            print(f"[xlam] reused {len(rows)} rows from {reused_xlam}", flush=True)
            all_items.extend(rows)
        else:
            all_items.extend(fetch_and_clean_xlam(local_xlam, guards, max_rows=args.xlam_max_rows, force=args.force))

    # Never reuse stale v1 `apigen_mt.jsonl`; reuse v2+ `apigen_mt.jsonl` (sanitized during assembly).
    if not args.skip_apigen_mt:
        local_api = shard_dir / "apigen_mt.jsonl"
        reused_api = None
        if args.version == "v3":
            for rdir in reuse_dirs:
                if "miles_global_v1" in str(rdir):
                    continue
                cand = rdir / "apigen_mt.jsonl"
                if cand.is_file():
                    reused_api = cand
                    break
        if (not args.force) and (not local_api.is_file()) and reused_api:
            rows = _read_jsonl(reused_api)
            print(f"[apigen_mt] reused {len(rows)} rows from {reused_api}", flush=True)
            all_items.extend(rows)
        else:
            all_items.extend(fetch_and_clean_apigen_mt(local_api, guards, force=args.force))

    ac_ids = parse_shard_spec(args.ac_shards)
    ac_render_telemetry: Optional[Dict[str, Any]] = None
    if ac_ids:
        if gui_format in (T3A_GXML_UI_FORMAT, "grouped_xml"):
            shard_ui_format = T3A_GXML_UI_FORMAT if gui_format == T3A_GXML_UI_FORMAT else "v1compat_gxml_v2"
            args.raw_ir_dir.mkdir(parents=True, exist_ok=True)
            ac_force = bool(args.force or args.force_ac_ir)
            print(
                f"[ac_gxml] building {len(ac_ids)} shards ({ac_ids[0]:02d}..{ac_ids[-1]:02d}) "
                f"with {args.ac_workers} workers (ui_format={shard_ui_format}, raw_ir_dir={args.raw_ir_dir}, "
                f"force_ac_ir={ac_force}) ...",
                flush=True,
            )
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.ac_workers)) as pool:
                futs = {
                    pool.submit(
                        fetch_android_control_gxml_shard,
                        sid,
                        shard_dir,
                        args.raw_ir_dir,
                        max_episodes=args.ac_max_episodes_per_shard,
                        force=ac_force,
                        heldout_pkgs=heldout_pkgs,
                        ui_format=shard_ui_format,
                    ): sid
                    for sid in ac_ids
                }
                for fut in concurrent.futures.as_completed(futs):
                    sid = futs[fut]
                    p = fut.result()
                    shard_rows = _read_jsonl(p)
                    all_items.extend(shard_rows)
                    print(f"[ac_gxml] loaded shard {sid:02d}: {len(shard_rows)} items", flush=True)

            cur_pruner_hash = compute_pruner_hash()
            merged_tel = _new_render_telemetry()
            tel_shards_loaded = 0
            for sid in ac_ids:
                tp = shard_dir / f"ac_gxml_{sid:02d}.telemetry.json"
                if tp.is_file():
                    try:
                        td = json.loads(tp.read_text(encoding="utf-8"))
                        if (
                            isinstance(td, dict)
                            and td.get("pruner_hash") == cur_pruner_hash
                            and td.get("ui_format") == shard_ui_format
                        ):
                            _merge_render_telemetry(merged_tel, td)
                            tel_shards_loaded += 1
                    except Exception:
                        pass
            if tel_shards_loaded > 0:
                merged_tel["shards_measured"] = tel_shards_loaded
                ac_render_telemetry = merged_tel
        else:
            fetch_ids: List[int] = []
            for sid in ac_ids:
                local_ac = shard_dir / f"ac_t3a_{sid:02d}.jsonl"
                reused_ac = _find_reusable_shard(f"ac_t3a_{sid:02d}.jsonl", reuse_dirs)
                if (not args.force) and (not local_ac.is_file()) and reused_ac:
                    shard_rows = _read_jsonl(reused_ac)
                    all_items.extend(shard_rows)
                    print(f"[ac_t3a] reused shard {sid:02d}: {len(shard_rows)} items from {reused_ac}", flush=True)
                else:
                    fetch_ids.append(sid)

            if fetch_ids:
                print(
                    f"[ac_t3a] streaming {len(fetch_ids)} shards ({fetch_ids[0]:02d}..{fetch_ids[-1]:02d}) "
                    f"with {args.ac_workers} workers ...",
                    flush=True,
                )
                with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.ac_workers)) as pool:
                    futs = {
                        pool.submit(
                            fetch_android_control_t3a_shard,
                            sid,
                            shard_dir,
                            max_episodes=args.ac_max_episodes_per_shard,
                            force=args.force,
                        ): sid
                        for sid in fetch_ids
                    }
                    for fut in concurrent.futures.as_completed(futs):
                        sid = futs[fut]
                        p = fut.result()
                        shard_rows = _read_jsonl(p)
                        all_items.extend(shard_rows)
                        print(f"[ac_t3a] loaded shard {sid:02d}: {len(shard_rows)} items", flush=True)

    ratio_gui = args.ratio_gui if args.ratio_gui is not None else args.ratio_t3a
    ratios = {
        "tool_call": args.ratio_tool,
        "multi_turn": args.ratio_mt,
        gui_bucket: ratio_gui,
    }
    def _rel_path_str(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(REPO.resolve()))
        except ValueError:
            return str(p)

    cli_args_dict: Dict[str, Any] = {}
    for k, v in vars(args).items():
        if isinstance(v, Path):
            cli_args_dict[k] = _rel_path_str(v)
        elif isinstance(v, list):
            cli_args_dict[k] = [_rel_path_str(x) if isinstance(x, Path) else x for x in v]
        else:
            cli_args_dict[k] = v
    cli_args_dict["resolved_out_dir"] = _rel_path_str(out_dir)
    cli_args_dict["resolved_gui_format"] = gui_format

    audit = assemble_miles_global_datasets(
        all_items,
        out_dir,
        ratios=ratios,
        val_ratio=args.val_ratio,
        max_sft_total=args.max_sft_total,
        max_rl_total=args.max_rl_total,
        seed=args.seed,
        leak_guard_stats=guards.stats(),
        cli_args=cli_args_dict,
        gui_format=gui_format,
        dataset_version=dataset_version,
        eval_verified_report=args.eval_verified_report,
        render_telemetry=ac_render_telemetry,
    )
    elapsed = time.time() - t0
    print(f"\n[done] elapsed={elapsed:.1f}s out_dir={out_dir}", flush=True)
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
