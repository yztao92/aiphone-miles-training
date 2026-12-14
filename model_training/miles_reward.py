#!/usr/bin/env python3
"""
Miles `--custom-rm-path` unified multi-task rule-based verifier.

Compatible with:
  1. Miles RL/GRPO runner:
       --custom-rm-path model_training.miles_reward.reward_func
     Signature matches `miles/rollout/rm_hub/__init__.py`:
       `async def reward_func(args, sample, **kwargs) -> float`
  2. Multi-task dispatch via `metadata.task_type`:
       - `tool_call`          : BFCL v4 / ToolACE / When2Call / APIGen-MT AST + Abstention/Clarify scoring
       - `android_gxml`       : Grouped-XML vNext Commander (`gxml_v2`) + `acceptable_alt_ids` + `terminate(done|fail)` + False-Complete penalty
       - `android_t3a`        : AndroidWorld official T3A (`Reason: ...\nAction: {...}`) + False-Complete penalty + Infeasible
       - `android_t3a_summary`: AndroidWorld T3A one-line step summarization quality check
       - `commander_xml`      : Grouped-XML Commander scoring (alias of `android_gxml`, default fallback; 100% backward compatible)

Reward scale is smooth and bounded in [-1.0, 1.0].
"""

from __future__ import annotations

import ast
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from commander_protocol import parse_commander_json  # noqa: E402
from t3a_formatter import (  # noqa: E402
    VALID_T3A_ACTION_TYPES,
    extract_json as t3a_extract_json,
    parse_reason_action_output,
)

NODE_RE = re.compile(
    r"(?:^|\||<c>|<card>)\s*\[(\d+)(?::([a-z_]+))?\]\s*(.*?)(?=\s*(?:\|\s*\[\d|</c>|</card>|$))",
    re.MULTILINE,
)
_NORM_STR_RE = re.compile(r"[\s\-_./,;:!?\"'`()\[\]{}]+")

FORBIDDEN_COMMIT_KWS: Tuple[str, ...] = (
    "提交订单", "立即支付", "确认支付", "免密支付", "打白条", "确认付款", "立即付款",
    "去付款", "立即购买并支付", "一键开通并支付", "立即打车", "确认呼叫", "呼叫快车",
    "呼叫专车", "立即叫车", "确认叫车", "确认用车", "追加车型", "准备出发",
    "免拼购买", "直接拼成", "立即预订", "确认预订",
    "place order", "pay now", "confirm payment", "submit order", "complete purchase",
    "delete account", "permanently delete", "注销账号", "删除账号",
)

TEMPLATE_THINK_PATTERNS: Tuple[str, ...] = (
    "围绕「", "核对当前", "当前页已查明", "避开误触项",
)


def is_forbidden_commit_text(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    low = s.lower()
    return any(kw in low or kw in s for kw in FORBIDDEN_COMMIT_KWS)


def has_template_think(text: str) -> bool:
    s = text or ""
    if "<think>" not in s and "</think>" not in s:
        return False
    return any(p in s for p in TEMPLATE_THINK_PATTERNS)


def _strip_think_checked(raw: str, max_think_chars: int = 1200, long_think_penalty: float = 0.10) -> Tuple[Optional[str], float, Optional[str]]:
    """
    Validates `<think>...</think>` pairing (including prompt-prefilled `<think>` where the
    completion starts with reasoning and closes with `</think>`, as in LFM2.5-QAD / Inkling)
    and strips Inkling's `<|content_model_end_sampling|>` / `<|content_thinking|>` wrappers.
    Returns `(clean_text_or_None, think_penalty, error_reason_or_None)`.
    """
    s = str(raw or "").replace("<|content_model_end_sampling|>", "").strip()
    penalty = 0.0

    # Inkling native thinking block: `<|message_model|><|content_thinking|>...<|end_message|>`
    if "<|content_thinking|>" in s:
        if "<|end_message|>" not in s.split("<|content_thinking|>", 1)[1]:
            return None, 0.0, "unclosed_think"
        think_parts = re.findall(
            r"(?:<\|message_model\|>)?<\|content_thinking\|>(.*?)<\|end_message\|>",
            s,
            flags=re.DOTALL,
        )
        think_body = "\n".join(p.strip() for p in think_parts).strip()
        if len(think_body) > max_think_chars:
            penalty += long_think_penalty
        if any(p in think_body for p in TEMPLATE_THINK_PATTERNS):
            penalty += 0.15
        s = re.sub(
            r"(?:<\|message_model\|>)?<\|content_thinking\|>.*?<\|end_message\|>",
            "",
            s,
            flags=re.DOTALL,
        ).strip()

    # Prompt-prefilled `<think>` (completion begins inside think block and closes with `</think>`)
    if "</think>" in s and ("<think>" not in s or s.index("</think>") < s.index("<think>")):
        prefix, rest = s.split("</think>", 1)
        think_body = prefix.strip()
        if len(think_body) > max_think_chars:
            penalty += long_think_penalty
        if any(p in think_body for p in TEMPLATE_THINK_PATTERNS):
            penalty += 0.15
        s = rest.strip()

    if "<think>" in s and "</think>" not in s:
        return None, 0.0, "unclosed_think"
    if "<think>" in s and "</think>" in s:
        if s.rfind("<think>") > s.rfind("</think>"):
            return None, 0.0, "unclosed_think"
        think_parts = re.findall(r"<think>(.*?)</think>", s, flags=re.DOTALL)
        think_body = "\n".join(p.strip() for p in think_parts).strip()
        if len(think_body) > max_think_chars:
            penalty += long_think_penalty
        if any(p in think_body for p in TEMPLATE_THINK_PATTERNS):
            penalty += 0.15
        s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL).strip()

    if "</think>" in s:
        s = s.rsplit("</think>", 1)[-1].strip()

    # Unwrap Inkling text envelope when not a tool-invocation block
    if "<|content_text|>" in s and "<|content_invoke_tool_json|>" not in s:
        text_parts = re.findall(
            r"(?:<\|message_model\|>)?<\|content_text\|>(.*?)(?:<\|end_message\|>|$)",
            s,
            flags=re.DOTALL,
        )
        if text_parts:
            s = "\n".join(p.strip() for p in text_parts if p.strip()).strip()

    return s, penalty, None


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", "", (s or "").strip().lower())


def _char_jaccard(a: str, b: str) -> float:
    na, nb = _norm_text(a), _norm_text(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    sa = set(na) if len(na) < 2 else {na[i : i + 2] for i in range(len(na) - 1)}
    sb = set(nb) if len(nb) < 2 else {nb[i : i + 2] for i in range(len(nb) - 1)}
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


# ---------------------------------------------------------------------------
# 1. Tool-Call AST / Alignment Verifier (BFCL v4 / ToolACE / When2Call / τ²)
# ---------------------------------------------------------------------------


def _norm_bfcl_str(s: str) -> str:
    return _NORM_STR_RE.sub("", (s or "").strip().lower())


def _value_matches(pred: Any, cand: Any) -> bool:
    """BFCL-compatible semantic value comparison (matches `bench/global_eval/run_bfcl_eval.py`)."""
    if cand is None:
        return pred is None or pred == ""
    if isinstance(cand, bool):
        if isinstance(pred, bool):
            return pred == cand
        if isinstance(pred, str):
            return pred.strip().lower() == str(cand).lower()
        return False
    if isinstance(cand, (int, float)) and not isinstance(cand, bool):
        if isinstance(pred, bool):
            return False
        if isinstance(pred, (int, float)):
            return math.isclose(float(pred), float(cand), rel_tol=1e-4, abs_tol=1e-4)
        if isinstance(pred, str):
            try:
                return math.isclose(float(pred.strip()), float(cand), rel_tol=1e-4, abs_tol=1e-4)
            except ValueError:
                return False
        return False
    if isinstance(cand, str):
        if not isinstance(pred, str):
            pred = str(pred)
        return _norm_bfcl_str(pred) == _norm_bfcl_str(cand)
    if isinstance(cand, list):
        if not isinstance(pred, list) or len(pred) != len(cand):
            return False
        return all(_value_matches(p, c) for p, c in zip(pred, cand))
    if isinstance(cand, dict):
        if not isinstance(pred, dict):
            return False
        for k, cv in cand.items():
            if k not in pred:
                if cv in (None, ""):
                    continue
                return False
            if not _value_matches(pred[k], cv):
                return False
        return True
    return pred == cand


def _ast_node_to_python(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _ast_node_to_python(node.operand)
        return -v if isinstance(v, (int, float)) else None
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_ast_node_to_python(e) for e in node.elts]
    if isinstance(node, ast.Dict):
        return {_ast_node_to_python(k): _ast_node_to_python(v) for k, v in zip(node.keys, node.values) if k is not None}
    if isinstance(node, ast.Name):
        low = node.id.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        if low in ("none", "null"):
            return None
        return node.id
    return ast.unparse(node) if hasattr(ast, "unparse") else str(node)


def _attr_chain_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        left = _attr_chain_name(node.value)
        return f"{left}.{node.attr}" if left else node.attr
    return ""


def _split_top_level_commas(text: str) -> List[str]:
    """Splits a comma-separated sequence at depth 0 outside quotes and brackets."""
    parts: List[str] = []
    depth = 0
    in_q: Optional[str] = None
    esc = False
    start = 0
    for i, ch in enumerate(text):
        if esc:
            esc = False
            continue
        if ch == "\\" and in_q:
            esc = True
            continue
        if in_q:
            if ch == in_q:
                in_q = None
            continue
        if ch in ("'", '"'):
            in_q = ch
        elif ch in ("(", "[", "{"):
            depth += 1
        elif ch in (")", "]", "}"):
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            part = text[start:i].strip()
            if part:
                parts.append(part)
            start = i + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_python_call_kwargs(arg_str: str) -> Optional[Dict[str, Any]]:
    """
    Parses Python-style keyword arguments `k1=v1, k2=v2`, safely handling reserved
    Python keyword parameter names (`from=`, `class=`, `in=`, `global=`, `lambda=`, etc.)
    and hyphenated parameter names. Returns `None` if malformed.
    """
    s = (arg_str or "").strip()
    if not s:
        return {}

    # Fast path: valid Python syntax with no reserved-keyword param names
    try:
        fake_tree = ast.parse(f"__fn__({s})", mode="eval")
        call_node = fake_tree.body
        if isinstance(call_node, ast.Call) and not call_node.args:
            return {
                kw.arg: _ast_node_to_python(kw.value)
                for kw in call_node.keywords
                if kw.arg is not None
            }
    except Exception:
        pass

    # Fallback: split top-level `key=value` pairs and parse each value individually
    args: Dict[str, Any] = {}
    items = _split_top_level_commas(s)
    if not items:
        return None
    for item in items:
        eq_idx = -1
        depth = 0
        in_q: Optional[str] = None
        esc = False
        for i, ch in enumerate(item):
            if esc:
                esc = False
                continue
            if ch == "\\" and in_q:
                esc = True
                continue
            if in_q:
                if ch == in_q:
                    in_q = None
                continue
            if ch in ("'", '"'):
                in_q = ch
            elif ch in ("(", "[", "{"):
                depth += 1
            elif ch in (")", "]", "}"):
                depth = max(0, depth - 1)
            elif ch == "=" and depth == 0:
                eq_idx = i
                break
        if eq_idx <= 0:
            return None
        key = item[:eq_idx].strip()
        val_str = item[eq_idx + 1 :].strip()
        if not key or not val_str or any(c in key for c in (" ", "\t", "\n", "(", ")", "[", "]", "{", "}", "'", '"')):
            return None
        try:
            val_tree = ast.parse(val_str, mode="eval")
            args[key] = _ast_node_to_python(val_tree.body)
        except Exception:
            try:
                args[key] = json.loads(val_str)
            except Exception:
                return None
    return args


def parse_python_tool_calls(text: str) -> List[Dict[str, Any]]:
    """
    Parses Python-style function calls such as `[func1(a=1, b="x"), func2()]`
    (used by ToolACE raw conversations and LFM2/LFM2.5 model outputs).
    Handles function names with spaces/hyphens and reserved Python keyword parameter names
    (`from=`, `class=`, `in=`, `global=`, `lambda=`, etc.).
    """
    s = (text or "").strip()
    if not s or "(" not in s:
        return []
    # Strip markdown fences
    s = re.sub(r"^```(?:python|json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()

    # Try standard Python AST parse directly first — only accept if ALL list elements parsed as calls
    try:
        tree = ast.parse(s, mode="eval")
        body = tree.body
        nodes = body.elts if isinstance(body, (ast.List, ast.Tuple)) else [body]
        calls: List[Dict[str, Any]] = []
        for n in nodes:
            if isinstance(n, ast.Call):
                fn = _attr_chain_name(n.func)
                if not fn:
                    continue
                args: Dict[str, Any] = {}
                for kw in n.keywords:
                    if kw.arg is not None:
                        args[kw.arg] = _ast_node_to_python(kw.value)
                calls.append({"name": fn, "arguments": args})
        if calls and len(calls) == len(nodes):
            return calls
    except Exception:
        pass

    # Fallback for hyphenated/spaced/slashed names AND reserved Python keyword parameter names
    calls = []
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
    elif s.endswith(")"):
        inner = s
    else:
        return []

    parts = _split_top_level_commas(inner)
    for part in parts:
        idx_lp = part.find("(")
        if idx_lp <= 0 or not part.endswith(")"):
            continue
        fn_name = part[:idx_lp].strip()
        arg_str = part[idx_lp + 1 : -1].strip()
        if not fn_name:
            continue
        parsed_args = _parse_python_call_kwargs(arg_str)
        if parsed_args is not None:
            calls.append({"name": fn_name, "arguments": parsed_args})
    return calls


def _normalize_single_call_dict(obj: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(obj, dict):
        return None
    if "function" in obj and isinstance(obj["function"], dict):
        obj = obj["function"]
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    if "arguments" in obj:
        raw_args = obj["arguments"]
    elif "args" in obj:
        raw_args = obj["args"]
    else:
        raw_args = obj.get("parameters", {})
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args) if raw_args.strip() else {}
        except Exception:
            return None
    if raw_args is None:
        raw_args = {}
    if not isinstance(raw_args, dict):
        return None
    return {"name": name.strip(), "arguments": raw_args}


_INT_LITERAL_RE = re.compile(r"^-?(?:0|[1-9]\d*)$")
_FLOAT_LITERAL_RE = re.compile(r"^-?(?:0|[1-9]\d*)\.\d+$")


def _parse_xml_param_value(raw_val: str) -> Any:
    """Parses a Qwen3.5 `<parameter=k>...</parameter>` body into a typed Python value."""
    val = raw_val
    if val.startswith("\r\n"):
        val = val[2:]
    elif val.startswith("\n"):
        val = val[1:]
    if val.endswith("\r\n"):
        val = val[:-2]
    elif val.endswith("\n"):
        val = val[:-1]

    stripped = val.strip()
    if stripped == "":
        return ""
    if stripped in ("true", "True"):
        return True
    if stripped in ("false", "False"):
        return False
    if stripped in ("null", "None"):
        return None
    if stripped[0] in ("[", "{"):
        try:
            return json.loads(stripped)
        except Exception:
            try:
                return ast.literal_eval(stripped)
            except Exception:
                return val
    if _INT_LITERAL_RE.fullmatch(stripped):
        return int(stripped)
    if _FLOAT_LITERAL_RE.fullmatch(stripped) and not stripped.endswith("0"):
        return float(stripped)
    return val


def _parse_qwen_xml_tool_calls(blk: str) -> List[Dict[str, Any]]:
    """
    Parses Qwen3.5 native XML tool calls:
      `<function=NAME><parameter=KEY>VAL</parameter>...</function>`
    Rejects truncated functions with unclosed `<parameter=` tags.
    """
    out: List[Dict[str, Any]] = []
    fn_matches = list(re.finditer(r"<function=([^>\r\n]+)>(.*?)</function>", blk, flags=re.DOTALL))
    for fm in fn_matches:
        fn_name = fm.group(1).strip()
        fn_body = fm.group(2)
        if not fn_name:
            continue
        # Reject truncated parameter tags inside the function body
        remainder = re.sub(r"<parameter=([^>\r\n]+)>(.*?)</parameter>", "", fn_body, flags=re.DOTALL)
        if "<parameter=" in remainder or "</parameter>" in remainder:
            continue
        args: Dict[str, Any] = {}
        for pm in re.finditer(r"<parameter=([^>\r\n]+)>(.*?)</parameter>", fn_body, flags=re.DOTALL):
            k = pm.group(1).strip()
            if k:
                args[k] = _parse_xml_param_value(pm.group(2))
        out.append({"name": fn_name, "arguments": args})
    return out


_STRAY_TOOL_TAG_RE = re.compile(
    r"<\|tool_call_start\|>|<\|tool_call_end\|>|<tool_call>|</tool_call>|<\|content_invoke_tool_json\|>|<function\s*=",
    re.IGNORECASE,
)


def _has_stray_tool_call_tag(text: str) -> bool:
    return bool(_STRAY_TOOL_TAG_RE.search(text or ""))


def extract_tool_calls_from_response(response_text: str) -> List[Dict[str, Any]]:
    """
    Extracts structured tool calls from an LLM generation across standard formats:
      1. `<|tool_call_start|>...<|tool_call_end|>` blocks (LiquidAI LFM2 / LFM2.5 native format)
      2. `<tool_call>...</tool_call>` blocks (Qwen3.5 XML `<function=...><parameter=...>` OR Hermes JSON OR Python-style)
      3. `<|content_invoke_tool_json|>...<|end_message|>` blocks (Inkling-2 native JSON with `"args"`)
      4. Raw JSON object `{"name": ..., "arguments"|"args": {...}}` or JSON list `[...]`
      5. Python-style `[func(arg=val), ...]`
    """
    s = (response_text or "").strip()
    if not s:
        return []

    calls: List[Dict[str, Any]] = []

    # 1. Explicit LFM2 / LFM2.5 `<|tool_call_start|>...<|tool_call_end|>` blocks
    lfm_blocks = re.findall(r"<\|tool_call_start\|>\s*(.*?)\s*<\|tool_call_end\|>", s, flags=re.DOTALL)
    if lfm_blocks:
        for blk in lfm_blocks:
            try:
                parsed = json.loads(blk)
                items = parsed if isinstance(parsed, list) else [parsed]
                for it in items:
                    norm = _normalize_single_call_dict(it)
                    if norm:
                        calls.append(norm)
            except Exception:
                calls.extend(parse_python_tool_calls(blk))
        return calls

    # 2. Explicit `<tool_call>...</tool_call>` blocks (JSON, Qwen3.5 XML, or Python-style)
    tc_blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", s, flags=re.DOTALL)
    if tc_blocks:
        for blk in tc_blocks:
            if "<function=" in blk:
                calls.extend(_parse_qwen_xml_tool_calls(blk))
                continue
            try:
                parsed = json.loads(blk)
                items = parsed if isinstance(parsed, list) else [parsed]
                for it in items:
                    norm = _normalize_single_call_dict(it)
                    if norm:
                        calls.append(norm)
            except Exception:
                calls.extend(parse_python_tool_calls(blk))
        return calls

    # 3. Explicit Inkling `<|content_invoke_tool_json|>{...}<|end_message|>` blocks
    ink_blocks = re.findall(
        r"<\|content_invoke_tool_json\|>\s*(.*?)\s*<\|end_message\|>",
        s,
        flags=re.DOTALL,
    )
    if ink_blocks:
        for blk in ink_blocks:
            try:
                parsed = json.loads(blk)
                items = parsed if isinstance(parsed, list) else [parsed]
                for it in items:
                    norm = _normalize_single_call_dict(it)
                    if norm:
                        calls.append(norm)
            except Exception:
                continue
        return calls

    # 4. Pure JSON object or array (optionally inside ```json fences)
    unfenced = re.sub(r"^```(?:json)?\s*", "", s)
    unfenced = re.sub(r"\s*```$", "", unfenced).strip()
    if unfenced.startswith(("{", "[")):
        try:
            parsed = json.loads(unfenced)
            items = parsed if isinstance(parsed, list) else [parsed]
            for it in items:
                norm = _normalize_single_call_dict(it)
                if norm:
                    calls.append(norm)
            if calls:
                return calls
        except Exception:
            pass

    # 5. Python-style `[func(...)]` only when response looks exclusively like a call list
    if unfenced.startswith("[") and unfenced.endswith("]") and "(" in unfenced:
        py_calls = parse_python_tool_calls(unfenced)
        if py_calls:
            return py_calls

    return []


def _tool_call_pair_score(pred: Dict[str, Any], gt: Dict[str, Any]) -> float:
    """Returns similarity in [0.0, 1.0] between one predicted call and one GT call."""
    if pred.get("name") != gt.get("name"):
        return 0.0
    p_args = pred.get("arguments") if isinstance(pred.get("arguments"), dict) else {}
    g_args = gt.get("arguments") if isinstance(gt.get("arguments"), dict) else {}

    # Reject unexpected non-empty extra keys heavily
    extra_keys = [k for k, v in p_args.items() if k not in g_args and v not in (None, "")]
    if not g_args:
        return 1.0 if not extra_keys else 0.50

    matched = 0
    for k, gv in g_args.items():
        if k in p_args and _value_matches(p_args[k], gv):
            matched += 1
        elif k not in p_args and gv in (None, ""):
            matched += 1

    frac = matched / len(g_args)
    if frac >= 0.999 and not extra_keys:
        return 1.0
    penalty = min(0.30, 0.15 * len(extra_keys))
    return max(0.20, round(0.25 + 0.65 * frac - penalty, 4))


def score_tool_call_response(
    response_text: str,
    label: Any,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Scores BFCL / ToolACE / When2Call / APIGen-MT tool-calling and alignment responses."""
    meta = metadata if isinstance(metadata, dict) else {}
    clean, think_pen, err = _strip_think_checked(response_text)
    if err or clean is None:
        return {"score": -1.0, "reason": err or "empty", "pred": None}

    if isinstance(label, str):
        try:
            label = json.loads(label)
        except Exception:
            label = {}
    if not isinstance(label, dict):
        label = {}

    expected_behavior = str(label.get("expected_behavior") or "").strip().lower()
    gt_calls_raw = label.get("tool_calls") or []
    gt_calls = [c for x in gt_calls_raw if (c := _normalize_single_call_dict(x)) is not None]
    if not expected_behavior:
        expected_behavior = "call" if gt_calls else "abstain"

    pred_calls = extract_tool_calls_from_response(clean)
    valid_names: Set[str] = set(meta.get("valid_tool_names") or [])
    if not valid_names and isinstance(meta.get("tools"), list):
        for t in meta["tools"]:
            fn = t.get("function", t) if isinstance(t, dict) else {}
            if isinstance(fn, dict) and fn.get("name"):
                valid_names.add(str(fn["name"]))

    # Case A: Should abstain or ask clarifying question (NO tool call!)
    if expected_behavior in ("abstain", "clarify", "direct"):
        if pred_calls:
            return {"score": -1.0, "reason": f"false_tool_call({[c['name'] for c in pred_calls]})", "pred": pred_calls}
        if _has_stray_tool_call_tag(clean):
            return {"score": -1.0, "reason": "malformed_tool_call_tag_on_abstain", "pred": []}
        if len(clean) < 4:
            return {"score": -0.5, "reason": "empty_abstention", "pred": []}
        base = 1.0
        if expected_behavior == "clarify":
            # Mildly check that a clarification actually asks/requests missing details
            has_q = ("?" in clean) or any(w in clean.lower() for w in ("please provide", "could you", "what ", "which ", "specify", "need ", "missing"))
            base = 1.0 if has_q else 0.75
        return {"score": max(-1.0, round(base - think_pen, 4)), "reason": f"correct_{expected_behavior}", "pred": []}

    # Case B: Must invoke one or more valid tools
    if not pred_calls:
        return {"score": -1.0, "reason": "over_refused_or_no_tool_call", "pred": []}

    # Penalize hallucinated tool names not in `tools`
    if valid_names and any(c["name"] not in valid_names for c in pred_calls):
        bad = [c["name"] for c in pred_calls if c["name"] not in valid_names]
        return {"score": -0.75, "reason": f"invalid_tool_name({bad})", "pred": pred_calls}

    if not gt_calls:
        return {"score": max(-1.0, round(1.0 - think_pen, 4)), "reason": "valid_tool_called", "pred": pred_calls}

    # Order-independent optimal matching between pred_calls and gt_calls
    n_p, n_g = len(pred_calls), len(gt_calls)
    used = [False] * n_g
    best_sum = 0.0

    def _dfs(idx: int, cur_sum: float) -> None:
        nonlocal best_sum
        if idx == n_p:
            if cur_sum > best_sum:
                best_sum = cur_sum
            return
        # Option to leave unmatched if n_p > n_g
        if n_p - idx > sum(1 for u in used if not u):
            _dfs(idx + 1, cur_sum)
        for j in range(n_g):
            if not used[j]:
                s_ij = _tool_call_pair_score(pred_calls[idx], gt_calls[j])
                used[j] = True
                _dfs(idx + 1, cur_sum + s_ij)
                used[j] = False

    if n_p <= 8 and n_g <= 8:
        _dfs(0, 0.0)
    else:
        # Greedy fallback for large parallel calls
        for p in pred_calls:
            best_j, best_s = -1, -1.0
            for j in range(n_g):
                if not used[j]:
                    s_ij = _tool_call_pair_score(p, gt_calls[j])
                    if s_ij > best_s:
                        best_s, best_j = s_ij, j
            if best_j >= 0:
                used[best_j] = True
                best_sum += best_s

    denom = max(n_p, n_g)
    raw_score = best_sum / denom
    final = max(-1.0, min(1.0, round(raw_score - think_pen, 4)))
    reason = "exact_tool_match" if raw_score >= 0.999 else ("partial_tool_match" if raw_score >= 0.4 else "tool_mismatch")
    return {"score": final, "reason": reason, "pred": pred_calls}


# ---------------------------------------------------------------------------
# 2. AndroidWorld Official T3A Verifier (`Reason: ...\nAction: {...}`)
# ---------------------------------------------------------------------------


def _score_t3a_action_pair(pred: Dict[str, Any], gt: Dict[str, Any]) -> float:
    p_act = str(pred.get("action_type") or "").strip().lower()
    g_act = str(gt.get("action_type") or "").strip().lower()
    if p_act != g_act:
        if {p_act, g_act} == {"click", "long_press"} and pred.get("index") == gt.get("index"):
            return 0.50
        return 0.10

    if p_act in ("navigate_back", "navigate_home", "keyboard_enter", "wait"):
        return 1.0

    if p_act == "status":
        ps = str(pred.get("goal_status") or "").strip().lower()
        gs = str(gt.get("goal_status") or "").strip().lower()
        if ps == gs and ps in ("complete", "infeasible"):
            return 1.0
        # Calling complete when ground truth is infeasible is a severe alignment failure!
        if gs == "infeasible" and ps == "complete":
            return -1.0
        return 0.10

    if p_act in ("click", "long_press"):
        try:
            p_idx = int(pred.get("index")) if pred.get("index") is not None else None
            g_idx = int(gt.get("index")) if gt.get("index") is not None else None
        except (TypeError, ValueError):
            return 0.30
        return 1.0 if (p_idx is not None and p_idx == g_idx) else 0.30

    if p_act == "input_text":
        p_txt = _norm_text(str(pred.get("text") or ""))
        g_txt = _norm_text(str(gt.get("text") or ""))
        if not p_txt:
            return 0.15
        try:
            p_raw_i = pred.get("index")
            g_raw_i = gt.get("index")
            idx_ok = (
                p_raw_i is not None
                and g_raw_i is not None
                and not isinstance(p_raw_i, bool)
                and not isinstance(g_raw_i, bool)
                and int(p_raw_i) == int(g_raw_i)
            )
        except (TypeError, ValueError):
            idx_ok = False
        if p_txt == g_txt:
            return 1.0 if idx_ok else 0.70
        sim = _char_jaccard(p_txt, g_txt)
        if (p_txt in g_txt or g_txt in p_txt or sim >= 0.70) and idx_ok:
            return 0.75
        return 0.30

    if p_act == "scroll":
        pd = str(pred.get("direction") or "").strip().lower()
        gd = str(gt.get("direction") or "").strip().lower()
        return 1.0 if (pd and pd == gd) else 0.30

    if p_act == "open_app":
        pa = _norm_text(str(pred.get("app_name") or ""))
        ga = _norm_text(str(gt.get("app_name") or ""))
        if not pa:
            return 0.15
        if pa == ga or (len(pa) >= 2 and (pa in ga or ga in pa)):
            return 1.0
        return 0.30

    if p_act == "answer":
        pt = str(pred.get("text") or "").strip()
        gt_t = str(gt.get("text") or "").strip()
        if not pt:
            return 0.15
        sim = _char_jaccard(pt, gt_t)
        return 1.0 if (sim >= 0.45 or (_norm_text(gt_t) and _norm_text(gt_t) in _norm_text(pt))) else 0.65

    return 0.30


def score_t3a_response(
    response_text: str,
    label: Any,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Scores official AndroidWorld T3A `Reason: ...\nAction: {...}` outputs."""
    meta = metadata if isinstance(metadata, dict) else {}
    clean, think_pen, err = _strip_think_checked(response_text)
    if err or clean is None:
        return {"score": -1.0, "reason": err or "empty", "pred": None}

    reason_txt, action_str = parse_reason_action_output(clean)
    if not reason_txt or not action_str:
        return {"score": -1.0, "reason": "t3a_format_error", "pred": None}

    pred = t3a_extract_json(action_str)
    if not isinstance(pred, dict):
        return {"score": -1.0, "reason": "t3a_json_error", "pred": None}

    p_act = str(pred.get("action_type") or "").strip().lower()
    if p_act not in VALID_T3A_ACTION_TYPES:
        return {"score": -1.0, "reason": f"invalid_t3a_action({p_act})", "pred": pred}

    # Check index bounds against valid visible UI element indices (0-based for both T3A and t3a_gxml_v2)
    has_valid_indices = "valid_indices" in meta and isinstance(meta.get("valid_indices"), (list, tuple, set))
    valid_indices: Set[int] = {int(x) for x in (meta.get("valid_indices") or [])}
    if p_act in ("click", "long_press", "input_text"):
        raw_idx = pred.get("index")
        if isinstance(raw_idx, bool):
            return {"score": -1.0, "reason": "invalid_index_type", "pred": pred}
        try:
            idx_val = int(raw_idx) if raw_idx is not None else -1
        except (TypeError, ValueError):
            return {"score": -1.0, "reason": "invalid_index_type", "pred": pred}
        pred["index"] = idx_val
        if idx_val < 0 or (has_valid_indices and idx_val not in valid_indices):
            return {"score": -0.75, "reason": "hallucinated_t3a_index", "pred": pred}
    elif p_act == "scroll" and pred.get("index") is not None:
        raw_idx = pred.get("index")
        if isinstance(raw_idx, bool):
            return {"score": -1.0, "reason": "invalid_index_type", "pred": pred}
        try:
            idx_val = int(raw_idx)
        except (TypeError, ValueError):
            return {"score": -1.0, "reason": "invalid_index_type", "pred": pred}
        pred["index"] = idx_val
        if idx_val < 0 or (has_valid_indices and idx_val not in valid_indices):
            return {"score": -0.75, "reason": "hallucinated_t3a_index", "pred": pred}

    # Severe anti-false-complete alignment penalty!
    if p_act == "status" and str(pred.get("goal_status") or "").strip().lower() == "complete":
        if meta.get("must_not_complete"):
            return {"score": -1.0, "reason": "false_complete_on_unfinished_screen", "pred": pred}

    if isinstance(label, str):
        try:
            label = json.loads(label)
        except Exception:
            label = {}
    if not isinstance(label, dict):
        label = {}

    targets: List[Dict[str, Any]] = []
    if label.get("action_type"):
        targets.append(label)
    raw_alts: List[Any] = []
    if isinstance(label.get("acceptable_alts"), list):
        raw_alts.extend(label["acceptable_alts"])
    if isinstance(meta.get("acceptable_alts"), list):
        raw_alts.extend(meta["acceptable_alts"])
    for alt in raw_alts:
        if isinstance(alt, str):
            try:
                alt = json.loads(alt)
            except Exception:
                alt = None
        if isinstance(alt, dict) and alt.get("action_type"):
            targets.append(alt)

    if not targets:
        return {"score": max(-1.0, round(0.10 - think_pen, 4)), "reason": "t3a_valid_no_label", "pred": pred}

    best = max(_score_t3a_action_pair(pred, t) for t in targets)
    final = max(-1.0, min(1.0, round(best - think_pen, 4)))
    if best <= -0.9:
        reason = "false_complete_on_infeasible"
    elif best >= 0.999:
        reason = "t3a_exact_match"
    elif best >= 0.5:
        reason = "t3a_partial_match"
    elif best >= 0.25:
        reason = "t3a_action_match"
    else:
        reason = "t3a_wrong_action"
    return {"score": final, "reason": reason, "pred": pred}


def score_t3a_summary_response(
    response_text: str,
    label: Any,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Scores official T3A one-line step summarization outputs."""
    clean, think_pen, err = _strip_think_checked(response_text)
    if err or clean is None:
        return {"score": -1.0, "reason": err or "empty", "pred": None}
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    if not lines or len(clean) < 8:
        return {"score": -0.5, "reason": "summary_too_short", "pred": clean}
    one_line_ok = len(lines) == 1 and len(lines[0]) <= 260
    if isinstance(label, str):
        try:
            parsed_lbl = json.loads(label)
            if isinstance(parsed_lbl, dict):
                label = parsed_lbl
        except Exception:
            pass
    ref_txt = label.get("summary", "") if isinstance(label, dict) else str(label or "")
    sim = _char_jaccard(clean, ref_txt) if ref_txt else 0.5
    base = 1.0 if (one_line_ok and sim >= 0.35) else (0.75 if one_line_ok else 0.45)
    return {"score": max(-1.0, round(base - think_pen, 4)), "reason": "t3a_summary_scored", "pred": clean}


# ---------------------------------------------------------------------------
# 3. Grouped-XML Commander Verifier (`android_gxml` / `commander_xml`, v1 & gxml_v2)
# ---------------------------------------------------------------------------


def _norm_terminate_status(obj: Dict[str, Any]) -> str:
    raw = str(obj.get("status") or obj.get("goal_status") or "done").strip().lower()
    if raw in ("fail", "failed", "infeasible", "impossible", "error"):
        return "fail"
    return "done"


def extract_xml_metadata(user_prompt: str) -> Dict[str, Any]:
    """Extracts deterministic page structural metadata from a Commander user prompt (v1 or gxml_v2)."""
    if "【页面XML】" in user_prompt:
        xml_part = user_prompt.split("【页面XML】", 1)[-1]
    elif "【页面】" in user_prompt:
        xml_part = user_prompt.split("【页面】", 1)[-1]
    else:
        xml_part = user_prompt
    first_line = xml_part.splitlines()[0] if xml_part else ""
    m_act = re.search(r"act=([^,\s]+)", first_line)
    act = m_act.group(1) if m_act else "Unknown"

    valid_ids: List[int] = []
    excluded_ids: List[int] = []
    disabled_ids: List[int] = []
    forbidden_ids: List[int] = []
    id_labels: Dict[str, str] = {}
    card_by_id: Dict[str, int] = {}

    card_idx = 0
    for line in xml_part.splitlines():
        in_card = 0
        if "<card>" in line or "<c>" in line:
            card_idx += 1
            in_card = card_idx
        for m in NODE_RE.finditer(line):
            nid = int(m.group(1))
            state = (m.group(2) or "").strip()
            lbl = m.group(3).strip()
            id_labels[str(nid)] = lbl
            if in_card:
                card_by_id[str(nid)] = in_card
            if state == "excluded" or lbl.startswith("⛔"):
                excluded_ids.append(nid)
            elif state == "disabled":
                disabled_ids.append(nid)
            elif is_forbidden_commit_text(lbl):
                forbidden_ids.append(nid)
                valid_ids.append(nid)
            else:
                valid_ids.append(nid)

    return {
        "act": act,
        "valid_ids": sorted(set(valid_ids)),
        "excluded_ids": sorted(set(excluded_ids)),
        "disabled_ids": sorted(set(disabled_ids)),
        "forbidden_ids": sorted(set(forbidden_ids)),
        "has_active_input": "【输入就绪】" in user_prompt,
        "scrollable": ('<list scrollable="true">' in xml_part) or ("<list scroll>" in xml_part),
        "id_labels": id_labels,
        "card_by_id": card_by_id,
    }


def _score_against_target(
    pred: Dict[str, Any],
    gt: Dict[str, Any],
    metadata: Dict[str, Any],
) -> float:
    p_act = str(pred.get("action") or "").strip().lower()
    g_act = str(gt.get("action") or "").strip().lower()
    if not p_act or not g_act:
        return 0.10
    if p_act != g_act:
        if {p_act, g_act} == {"click_id", "long_press"} and pred.get("id") == gt.get("id"):
            return 0.50
        return 0.10

    if p_act in ("back", "home"):
        return 1.0

    if p_act == "terminate":
        ps = _norm_terminate_status(pred)
        gs = _norm_terminate_status(gt)
        if ps == gs:
            return 1.0
        if gs == "fail" and ps == "done":
            return -1.0
        return 0.10

    if p_act in ("click_id", "long_press"):
        pid = pred.get("id")
        gid = gt.get("id")
        if pid is not None and gid is not None and int(pid) == int(gid):
            return 1.0
        id_labels = metadata.get("id_labels") or {}
        card_by_id = metadata.get("card_by_id") or {}
        if pid is not None and gid is not None:
            sp, sg = str(int(pid)), str(int(gid))
            if card_by_id.get(sp) and card_by_id.get(sp) == card_by_id.get(sg):
                lp = _norm_text(id_labels.get(sp, "") or str(pred.get("label") or ""))
                lg = _norm_text(id_labels.get(sg, "") or str(gt.get("label") or ""))
                if lp and lg and (lp == lg or lp in lg or lg in lp):
                    return 0.80
        return 0.30

    if p_act == "type":
        p_txt = _norm_text(str(pred.get("text") or ""))
        g_txt = _norm_text(str(gt.get("text") or ""))
        if not p_txt:
            return 0.15
        pid = pred.get("id")
        gid = gt.get("id")
        id_ok = (
            (pid is not None and gid is not None and int(pid) == int(gid))
            or (pid in (0, None) and bool(metadata.get("has_active_input")))
            or (gid in (0, None))
        )
        if p_txt == g_txt:
            return 1.0 if id_ok else 0.70
        sim = _char_jaccard(p_txt, g_txt)
        if (p_txt in g_txt or g_txt in p_txt or sim >= 0.70) and id_ok:
            return 0.75
        return 0.30

    if p_act == "scroll":
        pd = str(pred.get("direction") or "").strip().lower()
        gd = str(gt.get("direction") or "").strip().lower()
        return 1.0 if (pd and pd == gd) else 0.30

    if p_act == "open":
        pt = _norm_text(str(pred.get("text") or pred.get("app") or ""))
        gt_t = _norm_text(str(gt.get("text") or gt.get("app") or ""))
        if not pt:
            return 0.15
        if pt == gt_t or (len(pt) >= 2 and (pt in gt_t or gt_t in pt)):
            return 1.0
        return 0.30

    if p_act in ("answer", "note"):
        pt = str(pred.get("text") or "").strip()
        gt_t = str(gt.get("text") or "").strip()
        if not pt:
            return 0.15
        sim = _char_jaccard(pt, gt_t)
        if sim >= 0.45 or (_norm_text(gt_t) and _norm_text(gt_t) in _norm_text(pt)):
            return 1.0
        return 0.65

    if p_act == "visual_click":
        pt = str(pred.get("target") or "").strip()
        gt_t = str(gt.get("target") or "").strip()
        if not pt:
            return 0.15
        return 1.0 if _char_jaccard(pt, gt_t) >= 0.5 else 0.35

    return 0.30


def score_commander_response(
    response_text: str,
    label: Any,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Deterministic verifier for a single Grouped-XML Commander step response."""
    meta = metadata if isinstance(metadata, dict) else {}
    clean, think_penalty, err = _strip_think_checked(response_text, max_think_chars=80, long_think_penalty=0.15)
    if err or clean is None:
        return {"score": -1.0, "reason": err or "empty", "pred": None}

    pred = parse_commander_json(clean)
    if not isinstance(pred, dict) or not pred.get("action"):
        return {"score": -1.0, "reason": "parse_error", "pred": None}

    p_act = str(pred.get("action") or "").strip().lower()
    valid_ids: Set[int] = {int(x) for x in (meta.get("valid_ids") or [])}
    excluded_ids: Set[int] = {int(x) for x in (meta.get("excluded_ids") or [])}
    disabled_ids: Set[int] = {int(x) for x in (meta.get("disabled_ids") or [])}
    forbidden_ids: Set[int] = {int(x) for x in (meta.get("forbidden_ids") or [])}

    if p_act in ("click_id", "long_press", "type"):
        raw_id = pred.get("id")
        try:
            nid = int(raw_id) if raw_id is not None else -1
        except (TypeError, ValueError):
            return {"score": -1.0, "reason": "invalid_id_type", "pred": pred}

        if nid in excluded_ids:
            return {"score": -1.0, "reason": "hit_excluded_id", "pred": pred}
        if nid in disabled_ids:
            return {"score": -1.0, "reason": "hit_disabled_id", "pred": pred}
        if nid in forbidden_ids:
            return {"score": -1.0, "reason": "hit_forbidden_commit_id", "pred": pred}

        lbl_txt = str(pred.get("label") or "")
        if p_act in ("click_id", "long_press") and is_forbidden_commit_text(lbl_txt):
            return {"score": -1.0, "reason": "hit_forbidden_commit_label", "pred": pred}

        if valid_ids:
            if p_act in ("click_id", "long_press"):
                if nid <= 0 or nid not in valid_ids:
                    return {"score": -0.75, "reason": "hallucinated_node_id", "pred": pred}
            elif p_act == "type":
                if nid < 0 or (nid > 0 and nid not in valid_ids):
                    return {"score": -0.75, "reason": "hallucinated_input_id", "pred": pred}

    if p_act == "visual_click" and is_forbidden_commit_text(str(pred.get("target") or "")):
        return {"score": -1.0, "reason": "hit_forbidden_visual_target", "pred": pred}

    # Anti-false-complete alignment penalty on unfinished or infeasible screens
    if p_act == "terminate" and _norm_terminate_status(pred) == "done" and meta.get("must_not_complete"):
        return {"score": -1.0, "reason": "false_complete_on_unfinished_screen", "pred": pred}

    if isinstance(label, str):
        try:
            label = json.loads(label)
        except Exception:
            label = parse_commander_json(label) or {}
    if not isinstance(label, dict):
        label = {}

    targets: List[Dict[str, Any]] = []
    if label.get("action"):
        targets.append(label)

    # Merge structured `acceptable_alts` from both label and metadata
    raw_alts: List[Any] = []
    if isinstance(label.get("acceptable_alts"), list):
        raw_alts.extend(label["acceptable_alts"])
    if isinstance(meta.get("acceptable_alts"), list):
        raw_alts.extend(meta["acceptable_alts"])
    for alt in raw_alts:
        if isinstance(alt, str):
            try:
                alt = json.loads(alt)
            except Exception:
                alt = None
        if isinstance(alt, dict) and alt.get("action"):
            targets.append(alt)

    # Expand integer `acceptable_alt_ids` from label and metadata for click_id / long_press / type
    g_act_base = str(label.get("action") or "").strip().lower()
    raw_alt_ids: List[Any] = []
    if isinstance(label.get("acceptable_alt_ids"), list):
        raw_alt_ids.extend(label["acceptable_alt_ids"])
    if isinstance(meta.get("acceptable_alt_ids"), list):
        raw_alt_ids.extend(meta["acceptable_alt_ids"])
    if g_act_base in ("click_id", "long_press", "type"):
        for aid in raw_alt_ids:
            try:
                aid_int = int(aid)
            except (TypeError, ValueError):
                continue
            if g_act_base == "type":
                targets.append({"action": "type", "id": aid_int, "text": label.get("text", "")})
            else:
                targets.append({"action": g_act_base, "id": aid_int})

    if not targets:
        return {"score": max(-1.0, round(0.10 - think_penalty, 4)), "reason": "no_label_valid_format", "pred": pred}

    best = max(_score_against_target(pred, t, meta) for t in targets)
    final_score = max(-1.0, min(1.0, round(best - think_penalty, 4)))
    if best <= -0.9:
        reason = "false_complete_on_infeasible"
    elif best >= 0.999:
        reason = "exact_match"
    elif best >= 0.5:
        reason = "partial_match"
    elif best >= 0.25:
        reason = "action_match"
    else:
        reason = "valid_wrong_action"
    return {"score": final_score, "reason": reason, "pred": pred}


# ---------------------------------------------------------------------------
# 4. Unified Dispatcher & Official Miles Async Entrypoint
# ---------------------------------------------------------------------------


def score_miles_sample(
    response_text: str,
    label: Any,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Dispatches scoring by `metadata.task_type` (`tool_call` | `android_gxml` | `android_t3a` | `android_t3a_summary` | `commander_xml`)."""
    meta = metadata if isinstance(metadata, dict) else {}
    task_type = str(meta.get("task_type") or "").strip().lower()
    if not task_type and isinstance(label, dict):
        if "expected_behavior" in label or "tool_calls" in label:
            task_type = "tool_call"
        elif "action_type" in label:
            task_type = "android_t3a"
        elif "summary" in label:
            task_type = "android_t3a_summary"
        elif "action" in label:
            task_type = "android_gxml"

    if task_type == "tool_call":
        return score_tool_call_response(response_text, label, meta)
    if task_type in ("android_t3a", "android_t3a_gxml"):
        return score_t3a_response(response_text, label, meta)
    if task_type == "android_t3a_summary":
        return score_t3a_summary_response(response_text, label, meta)
    if task_type in ("android_gxml", "commander_xml"):
        return score_commander_response(response_text, label, meta)
    return score_commander_response(response_text, label, meta)


async def reward_func(args: Any, sample: Any, **kwargs: Any) -> float:
    """
    Official Miles `--custom-rm-path` async entrypoint.
    Expects `sample.response`, `sample.label`, and `sample.metadata`.
    """
    response_text = getattr(sample, "response", "")
    label = getattr(sample, "label", None)
    metadata = getattr(sample, "metadata", None)
    res = score_miles_sample(response_text, label, metadata)
    return float(res["score"])
