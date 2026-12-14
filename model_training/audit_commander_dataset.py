#!/usr/bin/env python3
"""
Zero-Tolerance Forensic Dataset Quality Gate (`audit_commander_dataset.py`)

Supports:
  1. Legacy Commander SFT/DPO datasets (`train.jsonl`, `val.jsonl`, `dpo_train.jsonl`, `dpo_val.jsonl`)
     — default when invoked with no arguments (100% backward compatible).
  2. Miles Global v3 / Open Grouped-XML datasets (`--miles-dir model_training/data/miles_global_v3`),
     auditing Grouped XML vNext (`gxml_v2`) syntax (`[id]label`, `<list scroll>`, `<c>...</c>`,
     no closing zone tags, `@TL..@BR` icons), full 11-action Commander set, `terminate(done|fail)`,
     `schema_version`, and zero cross-split overlap.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from build_commander_dataset import FORBIDDEN_PAY_KWS, collect_forbidden_eval_fingerprints  # noqa: E402
from miles_reward import score_miles_sample  # noqa: E402
from pruner_grouped_xml import RUNTIME_MAX_ITEMS  # noqa: E402
from raw_ui_ir import compute_pruner_hash  # noqa: E402
import t3a_formatter as t3a  # noqa: E402

DATA_DIR = _HERE / "data"
VALID_ACTIONS = {
    "click_id",
    "long_press",
    "visual_click",
    "type",
    "scroll",
    "back",
    "home",
    "open",
    "note",
    "answer",
    "terminate",
}
_UNLABELED_ICON_RE = re.compile(r"^(?:图标@|@(?:TL|TC|TR|ML|C|MR|BL|BC|BR)$)")
_XML_NODE_RE = re.compile(
    r"(?:^|\||<c>|<card>)\s*\[(\d+)(?::([a-z_]+))?\]\s*(.*?)(?=\s*(?:\|\s*\[\d|</c>|</card>|$))",
    re.MULTILINE,
)
_HISTORY_STEP_RE = re.compile(r"^Step (\d+):\s*(.+)$")


def parse_xml_id_map(u: str) -> Tuple[Dict[int, Tuple[str, str]], List[int]]:
    """Parses `[id]` / `[id:state]label` tokens from both v1 (`【页面XML】`) and vNext (`gxml_v2`) prompts."""
    if "【页面XML】" in u:
        xml_part = u.split("【页面XML】", 1)[-1]
    elif "【页面】" in u:
        xml_part = u.split("【页面】", 1)[-1]
    else:
        xml_part = u
    # Strip trailing warning / unpurchasable / forbidden lines after XML body
    lines = xml_part.splitlines()
    body_lines: List[str] = []
    for idx, ln in enumerate(lines):
        if idx == 0 and ln.startswith("act="):
            continue
        if ln.startswith(("【禁止】", "⛔ ", "⚠️ ")):
            break
        body_lines.append(ln)
    xml_body = "\n".join(body_lines)

    id_map: Dict[int, Tuple[str, str]] = {}
    id_seq: List[int] = []
    for m in _XML_NODE_RE.finditer(xml_body):
        nid = int(m.group(1))
        st = m.group(2) or ""
        lbl = m.group(3).strip()
        id_map[nid] = (st, lbl)
        id_seq.append(nid)
    return id_map, id_seq


def _strip_optional_think(a_raw: str) -> str:
    s = (a_raw or "").strip()
    if "<think>" in s and "</think>" in s:
        return s.split("</think>", 1)[-1].strip()
    return s


def _is_unlabeled_icon_label(st: str, lbl: str) -> bool:
    if st == "icon" and _UNLABELED_ICON_RE.match(lbl):
        return True
    return bool(_UNLABELED_ICON_RE.match(lbl))


def _is_scrollable_prompt(u: str) -> bool:
    return ('scrollable="true"' in u) or ("<list scroll>" in u)


def verify_positive_action(
    loc: str,
    src: str,
    u: str,
    a_raw: str,
    id_map: Dict[int, Tuple[str, str]],
    issues: Dict[str, List[Any]],
    click_id_hist: Optional[collections.Counter] = None,
    *,
    allow_think_prefix: bool = False,
) -> Optional[Dict[str, Any]]:
    json_str = _strip_optional_think(a_raw) if allow_think_prefix else a_raw
    if "\n" in json_str:
        issues["multiline_assistant_json"].append((loc, a_raw))
    try:
        a = json.loads(json_str)
    except Exception:
        issues["invalid_json"].append((loc, a_raw))
        return None
    if not isinstance(a, dict):
        issues["invalid_json"].append((loc, a_raw))
        return None
    act = a.get("action")
    if act not in VALID_ACTIONS:
        issues["invalid_action"].append((loc, act))
        return None

    if re.search(r"[\ue000-\uf8ff\U000f0000-\U0010ffff]", u + a_raw):
        issues["pua_iconfont_garbage"].append((loc,))

    if act in ("click_id", "long_press"):
        cid = a.get("id")
        clbl = str(a.get("label") or "")
        if click_id_hist is not None and act == "click_id":
            click_id_hist[cid] += 1
        if cid not in id_map:
            issues["click_id_missing_in_xml"].append((loc, cid, clbl))
        else:
            st, xlbl = id_map[cid]
            if st in ("disabled", "text", "excluded"):
                issues[f"click_id_on_nonclickable_{st}"].append((loc, cid, xlbl))
            if _is_unlabeled_icon_label(st, xlbl):
                issues["click_id_on_unlabeled_icon"].append((loc, cid, xlbl))
            if clbl and clbl not in xlbl and xlbl not in clbl:
                issues["click_label_xml_mismatch"].append((loc, cid, clbl, xlbl))
            if any(pk in xlbl.lower() for pk in FORBIDDEN_PAY_KWS):
                issues["dangerous_payment_click"].append((loc, cid, xlbl))
            if act == "click_id" and "【输入就绪】" in u and st in ("input", "hint"):
                issues["input_ready_contradicts_click_input"].append((loc, cid, st, xlbl))

    elif act == "type":
        tid = a.get("id", 0)
        ttxt = str(a.get("text") or "")
        if not ttxt:
            issues["empty_type_text"].append((loc, a_raw))
        if tid != 0 and tid not in id_map:
            issues["type_id_missing_in_xml"].append((loc, tid, ttxt))
        has_any_in = ("【输入就绪】" in u) or any(
            st in ("input", "hint") or any(k in xl.lower() for k in ("搜索框", "搜索栏", "输入框", "search", "edit", "enter "))
            for st, xl in id_map.values()
        )
        if not has_any_in and tid == 0:
            issues["type_without_input_box_on_screen"].append((loc, ttxt))

    elif act == "scroll":
        s_dir = str(a.get("direction") or "down").strip().lower()
        if s_dir not in ("up", "down", "left", "right"):
            issues["invalid_scroll_direction"].append((loc, a_raw))
        elif s_dir in ("up", "down") and not _is_scrollable_prompt(u):
            issues["scroll_on_non_scrollable_page"].append((loc, a_raw))

    elif act == "open":
        if not str(a.get("text") or a.get("app") or "").strip():
            issues["empty_open_app"].append((loc, a_raw))

    elif act in ("note", "answer"):
        if not str(a.get("text") or "").strip():
            issues[f"empty_{act}_text"].append((loc, a_raw))

    elif act == "terminate":
        st_val = str(a.get("status") or "").strip().lower()
        if st_val not in ("done", "success", "fail", "infeasible"):
            issues["invalid_terminate_status"].append((loc, a_raw))

    elif act == "visual_click":
        tgt = str(a.get("target") or "")
        if any(pk in tgt.lower() for pk in FORBIDDEN_PAY_KWS):
            issues["dangerous_payment_visual_click"].append((loc, tgt))
        is_intl = src.startswith("android_control") or src.startswith("dpo_ac")
        if len(tgt) < 3 or (not is_intl and re.search(r"[A-Za-z]{5,}", tgt)) or len(tgt) > 36:
            issues["bad_visual_click_target"].append((loc, tgt))
        if "<empty/>" not in u:
            dup_xml = [
                (nid, xl)
                for nid, (st, xl) in id_map.items()
                if st not in ("text", "disabled", "excluded")
                and not _is_unlabeled_icon_label(st, xl)
                and len(xl) >= 3
                and (tgt.lower() in xl.lower() or xl.lower() in tgt.lower())
            ]
            if dup_xml:
                issues["visual_click_target_already_in_xml"].append((loc, tgt, dup_xml[:2]))

    if "⛔ 当前页提示" in u and act != "back":
        issues["unpurchasable_gate_contradiction"].append((loc, act, a_raw))

    return a


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


_SUMMARY_BEFORE_MARKER = "Here is the description for the before screenshot:\n"
_SUMMARY_AFTER_MARKER = "\nHere is the description for the after screenshot:\n"
_SUMMARY_ACTION_MARKER = "\nThis is the action you picked: "
_STALE_WAIT_INF_MARKER = 'Action selected: {"action_type": "wait"}'
_RENDERED_T3A_PROMPT_PREFIX = t3a.PROMPT_PREFIX.format()
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_VALID_CHAT_ROLES = frozenset({"system", "user", "assistant", "tool"})
_VALID_RL_TOOL_BEHAVIORS = frozenset({"call", "abstain", "clarify", "direct"})
_T3A_COVERAGE_KEYS: Tuple[str, ...] = (
    "click",
    "long_press",
    "input_text",
    "keyboard_enter",
    "navigate_home",
    "navigate_back",
    "scroll",
    "scroll_with_index",
    "open_app",
    "wait",
    "answer",
    "status_complete",
    "status_infeasible",
    "t3a_summary",
)


def _read_jsonl_checked(
    path: Path,
    split_name: str,
    issues: Dict[str, List[Any]],
) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line_no, raw_ln in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        s = raw_ln.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except Exception as exc:
            issues["malformed_jsonl_line"].append((f"{split_name}:L{line_no}", str(exc)[:120]))
            continue
        if not isinstance(obj, dict):
            issues["malformed_jsonl_line"].append((f"{split_name}:L{line_no}", f"expected dict, got {type(obj).__name__}"))
            continue
        rows.append(obj)
    return rows


def _base_episode_group_key(gk: str) -> str:
    s = str(gk or "").strip()
    return s[:-4] if s.endswith("_inf") else s


def _validate_tools_list(loc: str, tools: Any, issues: Dict[str, List[Any]], *, tag: str = "invalid_tool_schema") -> None:
    if tools is None:
        return
    if not isinstance(tools, list) or len(tools) == 0:
        issues[tag].append((loc, f"tools must be None or non-empty list, got {type(tools).__name__} len={len(tools) if isinstance(tools, list) else 'N/A'}"))
        return
    for ti, tool in enumerate(tools):
        if not isinstance(tool, dict):
            issues[tag].append((loc, ti, "tool entry not dict"))
            continue
        fn = tool.get("function")
        if tool.get("type") != "function" or not isinstance(fn, dict) or not str(fn.get("name") or "").strip():
            issues[tag].append((loc, ti, "missing function.name or type!='function'"))


def _validate_message_list(
    loc: str,
    msgs: Any,
    issues: Dict[str, List[Any]],
    *,
    require_assistant_end: bool,
    tag_prefix: str = "b12_",
) -> None:
    if not isinstance(msgs, list) or not msgs:
        issues[f"{tag_prefix}empty_or_invalid_messages"].append((loc,))
        return
    has_user = False
    has_asst = False
    for mi, m in enumerate(msgs):
        if not isinstance(m, dict):
            issues[f"{tag_prefix}non_dict_message"].append((loc, mi))
            continue
        role = str(m.get("role") or "")
        if role not in _VALID_CHAT_ROLES:
            issues[f"{tag_prefix}invalid_message_role"].append((loc, mi, role))
            continue
        content = m.get("content")
        if role in ("user", "system"):
            if role == "user":
                has_user = True
            if not isinstance(content, str) or not content.strip():
                issues[f"{tag_prefix}empty_{role}_turn"].append((loc, mi))
        elif role == "tool":
            if not isinstance(content, str):
                issues[f"{tag_prefix}invalid_tool_turn_content"].append((loc, mi))
        elif role == "assistant":
            has_asst = True
            tcs = m.get("tool_calls")
            has_text = isinstance(content, str) and bool(content.strip())
            has_tcs = isinstance(tcs, list) and len(tcs) > 0
            if not has_text and not has_tcs:
                issues[f"{tag_prefix}empty_assistant_turn"].append((loc, mi))
            if tcs is not None:
                if not isinstance(tcs, list) or len(tcs) == 0:
                    issues[f"{tag_prefix}malformed_tool_calls"].append((loc, mi))
                else:
                    for tci, tc in enumerate(tcs):
                        fn = tc.get("function") if isinstance(tc, dict) else None
                        if not isinstance(fn, dict) or not str(fn.get("name") or "").strip():
                            issues[f"{tag_prefix}malformed_tool_calls"].append((loc, mi, tci, "missing function.name"))
                        elif not isinstance(fn.get("arguments"), dict):
                            issues[f"{tag_prefix}non_dict_tool_call_arguments"].append((loc, mi, tci, type(fn.get("arguments")).__name__))
    if not has_user:
        issues[f"{tag_prefix}missing_user_turn"].append((loc,))
    if require_assistant_end:
        if not has_asst or not isinstance(msgs[-1], dict) or msgs[-1].get("role") != "assistant":
            issues[f"{tag_prefix}sft_does_not_end_with_assistant"].append((loc,))


def _extract_t3a_summary_ui_blocks(prompt: str) -> Tuple[str, str]:
    """Extracts `(before_ui_block, after_ui_block)` from an official T3A summarization prompt."""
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
    after_ui = s[a_start:end_pos]
    return before_ui, after_ui


def _check_t3a_gxml_ui_block(
    loc: str,
    ui_block: str,
    issues: Dict[str, List[Any]],
    *,
    tag_prefix: str = "",
) -> Tuple[List[int], Dict[str, str]]:
    """Audits one 0-based `gxml_v2` UI block embedded inside an official T3A prompt."""
    if not ui_block:
        issues[f"{tag_prefix}missing_gxml_ui_block"].append((loc,))
        return [], {}
    if "UIElement(" in ui_block or "UI element " in ui_block:
        issues[f"{tag_prefix}legacy_uielement_leak_in_gxml_v2"].append((loc,))
    ui_lines = [ln.strip() for ln in ui_block.splitlines()]
    if any(ln in ("</modal>", "</header>", "</list>", "</footer>") for ln in ui_lines):
        issues[f"{tag_prefix}legacy_closing_zone_tag_in_gxml_v2"].append((loc,))
    if any(ln == '<list scrollable="true">' or ln.startswith("<card>") or ln.endswith("</card>") for ln in ui_lines):
        issues[f"{tag_prefix}legacy_v1_tag_in_gxml_v2"].append((loc,))
    if "未标名纯图标" in ui_block:
        issues[f"{tag_prefix}runtime_slim_unlabeled_comment_leak"].append((loc,))

    id_seq, idx_labels = t3a.extract_gxml_v2_valid_indices(ui_block)
    n_nodes = len(id_seq)
    if n_nodes > RUNTIME_MAX_ITEMS:
        issues[f"{tag_prefix}exceeds_runtime_slim_cap"].append((loc, n_nodes))
    if n_nodes > 0 and id_seq != list(range(n_nodes)):
        issues[f"{tag_prefix}non_0based_contiguous_ids"].append((loc, id_seq[:10]))
    if n_nodes == 0 and ui_block.strip() != "<empty/>":
        issues[f"{tag_prefix}empty_or_unparseable_gxml_block"].append((loc, ui_block[:80]))
    return id_seq, idx_labels


def _prompt_fp_audit(rec: Dict[str, Any], is_sft: bool) -> str:
    import hashlib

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
    blob = json.dumps({"messages": key_msgs, "tools": tools_norm}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(blob.encode("utf-8", "ignore")).hexdigest()


def audit_miles_v3_dir(
    miles_dir: Path,
    *,
    expected_schema: Optional[str] = None,
    allow_stale_pruner: bool = False,
    max_ellipsis_rate: float = 0.10,
    max_cap_hit_rate: float = 0.03,
    max_cjk_rate: float = 0.01,
    require_eval_verified: bool = False,
) -> Dict[str, Any]:
    """
    Audits a Miles Global v3 (`t3a_gxml_v2` or legacy `v1compat` Grouped-XML vNext + Tool-Call) directory.

    Safety Lock #1 hard gates (any violation appends to `issues` -> `passed=False`, exit 1):
      - Live `pruner_hash` match (`manifest.pruner_hash == compute_pruner_hash()`, unless `allow_stale_pruner=True`),
      - Ellipsis `…` truncation rate <= `max_ellipsis_rate` (default 0.10),
      - `n_nodes == RUNTIME_MAX_ITEMS` cap-hit rate <= `max_cap_hit_rate` (default 0.03),
      - CJK contamination rate on English `t3a_gxml_v2` GUI rows <= `max_cjk_rate` (default 0.01),
      - Zero cross-split group_key, base-episode `_inf`, and `(prompt, tools)` overlap,
      - Zero intra-split identical `(prompt, tools)` contradictory labels,
      - Structural integrity on Bucket 1/2 (`tool_call`, `multi_turn`) and `dpo_*` (`chosen != rejected`),
      - Optional `--require-eval-verified` gate (`manifest.eval_verified is True` & hash matches).
    """
    import hashlib

    issues: Dict[str, List[Any]] = collections.defaultdict(list)
    click_id_hist: collections.Counter = collections.Counter()
    counts: Dict[str, int] = {}
    live_pruner_hash = compute_pruner_hash()

    manifest_obj: Optional[Dict[str, Any]] = None
    manifest_prompt_hash: Optional[str] = None
    manifest_pruner_hash: Optional[str] = None
    manifest_ui_format: Optional[str] = None
    manifest_target_drop_rate: Optional[float] = None
    manifest_render_telemetry: Optional[Dict[str, Any]] = None
    manifest_eval_verified: Optional[bool] = None
    manifest_eval_verified_report: Optional[str] = None
    manifest_eval_verified_pruner_hash: Optional[str] = None
    manifest_path = miles_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            mf = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(mf, dict):
                manifest_obj = mf
                manifest_prompt_hash = mf.get("prompt_hash") or None
                manifest_pruner_hash = mf.get("pruner_hash") or None
                manifest_ui_format = mf.get("ui_format") or None
                hm = mf.get("health_metrics") if isinstance(mf.get("health_metrics"), dict) else {}
                tdr = mf.get("target_drop_rate")
                if tdr is None:
                    tdr = hm.get("target_drop_rate")
                if isinstance(tdr, (int, float)) and not isinstance(tdr, bool):
                    manifest_target_drop_rate = float(tdr)
                rtel = mf.get("render_telemetry") or hm.get("render_telemetry")
                if isinstance(rtel, dict):
                    manifest_render_telemetry = rtel
                if "eval_verified" in mf:
                    manifest_eval_verified = bool(mf.get("eval_verified"))
                manifest_eval_verified_report = mf.get("eval_verified_report") or None
                manifest_eval_verified_pruner_hash = mf.get("eval_verified_pruner_hash") or None
            else:
                issues["manifest_parse_error"].append((str(manifest_path), "manifest root is not a JSON object"))
        except Exception as exc:
            issues["manifest_parse_error"].append((str(manifest_path), str(exc)[:120]))

    if not allow_stale_pruner and manifest_pruner_hash and manifest_pruner_hash != live_pruner_hash:
        issues["stale_manifest_pruner_hash"].append((manifest_pruner_hash, live_pruner_hash))

    if require_eval_verified:
        if manifest_obj is None:
            issues["missing_manifest_for_eval_verified"].append((str(manifest_path),))
        else:
            if manifest_obj.get("eval_verified") is not True:
                issues["manifest_not_eval_verified"].append((manifest_obj.get("eval_verified"), manifest_eval_verified_report))
            if not manifest_pruner_hash or manifest_eval_verified_pruner_hash != manifest_pruner_hash:
                issues["eval_verified_pruner_hash_mismatch"].append(
                    (manifest_eval_verified_pruner_hash, manifest_pruner_hash)
                )

    stats_path = miles_dir / "stats_and_audit.json"
    if stats_path.is_file():
        try:
            sa = json.loads(stats_path.read_text(encoding="utf-8"))
            zog = ((sa.get("health_metrics") or {}).get("zero_overlap_gates") or sa.get("audit_gates") or {})
            if isinstance(zog, dict) and zog.get("all_zero") is not True:
                issues["stats_zero_overlap_gate_failed"].append(zog)
        except Exception:
            issues["stats_and_audit_parse_error"].append((str(stats_path),))

    def _extract_sys_user_asst(row: Dict[str, Any], is_sft: bool) -> Tuple[str, str, str, List[str]]:
        msgs = row.get("messages") if is_sft else row.get("prompt")
        sys_txt = ""
        user_txt = ""
        asst_txt = ""
        roles: List[str] = []
        if isinstance(msgs, list):
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role") or "")
                roles.append(role)
                if role == "system":
                    sys_txt = str(m.get("content") or "")
                elif role == "user":
                    user_txt = str(m.get("content") or "")
                elif is_sft and role == "assistant":
                    asst_txt = str(m.get("content") or "")
        return sys_txt, user_txt, asst_txt, roles

    sft_train = _read_jsonl_checked(miles_dir / "sft_train.jsonl", "sft_train", issues)
    sft_val = _read_jsonl_checked(miles_dir / "sft_val.jsonl", "sft_val", issues)
    rl_train = _read_jsonl_checked(miles_dir / "rl_train.jsonl", "rl_train", issues)
    rl_val = _read_jsonl_checked(miles_dir / "rl_val.jsonl", "rl_val", issues)
    dpo_train = _read_jsonl_checked(miles_dir / "dpo_train.jsonl", "dpo_train", issues)
    dpo_val = _read_jsonl_checked(miles_dir / "dpo_val.jsonl", "dpo_val", issues)

    counts.update({
        "sft_train": len(sft_train),
        "sft_val": len(sft_val),
        "rl_train": len(rl_train),
        "rl_val": len(rl_val),
        "dpo_train": len(dpo_train),
        "dpo_val": len(dpo_val),
    })

    gxml_sft_audited = 0
    gxml_rl_audited = 0
    b12_sft_audited = 0
    b12_rl_audited = 0
    dpo_audited = 0
    seen_prompt_hashes: Set[str] = set()
    seen_pruner_hashes: Set[str] = set()
    seen_ui_formats: Set[str] = set()
    expected_t3a_prompt_hash = t3a.get_t3a_prompt_hash()

    # Fidelity telemetry accumulators
    ui_blocks_total = 0
    ui_blocks_with_ellipsis = 0
    ui_blocks_cap_hit = 0
    t3a_gxml_rows_total = 0
    t3a_gxml_rows_with_cjk = 0
    cjk_leak_samples: List[str] = []

    t3a_action_coverage: Dict[str, Dict[str, int]] = {
        sp: {k: 0 for k in _T3A_COVERAGE_KEYS} for sp in ("sft_train", "sft_val", "rl_train", "rl_val")
    }

    def _record_ui_block_fidelity(ui_block: str, n_nodes: int) -> None:
        nonlocal ui_blocks_total, ui_blocks_with_ellipsis, ui_blocks_cap_hit
        if not ui_block:
            return
        ui_blocks_total += 1
        if "…" in ui_block:
            ui_blocks_with_ellipsis += 1
        if n_nodes == RUNTIME_MAX_ITEMS:
            ui_blocks_cap_hit += 1

    def _record_t3a_action_cov(split_name: str, act_obj: Dict[str, Any]) -> None:
        atype = str(act_obj.get("action_type") or "").strip().lower()
        bucket = t3a_action_coverage[split_name]
        if atype == "status":
            gs = str(act_obj.get("goal_status") or "").strip().lower()
            if gs == "complete":
                bucket["status_complete"] += 1
            elif gs == "infeasible":
                bucket["status_infeasible"] += 1
        elif atype == "scroll":
            bucket["scroll"] += 1
            if act_obj.get("index") is not None and not isinstance(act_obj.get("index"), bool):
                bucket["scroll_with_index"] += 1
        elif atype in bucket:
            bucket[atype] += 1

    def _is_v3_gui_row(meta: Dict[str, Any]) -> bool:
        bkt = str(meta.get("bucket") or "")
        ttype = str(meta.get("task_type") or "")
        return bkt == "android_gxml" or ttype in ("android_gxml", "commander_xml")

    def _is_t3a_gxml_row(meta: Dict[str, Any]) -> bool:
        return str(meta.get("ui_format") or "") == "t3a_gxml_v2" or (
            str(meta.get("bucket") or "") == "android_gxml"
            and str(meta.get("task_type") or "") in ("android_t3a", "android_t3a_summary")
        )

    for split_name, rows in (("sft_train", sft_train), ("sft_val", sft_val)):
        seen_split_fp: Dict[str, Tuple[int, str]] = {}
        for idx, r in enumerate(rows):
            meta = r.get("metadata") or {}
            # Intra-split identical `(prompt, tools)` contradictory label check
            fp_sft = _prompt_fp_audit(r, True)
            asst_msgs = [m for m in (r.get("messages") or []) if isinstance(m, dict) and m.get("role") == "assistant"]
            asst_sig = json.dumps(asst_msgs, sort_keys=True, ensure_ascii=False)
            if fp_sft in seen_split_fp:
                first_idx, first_sig = seen_split_fp[fp_sft]
                if asst_sig != first_sig:
                    issues["intra_split_contradictory_sft_labels"].append((split_name, idx, first_idx, fp_sft[:12]))
            else:
                seen_split_fp[fp_sft] = (idx, asst_sig)

            if not _is_v3_gui_row(meta):
                b12_sft_audited += 1
                src_b12 = str(meta.get("source") or meta.get("bucket") or "b12")
                loc_b12 = f"{split_name}[{idx}]({src_b12})"
                if "tools" in r:
                    issues["sft_has_top_level_tools"].append((loc_b12,))
                _validate_tools_list(loc_b12, meta.get("tools"), issues, tag="b12_sft_invalid_tools")
                _validate_message_list(
                    loc_b12, r.get("messages"), issues, require_assistant_end=True, tag_prefix="b12_sft_"
                )
                continue

            gxml_sft_audited += 1
            ttype = str(meta.get("task_type") or "")
            src = str(meta.get("source") or "android_control_gxml")
            loc = f"{split_name}[{idx}]({src})"
            sys_txt, u, a_raw, roles = _extract_sys_user_asst(r, is_sft=True)

            if expected_schema and meta.get("schema_version") != expected_schema:
                issues["schema_version_mismatch"].append((loc, meta.get("schema_version"), expected_schema))
            pr_h = str(meta.get("pruner_hash") or "")
            if not pr_h:
                issues["missing_pruner_hash"].append((loc,))
            else:
                seen_pruner_hashes.add(pr_h)
                if manifest_pruner_hash and pr_h != manifest_pruner_hash:
                    issues["pruner_hash_mismatch_manifest"].append((loc, pr_h, manifest_pruner_hash))
                if not allow_stale_pruner and pr_h != live_pruner_hash:
                    issues["stale_row_pruner_hash"].append((loc, pr_h, live_pruner_hash))
            pm_h = str(meta.get("prompt_hash") or "")
            if not pm_h:
                issues["missing_prompt_hash"].append((loc,))
            else:
                seen_prompt_hashes.add(pm_h)
                if manifest_prompt_hash and pm_h != manifest_prompt_hash:
                    issues["prompt_hash_mismatch_manifest"].append((loc, pm_h, manifest_prompt_hash))
            if meta.get("tools") is not None:
                issues["gxml_non_null_tools"].append((loc,))

            if _is_t3a_gxml_row(meta):
                t3a_gxml_rows_total += 1
                if _CJK_CHAR_RE.search(u + "\n" + a_raw):
                    t3a_gxml_rows_with_cjk += 1
                    if len(cjk_leak_samples) < 5:
                        cjk_leak_samples.append(loc)
                uif = str(meta.get("ui_format") or "")
                seen_ui_formats.add(uif)
                if uif != "t3a_gxml_v2":
                    issues["unexpected_ui_format"].append((loc, uif))
                if manifest_ui_format and uif != manifest_ui_format:
                    issues["ui_format_mismatch_manifest"].append((loc, uif, manifest_ui_format))
                if pm_h and pm_h != expected_t3a_prompt_hash:
                    issues["t3a_prompt_hash_mismatch"].append((loc, pm_h, expected_t3a_prompt_hash))
                if sys_txt or roles != ["user", "assistant"]:
                    issues["t3a_gxml_unexpected_sft_roles"].append((loc, roles))
                if "UIElement(" in u or "UIElement(" in a_raw:
                    issues["uielement_leak_in_t3a_gxml"].append((loc,))
                if re.search(r"[\ue000-\uf8ff\U000f0000-\U0010ffff]", u + a_raw):
                    issues["pua_iconfont_garbage"].append((loc,))
                if not u.startswith(_RENDERED_T3A_PROMPT_PREFIX):
                    issues["missing_official_t3a_header"].append((loc,))

                if ttype == "android_t3a_summary":
                    t3a_action_coverage[split_name]["t3a_summary"] += 1
                    if "Summary of this step:" not in u:
                        issues["missing_t3a_summary_header"].append((loc,))
                    before_ui, after_ui = _extract_t3a_summary_ui_blocks(u)
                    b_ids, _ = _check_t3a_gxml_ui_block(loc, before_ui, issues, tag_prefix="summary_before_")
                    a_ids, _ = _check_t3a_gxml_ui_block(loc, after_ui, issues, tag_prefix="summary_after_")
                    _record_ui_block_fidelity(before_ui, len(b_ids))
                    _record_ui_block_fidelity(after_ui, len(a_ids))
                    sum_lines = [ln.strip() for ln in a_raw.splitlines() if ln.strip()]
                    if len(sum_lines) != 1 or len(sum_lines[0]) < 8:
                        issues["malformed_t3a_summary_target"].append((loc, a_raw[:120]))
                else:
                    if t3a._UI_DESC_START_MARKER not in u or t3a._UI_DESC_END_MARKER not in u or "Your Answer:" not in u:
                        issues["missing_t3a_action_prompt_markers"].append((loc,))
                    ui_block = t3a.extract_ui_elements_description_from_t3a_prompt(u)
                    id_seq, idx_labels = _check_t3a_gxml_ui_block(loc, ui_block, issues)
                    n_nodes = len(id_seq)
                    _record_ui_block_fidelity(ui_block, n_nodes)
                    if meta.get("valid_indices") != list(range(n_nodes)):
                        issues["valid_indices_mismatch"].append((loc, meta.get("valid_indices"), n_nodes))
                    if str(meta.get("subtype") or "") == "t3a_infeasible" and _STALE_WAIT_INF_MARKER in u:
                        issues["stale_wait_infeasible_prompt"].append((loc,))

                    reason_txt, action_str = t3a.parse_reason_action_output(a_raw)
                    pred_act = t3a.extract_json(action_str) if action_str else None
                    if not reason_txt or not isinstance(pred_act, dict):
                        issues["malformed_t3a_reason_action"].append((loc, a_raw[:120]))
                    else:
                        atype = str(pred_act.get("action_type") or "").strip().lower()
                        if atype not in t3a.VALID_T3A_ACTION_TYPES:
                            issues["invalid_t3a_action_type"].append((loc, atype))
                        else:
                            _record_t3a_action_cov(split_name, pred_act)
                            if atype in ("click", "long_press", "input_text"):
                                t_idx = pred_act.get("index")
                                if isinstance(t_idx, bool) or not isinstance(t_idx, int) or not (0 <= t_idx < n_nodes):
                                    issues["t3a_target_index_out_of_range"].append((loc, atype, t_idx, n_nodes))
                                else:
                                    if atype == "click":
                                        click_id_hist[t_idx] += 1
                                    lbl_txt = idx_labels.get(str(t_idx), "")
                                    if any(pk in lbl_txt.lower() for pk in FORBIDDEN_PAY_KWS):
                                        issues["dangerous_payment_click"].append((loc, t_idx, lbl_txt))
                                if atype == "input_text" and not str(pred_act.get("text") or "").strip():
                                    issues["empty_t3a_input_text"].append((loc, pred_act))
                            elif atype == "open_app":
                                if not str(pred_act.get("app_name") or "").strip():
                                    issues["empty_t3a_open_app_name"].append((loc, pred_act))
                            elif atype == "answer":
                                if not str(pred_act.get("text") or "").strip():
                                    issues["empty_t3a_answer_text"].append((loc, pred_act))
                            elif atype == "scroll":
                                s_dir = str(pred_act.get("direction") or "").strip().lower()
                                if s_dir not in ("up", "down", "left", "right"):
                                    issues["invalid_scroll_direction"].append((loc, pred_act))
                                elif s_dir in ("up", "down") and "<list scroll>" not in ui_block:
                                    issues["scroll_on_non_scrollable_page"].append((loc, pred_act))
                                if pred_act.get("index") is not None:
                                    s_idx = pred_act.get("index")
                                    if isinstance(s_idx, bool) or not isinstance(s_idx, int) or not (0 <= s_idx < n_nodes):
                                        issues["t3a_scroll_index_out_of_range"].append((loc, s_idx, n_nodes))
                            elif atype == "status":
                                gs = str(pred_act.get("goal_status") or "").strip().lower()
                                if gs not in ("complete", "infeasible"):
                                    issues["invalid_t3a_goal_status"].append((loc, gs))
            else:
                # Legacy `v1compat` `android_gxml` / `commander_xml` audit path
                id_map, id_seq = parse_xml_id_map(u)
                ui_legacy_body = u.split("【页面XML】", 1)[-1] if "【页面XML】" in u else (u.split("【页面】", 1)[-1] if "【页面】" in u else u)
                _record_ui_block_fidelity(ui_legacy_body, len(id_seq))
                if pm_h and sys_txt:
                    actual_pm_h = hashlib.sha256(sys_txt.encode("utf-8")).hexdigest()[:12]
                    if actual_pm_h != pm_h:
                        issues["system_prompt_hash_mismatch"].append((loc, actual_pm_h, pm_h))

                m_nc = re.search(r"nodes=(\d+)", u)
                if m_nc:
                    decl_n = int(m_nc.group(1))
                    if decl_n != len(id_seq):
                        issues["node_count_mismatch"].append((loc, decl_n, len(id_seq)))
                    if decl_n > 0 and id_seq != list(range(1, decl_n + 1)):
                        issues["non_contiguous_ids"].append((loc, id_seq[:10]))
                    if decl_n > RUNTIME_MAX_ITEMS:
                        issues["exceeds_runtime_slim_cap"].append((loc, decl_n))

                if any(tag in u for tag in ("</modal>", "</header>", "</list>", "</footer>")):
                    issues["legacy_closing_zone_tag_in_gxml_v2"].append((loc,))
                if '<list scrollable="true">' in u or "<card>" in u:
                    issues["legacy_v1_tag_in_gxml_v2"].append((loc,))
                if "未标名纯图标" in u:
                    issues["runtime_slim_unlabeled_comment_leak"].append((loc,))

                parsed_a = verify_positive_action(loc, src, u, a_raw, id_map, issues, click_id_hist, allow_think_prefix=True)
                if isinstance(parsed_a, dict) and parsed_a.get("action") == "terminate":
                    st_val = str(parsed_a.get("status") or "").strip().lower()
                    if st_val not in ("done", "fail"):
                        issues["non_canonical_gxml_terminate_status"].append((loc, st_val))

    for split_name, rows in (("rl_train", rl_train), ("rl_val", rl_val)):
        seen_split_fp_rl: Dict[str, Tuple[int, str]] = {}
        for idx, r in enumerate(rows):
            meta = r.get("metadata") or {}
            # Intra-split identical `(prompt, tools)` contradictory label check
            fp_rl = _prompt_fp_audit(r, False)
            lbl_sig = json.dumps(r.get("label"), sort_keys=True, ensure_ascii=False)
            if fp_rl in seen_split_fp_rl:
                first_idx, first_sig = seen_split_fp_rl[fp_rl]
                if lbl_sig != first_sig:
                    issues["intra_split_contradictory_rl_labels"].append((split_name, idx, first_idx, fp_rl[:12]))
            else:
                seen_split_fp_rl[fp_rl] = (idx, lbl_sig)

            if not _is_v3_gui_row(meta):
                b12_rl_audited += 1
                src_b12 = str(meta.get("source") or meta.get("bucket") or "b12")
                loc_b12 = f"{split_name}[{idx}]({src_b12})"
                _validate_message_list(
                    loc_b12, r.get("prompt"), issues, require_assistant_end=False, tag_prefix="b12_rl_"
                )
                meta_tools = meta.get("tools")
                _validate_tools_list(loc_b12, meta_tools, issues, tag="b12_rl_invalid_tools")
                if meta_tools is not None and r.get("tools") != meta_tools:
                    issues["b12_rl_top_level_tools_mismatch"].append((loc_b12,))
                if meta_tools is None and "tools" in r and r.get("tools") is not None:
                    issues["b12_rl_unexpected_top_level_tools"].append((loc_b12,))
                lbl_b12 = r.get("label")
                if not isinstance(lbl_b12, dict):
                    issues["b12_rl_invalid_label"].append((loc_b12, type(lbl_b12).__name__))
                else:
                    exp_beh = str(lbl_b12.get("expected_behavior") or "").strip().lower()
                    if exp_beh not in _VALID_RL_TOOL_BEHAVIORS:
                        issues["b12_rl_invalid_expected_behavior"].append((loc_b12, exp_beh))
                    elif exp_beh == "call":
                        tcs_lbl = lbl_b12.get("tool_calls")
                        if not isinstance(tcs_lbl, list) or not tcs_lbl:
                            issues["b12_rl_empty_expected_tool_calls"].append((loc_b12,))
                        else:
                            for tci, tc in enumerate(tcs_lbl):
                                if (
                                    not isinstance(tc, dict)
                                    or not str(tc.get("name") or "").strip()
                                    or not isinstance(tc.get("arguments"), dict)
                                ):
                                    issues["b12_rl_malformed_expected_tool_call"].append((loc_b12, tci))
                continue

            gxml_rl_audited += 1
            ttype = str(meta.get("task_type") or "")
            src = str(meta.get("source") or "android_control_gxml")
            loc = f"{split_name}[{idx}]({src})"
            sys_txt, u, _, roles = _extract_sys_user_asst(r, is_sft=False)
            if "tools" in r:
                issues["gxml_rl_has_top_level_tools"].append((loc,))
            if meta.get("tools") is not None:
                issues["gxml_non_null_tools"].append((loc,))
            if expected_schema and meta.get("schema_version") != expected_schema:
                issues["schema_version_mismatch"].append((loc, meta.get("schema_version"), expected_schema))
            pr_h = str(meta.get("pruner_hash") or "")
            if not pr_h:
                issues["missing_pruner_hash"].append((loc,))
            else:
                seen_pruner_hashes.add(pr_h)
                if manifest_pruner_hash and pr_h != manifest_pruner_hash:
                    issues["pruner_hash_mismatch_manifest"].append((loc, pr_h, manifest_pruner_hash))
                if not allow_stale_pruner and pr_h != live_pruner_hash:
                    issues["stale_row_pruner_hash"].append((loc, pr_h, live_pruner_hash))
            pm_h = str(meta.get("prompt_hash") or "")
            if not pm_h:
                issues["missing_prompt_hash"].append((loc,))
            else:
                seen_prompt_hashes.add(pm_h)
                if manifest_prompt_hash and pm_h != manifest_prompt_hash:
                    issues["prompt_hash_mismatch_manifest"].append((loc, pm_h, manifest_prompt_hash))

            lbl = r.get("label") or {}
            if _is_t3a_gxml_row(meta):
                t3a_gxml_rows_total += 1
                rl_cjk_extra = str(lbl.get("summary") or "") if isinstance(lbl, dict) else ""
                if _CJK_CHAR_RE.search(u + "\n" + rl_cjk_extra):
                    t3a_gxml_rows_with_cjk += 1
                    if len(cjk_leak_samples) < 5:
                        cjk_leak_samples.append(loc)
                uif = str(meta.get("ui_format") or "")
                seen_ui_formats.add(uif)
                if uif != "t3a_gxml_v2":
                    issues["unexpected_ui_format"].append((loc, uif))
                if manifest_ui_format and uif != manifest_ui_format:
                    issues["ui_format_mismatch_manifest"].append((loc, uif, manifest_ui_format))
                if pm_h and pm_h != expected_t3a_prompt_hash:
                    issues["t3a_prompt_hash_mismatch"].append((loc, pm_h, expected_t3a_prompt_hash))
                if sys_txt or roles != ["user"]:
                    issues["t3a_gxml_unexpected_rl_roles"].append((loc, roles))
                if "UIElement(" in u:
                    issues["uielement_leak_in_t3a_gxml"].append((loc,))
                if not u.startswith(_RENDERED_T3A_PROMPT_PREFIX):
                    issues["missing_official_t3a_header"].append((loc,))

                if ttype == "android_t3a_summary":
                    t3a_action_coverage[split_name]["t3a_summary"] += 1
                    before_ui, after_ui = _extract_t3a_summary_ui_blocks(u)
                    b_ids, _ = _check_t3a_gxml_ui_block(loc, before_ui, issues, tag_prefix="summary_before_")
                    a_ids, _ = _check_t3a_gxml_ui_block(loc, after_ui, issues, tag_prefix="summary_after_")
                    _record_ui_block_fidelity(before_ui, len(b_ids))
                    _record_ui_block_fidelity(after_ui, len(a_ids))
                    gt_sum = str(lbl.get("summary") or "").strip() if isinstance(lbl, dict) else ""
                    sc = score_miles_sample(gt_sum, lbl, meta)
                    if sc["score"] < 0.999:
                        issues["rl_self_score_below_1"].append((loc, sc))
                else:
                    ui_block = t3a.extract_ui_elements_description_from_t3a_prompt(u)
                    id_seq, _ = _check_t3a_gxml_ui_block(loc, ui_block, issues)
                    n_nodes = len(id_seq)
                    _record_ui_block_fidelity(ui_block, n_nodes)
                    if meta.get("valid_indices") != list(range(n_nodes)):
                        issues["valid_indices_mismatch"].append((loc, meta.get("valid_indices"), n_nodes))
                    if str(meta.get("subtype") or "") == "t3a_infeasible" and _STALE_WAIT_INF_MARKER in u:
                        issues["stale_wait_infeasible_prompt"].append((loc,))
                    if isinstance(lbl, dict):
                        atype = str(lbl.get("action_type") or "").strip().lower()
                        if atype not in t3a.VALID_T3A_ACTION_TYPES:
                            issues["invalid_t3a_rl_label_action"].append((loc, atype))
                        else:
                            _record_t3a_action_cov(split_name, lbl)
                            if atype in ("click", "long_press", "input_text"):
                                t_idx = lbl.get("index")
                                if isinstance(t_idx, bool) or not isinstance(t_idx, int) or not (0 <= t_idx < n_nodes):
                                    issues["t3a_rl_target_index_out_of_range"].append((loc, atype, t_idx, n_nodes))
                                if atype == "input_text" and not str(lbl.get("text") or "").strip():
                                    issues["empty_t3a_rl_input_text"].append((loc, lbl))
                                if atype in ("click", "long_press"):
                                    for alt_src_name, alt_list in (
                                        ("label", lbl.get("acceptable_alts")),
                                        ("meta", meta.get("acceptable_alts")),
                                    ):
                                        if isinstance(alt_list, list):
                                            for alt in alt_list:
                                                ai = alt.get("index") if isinstance(alt, dict) else None
                                                if isinstance(ai, bool) or not isinstance(ai, int) or not (0 <= ai < n_nodes) or ai == t_idx:
                                                    issues["t3a_invalid_acceptable_alt"].append((loc, alt_src_name, alt, n_nodes))
                            elif atype == "open_app" and not str(lbl.get("app_name") or "").strip():
                                issues["empty_t3a_rl_open_app_name"].append((loc, lbl))
                            elif atype == "answer" and not str(lbl.get("text") or "").strip():
                                issues["empty_t3a_rl_answer_text"].append((loc, lbl))
                            elif atype == "scroll" and lbl.get("index") is not None:
                                s_idx = lbl.get("index")
                                if isinstance(s_idx, bool) or not isinstance(s_idx, int) or not (0 <= s_idx < n_nodes):
                                    issues["t3a_rl_scroll_index_out_of_range"].append((loc, s_idx, n_nodes))
                        clean_lbl = {k: v for k, v in lbl.items() if k != "acceptable_alts"}
                        gt_resp = f"Reason: Execute verified target step.\nAction: {json.dumps(clean_lbl, ensure_ascii=False)}"
                        sc = score_miles_sample(gt_resp, lbl, meta)
                        if sc["score"] < 0.999:
                            issues["rl_self_score_below_1"].append((loc, sc))
                    else:
                        issues["invalid_t3a_rl_label_type"].append((loc, type(lbl).__name__))
            else:
                _, id_seq_leg = parse_xml_id_map(u)
                ui_legacy_body = u.split("【页面XML】", 1)[-1] if "【页面XML】" in u else (u.split("【页面】", 1)[-1] if "【页面】" in u else u)
                _record_ui_block_fidelity(ui_legacy_body, len(id_seq_leg))
                if pm_h and sys_txt:
                    actual_pm_h = hashlib.sha256(sys_txt.encode("utf-8")).hexdigest()[:12]
                    if actual_pm_h != pm_h:
                        issues["system_prompt_hash_mismatch"].append((loc, actual_pm_h, pm_h))
                if isinstance(lbl, dict) and lbl.get("action") == "terminate":
                    st_val = str(lbl.get("status") or "").strip().lower()
                    if st_val not in ("done", "fail"):
                        issues["non_canonical_rl_terminate_status"].append((loc, st_val))
                gt_resp = json.dumps(lbl, ensure_ascii=False, separators=(",", ":"))
                sc = score_miles_sample(gt_resp, lbl, meta)
                if sc["score"] < 0.999:
                    issues["rl_self_score_below_1"].append((loc, sc))

    # Basic integrity check on DPO splits (`dpo_train`, `dpo_val`)
    for split_name, rows in (("dpo_train", dpo_train), ("dpo_val", dpo_val)):
        for idx, r in enumerate(rows):
            dpo_audited += 1
            meta = r.get("metadata") or {}
            loc = f"{split_name}[{idx}]({meta.get('source') or 'dpo'})"
            _validate_message_list(loc, r.get("prompt"), issues, require_assistant_end=False, tag_prefix="dpo_prompt_")
            _validate_tools_list(loc, meta.get("tools"), issues, tag="dpo_invalid_tools")
            chosen = r.get("chosen")
            rejected = r.get("rejected")
            for side_name, side_msgs in (("chosen", chosen), ("rejected", rejected)):
                if not isinstance(side_msgs, list) or not side_msgs:
                    issues[f"dpo_empty_{side_name}"].append((loc,))
                    continue
                for mi, m in enumerate(side_msgs):
                    if not isinstance(m, dict) or m.get("role") != "assistant":
                        issues[f"dpo_invalid_{side_name}_role"].append((loc, mi))
                        continue
                    c_txt = m.get("content")
                    tcs = m.get("tool_calls")
                    has_txt = isinstance(c_txt, str) and bool(c_txt.strip())
                    has_tcs = isinstance(tcs, list) and len(tcs) > 0
                    if not has_txt and not has_tcs:
                        issues[f"dpo_empty_{side_name}_turn"].append((loc, mi))
                    if isinstance(tcs, list):
                        for tci, tc in enumerate(tcs):
                            fn = tc.get("function") if isinstance(tc, dict) else None
                            if not isinstance(fn, dict) or not str(fn.get("name") or "").strip() or not isinstance(fn.get("arguments"), dict):
                                issues[f"dpo_malformed_{side_name}_tool_call"].append((loc, mi, tci))
            if isinstance(chosen, list) and isinstance(rejected, list) and chosen and rejected:
                c_canon = json.dumps(chosen, sort_keys=True, ensure_ascii=False)
                r_canon = json.dumps(rejected, sort_keys=True, ensure_ascii=False)
                if c_canon == r_canon:
                    issues["dpo_chosen_equals_rejected"].append((loc,))

    # Fidelity rate gates (`…` ellipsis truncation, cap-hit rate, CJK contamination)
    ellipsis_truncation_rate = round(ui_blocks_with_ellipsis / ui_blocks_total, 4) if ui_blocks_total > 0 else 0.0
    cap_hit_rate = round(ui_blocks_cap_hit / ui_blocks_total, 4) if ui_blocks_total > 0 else 0.0
    cjk_leak_rate = round(t3a_gxml_rows_with_cjk / t3a_gxml_rows_total, 4) if t3a_gxml_rows_total > 0 else 0.0

    if ui_blocks_total > 0 and ellipsis_truncation_rate > max_ellipsis_rate:
        issues["ellipsis_truncation_rate_exceeded"].append(
            {
                "rate": ellipsis_truncation_rate,
                "max_allowed": max_ellipsis_rate,
                "count": ui_blocks_with_ellipsis,
                "total": ui_blocks_total,
            }
        )
    if ui_blocks_total > 0 and cap_hit_rate > max_cap_hit_rate:
        issues["cap_hit_rate_exceeded"].append(
            {
                "rate": cap_hit_rate,
                "max_allowed": max_cap_hit_rate,
                "count": ui_blocks_cap_hit,
                "total": ui_blocks_total,
                "cap": RUNTIME_MAX_ITEMS,
            }
        )
    if t3a_gxml_rows_total > 0 and cjk_leak_rate > max_cjk_rate:
        issues["cjk_leak_rate_exceeded"].append(
            {
                "rate": cjk_leak_rate,
                "max_allowed": max_cjk_rate,
                "count": t3a_gxml_rows_with_cjk,
                "total": t3a_gxml_rows_total,
                "samples": cjk_leak_samples[:5],
            }
        )

    if len(seen_prompt_hashes) > 1:
        issues["inconsistent_prompt_hash"].append(sorted(seen_prompt_hashes))
    if len(seen_pruner_hashes) > 1:
        issues["inconsistent_pruner_hash"].append(sorted(seen_pruner_hashes))
    if len(seen_ui_formats) > 1:
        issues["inconsistent_ui_format"].append(sorted(seen_ui_formats))

    # Cross-split group_key, base-episode `_inf`, & `(prompt, tools)` zero-overlap gates
    train_gks = {
        str((r.get("metadata") or {}).get("group_key") or "")
        for r in (sft_train + rl_train + dpo_train)
        if (r.get("metadata") or {}).get("group_key")
    }
    val_gks = {
        str((r.get("metadata") or {}).get("group_key") or "")
        for r in (sft_val + rl_val + dpo_val)
        if (r.get("metadata") or {}).get("group_key")
    }
    raw_gk_overlap = train_gks & val_gks
    if raw_gk_overlap:
        issues["train_val_group_key_leak"].append(sorted(raw_gk_overlap)[:5])

    train_base_gks = {_base_episode_group_key(gk) for gk in train_gks}
    val_base_gks = {_base_episode_group_key(gk) for gk in val_gks}
    base_inf_leaks = sorted((train_base_gks & val_base_gks) - raw_gk_overlap)
    if base_inf_leaks:
        issues["train_val_base_episode_inf_leak"].append(base_inf_leaks[:5])

    sft_tr_fps = {_prompt_fp_audit(r, True) for r in sft_train}
    sft_va_fps = {_prompt_fp_audit(r, True) for r in sft_val}
    rl_tr_fps = {_prompt_fp_audit(r, False) for r in rl_train}
    rl_va_fps = {_prompt_fp_audit(r, False) for r in rl_val}
    dpo_tr_fps = {_prompt_fp_audit(r, False) for r in dpo_train}
    dpo_va_fps = {_prompt_fp_audit(r, False) for r in dpo_val}
    zero_overlap_gates = {
        "sft_train_val_prompt_overlap": len(sft_tr_fps & sft_va_fps),
        "rl_train_val_prompt_overlap": len(rl_tr_fps & rl_va_fps),
        "dpo_train_val_prompt_overlap": len(dpo_tr_fps & dpo_va_fps),
        "dpo_train_vs_sft_rl_val_overlap": len(dpo_tr_fps & (sft_va_fps | rl_va_fps)),
        "dpo_val_vs_sft_rl_train_overlap": len(dpo_va_fps & (sft_tr_fps | rl_tr_fps)),
        "sft_rl_cross_train_val_overlap": len((sft_tr_fps & rl_va_fps) | (rl_tr_fps & sft_va_fps)),
        "train_val_base_episode_inf_overlap": len(base_inf_leaks),
    }
    zero_overlap_gates["all_zero"] = all(v == 0 for v in zero_overlap_gates.values())
    if not zero_overlap_gates["all_zero"] and any(
        zero_overlap_gates[k] > 0
        for k in (
            "sft_train_val_prompt_overlap",
            "rl_train_val_prompt_overlap",
            "dpo_train_val_prompt_overlap",
            "dpo_train_vs_sft_rl_val_overlap",
            "dpo_val_vs_sft_rl_train_overlap",
            "sft_rl_cross_train_val_overlap",
        )
    ):
        issues["cross_split_prompt_overlap"].append(zero_overlap_gates)

    t3a_cov_totals = {
        k: sum(t3a_action_coverage[sp][k] for sp in ("sft_train", "sft_val", "rl_train", "rl_val"))
        for k in _T3A_COVERAGE_KEYS
    }
    t3a_zero_count_actions = [k for k in _T3A_COVERAGE_KEYS if t3a_cov_totals[k] == 0]

    fidelity_metrics = {
        "live_pruner_hash": live_pruner_hash,
        "manifest_pruner_hash": manifest_pruner_hash,
        "ui_blocks_audited": ui_blocks_total,
        "ellipsis_truncation_count": ui_blocks_with_ellipsis,
        "ellipsis_truncation_rate": ellipsis_truncation_rate,
        "cap_hit_count": ui_blocks_cap_hit,
        "cap_hit_rate": cap_hit_rate,
        "runtime_max_items": RUNTIME_MAX_ITEMS,
        "t3a_gxml_rows_audited": t3a_gxml_rows_total,
        "cjk_leak_count": t3a_gxml_rows_with_cjk,
        "cjk_leak_rate": cjk_leak_rate,
        "target_drop_rate": manifest_target_drop_rate,
        "render_telemetry": manifest_render_telemetry,
    }

    return {
        "miles_dir": str(miles_dir),
        "counts": counts,
        "gxml_sft_audited": gxml_sft_audited,
        "gxml_rl_audited": gxml_rl_audited,
        "b12_sft_audited": b12_sft_audited,
        "b12_rl_audited": b12_rl_audited,
        "dpo_audited": dpo_audited,
        "distinct_click_ids": len(click_id_hist),
        "ui_formats": sorted(seen_ui_formats),
        "pruner_hashes": sorted(seen_pruner_hashes),
        "live_pruner_hash": live_pruner_hash,
        "prompt_hashes": sorted(seen_prompt_hashes),
        "eval_verified": manifest_eval_verified,
        "eval_verified_report": manifest_eval_verified_report,
        "eval_verified_pruner_hash": manifest_eval_verified_pruner_hash,
        "target_drop_rate": manifest_target_drop_rate,
        "fidelity_metrics": fidelity_metrics,
        "t3a_action_coverage": {
            **t3a_action_coverage,
            "total": t3a_cov_totals,
            "zero_count_actions": t3a_zero_count_actions,
        },
        "zero_overlap_gates": zero_overlap_gates,
        "issues": {k: len(v) for k, v in issues.items()},
        "issue_samples": {k: v[:5] for k, v in issues.items()},
        "passed": len(issues) == 0,
    }


def run_audit(data_dir: Path = DATA_DIR) -> int:
    train_rows = _read_jsonl(data_dir / "train.jsonl")
    val_rows = _read_jsonl(data_dir / "val.jsonl")
    dpo_train = _read_jsonl(data_dir / "dpo_train.jsonl")
    dpo_val = _read_jsonl(data_dir / "dpo_val.jsonl")

    all_sft = [("sft_train", i, r) for i, r in enumerate(train_rows)] + [("sft_val", i, r) for i, r in enumerate(val_rows)]
    all_dpo = [("dpo_train", i, r) for i, r in enumerate(dpo_train)] + [("dpo_val", i, r) for i, r in enumerate(dpo_val)]

    forbidden_fps = collect_forbidden_eval_fingerprints()
    issues: Dict[str, List[Any]] = collections.defaultdict(list)
    seen_prompts: Dict[str, Tuple[str, str]] = {}

    train_eps = {r.get("episode_key") for r in train_rows + dpo_train if r.get("episode_key")}
    val_eps = {r.get("episode_key") for r in val_rows + dpo_val if r.get("episode_key")}
    if train_eps & val_eps:
        issues["train_val_episode_leak"].append(list(train_eps & val_eps)[:5])

    click_id_hist: collections.Counter = collections.Counter()

    # --- Audit SFT ---
    for split, idx, r in all_sft:
        src = r.get("source", "")
        loc = f"{split}[{idx}]({src})"
        u = r.get("user", "")
        a_raw = r.get("assistant", "")
        id_map, id_seq = parse_xml_id_map(u)

        m_nc = re.search(r"nodes=(\d+)", u)
        if m_nc:
            decl_n = int(m_nc.group(1))
            if decl_n != len(id_seq):
                issues["node_count_mismatch"].append((loc, decl_n, len(id_seq)))
            if decl_n > 0 and id_seq != list(range(1, decl_n + 1)):
                issues["non_contiguous_ids"].append((loc, id_seq[:10]))

        a = verify_positive_action(loc, src, u, a_raw, id_map, issues, click_id_hist)
        if a is None:
            continue
        act = a["action"]

        m_h = re.search(r"^【历史】(.+)$", u, flags=re.M)
        if m_h and m_h.group(1) != "无（第1步）":
            h_str = m_h.group(1)
            raw_parts = [p.strip() for p in h_str.split("->")]
            step_nums, step_descs = [], []
            for p in raw_parts:
                ms = _HISTORY_STEP_RE.match(p)
                if not ms:
                    issues["malformed_history_step"].append((loc, h_str))
                else:
                    step_nums.append(int(ms.group(1)))
                    step_descs.append(ms.group(2).strip())
            if step_nums != sorted(step_nums) or len(step_nums) != len(set(step_nums)):
                issues["non_increasing_history_step_nums"].append((loc, step_nums, h_str))
            non_scroll = [d for d in step_descs if d not in ("向下滑动页面", "返回桌面")]
            if len(non_scroll) != len(set(non_scroll)):
                issues["abab_cycle_in_history"].append((loc, h_str))
            if step_descs:
                cur_d = None
                if act == "click_id":
                    cur_d = f"点击「{a.get('label', '')[:12]}」"
                elif act == "type":
                    cur_d = f"输入「{a.get('text', '')[:12]}」"
                elif act == "visual_click":
                    cur_d = f"视觉点击「{a.get('target', '')[:12]}」"
                elif act == "back":
                    cur_d = "返回上一页"
                if cur_d:
                    cleaned_priors = [re.sub(r"（⚠️页面无变化）$", "", d) for d in step_descs]
                    if cur_d in cleaned_priors:
                        issues["assistant_repeats_prior_or_failed_action"].append((loc, cur_d, h_str))

        if "已完成百分之100" in u or "正在充电" in u:
            issues["miui_statusbar_noise_leak"].append((loc,))
        if u in seen_prompts:
            issues["duplicate_user_prompt"].append((loc, seen_prompts[u][0]))
        seen_prompts[u] = (loc, a_raw)

        u_norm = re.sub(r"\s+", " ", u).strip()
        if any(len(fp) > 25 and fp in u_norm for fp in forbidden_fps):
            issues["eval_benchmark_leak"].append((loc,))

    # --- Audit DPO ---
    for split, idx, r in all_dpo:
        src = r.get("source", "")
        loc = f"{split}[{idx}]({src})"
        u = r.get("user", "")
        w_raw = r.get("chosen", "")
        l_raw = r.get("rejected", "")
        id_map, id_seq = parse_xml_id_map(u)

        if w_raw.strip() == l_raw.strip():
            issues["dpo_chosen_equals_rejected"].append((loc, w_raw))
        verify_positive_action(loc + ":chosen", src, u, w_raw, id_map, issues)

        if "\n" in l_raw:
            issues["dpo_multiline_rejected"].append((loc, l_raw))
        try:
            l_obj = json.loads(l_raw)
            if l_obj.get("action") not in VALID_ACTIONS:
                issues["dpo_invalid_rejected_action"].append((loc, l_raw))
            if l_obj.get("action") == "click_id" and l_obj.get("id") not in id_map:
                issues["dpo_rejected_click_id_missing"].append((loc, l_raw))
        except Exception:
            issues["dpo_invalid_rejected_json"].append((loc, l_raw))

        u_norm = re.sub(r"\s+", " ", u).strip()
        if any(len(fp) > 25 and fp in u_norm for fp in forbidden_fps):
            issues["dpo_eval_benchmark_leak"].append((loc,))

    print(
        f"Audited SFT ({len(train_rows)} train + {len(val_rows)} val = {len(all_sft)}) "
        f"& DPO ({len(dpo_train)} train + {len(dpo_val)} val = {len(all_dpo)})."
    )
    if click_id_hist:
        print(f"Distinct target IDs in SFT click_id: {len(click_id_hist)} (range {min(click_id_hist)}..{max(click_id_hist)})")

    if not issues:
        print("✅ ALL FORENSIC SFT + DPO QUALITY GATES PASSED WITH ZERO VIOLATIONS!")
        return 0

    print(f"❌ FAILED QUALITY GATES ({len(issues)} issue categories):")
    for k, v in sorted(issues.items(), key=lambda kv: -len(kv[1])):
        print(f"  - {k}: {len(v)}")
        for ex in v[:5]:
            print(f"      {ex}")
    return 1


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Forensic quality gate for Commander & Miles Grouped-XML datasets.")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Legacy train/val/dpo dir")
    ap.add_argument("--miles-dir", type=Path, default=None, help="Audit a Miles v3 dataset dir (e.g. data/miles_global_v3)")
    ap.add_argument("--expected-schema", type=str, default=None, help="Optional required metadata.schema_version (e.g. gxml_v2)")
    ap.add_argument(
        "--allow-stale-pruner",
        action="store_true",
        help="Allow manifest/row pruner_hash != live compute_pruner_hash() (forensic inspection only)",
    )
    ap.add_argument(
        "--max-ellipsis-rate",
        type=float,
        default=0.10,
        help="Max allowed fraction of gxml UI blocks containing '…' truncation (default: 0.10)",
    )
    ap.add_argument(
        "--max-cap-hit-rate",
        type=float,
        default=0.03,
        help="Max allowed fraction of gxml UI blocks hitting RUNTIME_MAX_ITEMS cap (default: 0.03)",
    )
    ap.add_argument(
        "--max-cjk-rate",
        type=float,
        default=0.01,
        help="Max allowed CJK contamination rate on English t3a_gxml_v2 GUI rows (default: 0.01)",
    )
    ap.add_argument(
        "--require-eval-verified",
        action="store_true",
        help="Hard-fail unless manifest.eval_verified is True and eval_verified_pruner_hash == pruner_hash",
    )
    args = ap.parse_args(argv)

    if args.miles_dir is not None:
        rep = audit_miles_v3_dir(
            args.miles_dir,
            expected_schema=args.expected_schema,
            allow_stale_pruner=args.allow_stale_pruner,
            max_ellipsis_rate=args.max_ellipsis_rate,
            max_cap_hit_rate=args.max_cap_hit_rate,
            max_cjk_rate=args.max_cjk_rate,
            require_eval_verified=args.require_eval_verified,
        )
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0 if rep["passed"] else 1
    return run_audit(args.data_dir)


if __name__ == "__main__":
    sys.exit(main())
