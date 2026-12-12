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
    if n_nodes > 30:
        issues[f"{tag_prefix}exceeds_runtime_slim_30_cap"].append((loc, n_nodes))
    if n_nodes > 0 and id_seq != list(range(n_nodes)):
        issues[f"{tag_prefix}non_0based_contiguous_ids"].append((loc, id_seq[:10]))
    if n_nodes == 0 and ui_block.strip() != "<empty/>":
        issues[f"{tag_prefix}empty_or_unparseable_gxml_block"].append((loc, ui_block[:80]))
    return id_seq, idx_labels


def _prompt_fp_audit(rec: Dict[str, Any], is_sft: bool) -> str:
    import hashlib

    if is_sft:
        msgs = rec.get("messages") or []
        key_msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") != "assistant"]
        blob = json.dumps(key_msgs, sort_keys=True, ensure_ascii=False)
    else:
        blob = json.dumps(rec.get("prompt") or [], sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(blob.encode("utf-8", "ignore")).hexdigest()


def audit_miles_v3_dir(miles_dir: Path, *, expected_schema: Optional[str] = None) -> Dict[str, Any]:
    """Audits a Miles Global v3 (`t3a_gxml_v2` or legacy `v1compat` Grouped-XML vNext + Tool-Call) directory."""
    import hashlib

    issues: Dict[str, List[Any]] = collections.defaultdict(list)
    click_id_hist: collections.Counter = collections.Counter()
    counts: Dict[str, int] = {}

    manifest_prompt_hash: Optional[str] = None
    manifest_pruner_hash: Optional[str] = None
    manifest_ui_format: Optional[str] = None
    manifest_path = miles_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            mf = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(mf, dict):
                manifest_prompt_hash = mf.get("prompt_hash") or None
                manifest_pruner_hash = mf.get("pruner_hash") or None
                manifest_ui_format = mf.get("ui_format") or None
        except Exception:
            pass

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

    sft_train = _read_jsonl(miles_dir / "sft_train.jsonl")
    sft_val = _read_jsonl(miles_dir / "sft_val.jsonl")
    rl_train = _read_jsonl(miles_dir / "rl_train.jsonl")
    rl_val = _read_jsonl(miles_dir / "rl_val.jsonl")
    dpo_train = _read_jsonl(miles_dir / "dpo_train.jsonl")
    dpo_val = _read_jsonl(miles_dir / "dpo_val.jsonl")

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
    seen_prompt_hashes: Set[str] = set()
    seen_pruner_hashes: Set[str] = set()
    seen_ui_formats: Set[str] = set()
    expected_t3a_prompt_hash = t3a.get_t3a_prompt_hash()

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
        for idx, r in enumerate(rows):
            meta = r.get("metadata") or {}
            if not _is_v3_gui_row(meta):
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
                    if "Summary of this step:" not in u:
                        issues["missing_t3a_summary_header"].append((loc,))
                    before_ui, after_ui = _extract_t3a_summary_ui_blocks(u)
                    _check_t3a_gxml_ui_block(loc, before_ui, issues, tag_prefix="summary_before_")
                    _check_t3a_gxml_ui_block(loc, after_ui, issues, tag_prefix="summary_after_")
                    sum_lines = [ln.strip() for ln in a_raw.splitlines() if ln.strip()]
                    if len(sum_lines) != 1 or len(sum_lines[0]) < 8:
                        issues["malformed_t3a_summary_target"].append((loc, a_raw[:120]))
                else:
                    if t3a._UI_DESC_START_MARKER not in u or t3a._UI_DESC_END_MARKER not in u or "Your Answer:" not in u:
                        issues["missing_t3a_action_prompt_markers"].append((loc,))
                    ui_block = t3a.extract_ui_elements_description_from_t3a_prompt(u)
                    id_seq, idx_labels = _check_t3a_gxml_ui_block(loc, ui_block, issues)
                    n_nodes = len(id_seq)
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
                        elif atype in ("click", "long_press", "input_text"):
                            t_idx = pred_act.get("index")
                            if isinstance(t_idx, bool) or not isinstance(t_idx, int) or not (0 <= t_idx < n_nodes):
                                issues["t3a_target_index_out_of_range"].append((loc, atype, t_idx, n_nodes))
                            else:
                                if atype == "click":
                                    click_id_hist[t_idx] += 1
                                lbl_txt = idx_labels.get(str(t_idx), "")
                                if any(pk in lbl_txt.lower() for pk in FORBIDDEN_PAY_KWS):
                                    issues["dangerous_payment_click"].append((loc, t_idx, lbl_txt))
                        elif atype == "scroll":
                            s_dir = str(pred_act.get("direction") or "").strip().lower()
                            if s_dir not in ("up", "down", "left", "right"):
                                issues["invalid_scroll_direction"].append((loc, pred_act))
                            elif s_dir in ("up", "down") and "<list scroll>" not in ui_block:
                                issues["scroll_on_non_scrollable_page"].append((loc, pred_act))
                        elif atype == "status":
                            gs = str(pred_act.get("goal_status") or "").strip().lower()
                            if gs not in ("complete", "infeasible"):
                                issues["invalid_t3a_goal_status"].append((loc, gs))
            else:
                # Legacy `v1compat` `android_gxml` / `commander_xml` audit path
                id_map, id_seq = parse_xml_id_map(u)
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
                    if decl_n > 30:
                        issues["exceeds_runtime_slim_30_cap"].append((loc, decl_n))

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
        for idx, r in enumerate(rows):
            meta = r.get("metadata") or {}
            if not _is_v3_gui_row(meta):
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
            pm_h = str(meta.get("prompt_hash") or "")
            if not pm_h:
                issues["missing_prompt_hash"].append((loc,))
            else:
                seen_prompt_hashes.add(pm_h)
                if manifest_prompt_hash and pm_h != manifest_prompt_hash:
                    issues["prompt_hash_mismatch_manifest"].append((loc, pm_h, manifest_prompt_hash))

            lbl = r.get("label") or {}
            if _is_t3a_gxml_row(meta):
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
                    before_ui, after_ui = _extract_t3a_summary_ui_blocks(u)
                    _check_t3a_gxml_ui_block(loc, before_ui, issues, tag_prefix="summary_before_")
                    _check_t3a_gxml_ui_block(loc, after_ui, issues, tag_prefix="summary_after_")
                    gt_sum = str(lbl.get("summary") or "").strip() if isinstance(lbl, dict) else ""
                    sc = score_miles_sample(gt_sum, lbl, meta)
                    if sc["score"] < 0.999:
                        issues["rl_self_score_below_1"].append((loc, sc))
                else:
                    ui_block = t3a.extract_ui_elements_description_from_t3a_prompt(u)
                    id_seq, _ = _check_t3a_gxml_ui_block(loc, ui_block, issues)
                    n_nodes = len(id_seq)
                    if meta.get("valid_indices") != list(range(n_nodes)):
                        issues["valid_indices_mismatch"].append((loc, meta.get("valid_indices"), n_nodes))
                    if str(meta.get("subtype") or "") == "t3a_infeasible" and _STALE_WAIT_INF_MARKER in u:
                        issues["stale_wait_infeasible_prompt"].append((loc,))
                    if isinstance(lbl, dict):
                        atype = str(lbl.get("action_type") or "").strip().lower()
                        if atype not in t3a.VALID_T3A_ACTION_TYPES:
                            issues["invalid_t3a_rl_label_action"].append((loc, atype))
                        elif atype in ("click", "long_press", "input_text"):
                            t_idx = lbl.get("index")
                            if isinstance(t_idx, bool) or not isinstance(t_idx, int) or not (0 <= t_idx < n_nodes):
                                issues["t3a_rl_target_index_out_of_range"].append((loc, atype, t_idx, n_nodes))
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
                        clean_lbl = {k: v for k, v in lbl.items() if k != "acceptable_alts"}
                        gt_resp = f"Reason: Execute verified target step.\nAction: {json.dumps(clean_lbl, ensure_ascii=False)}"
                        sc = score_miles_sample(gt_resp, lbl, meta)
                        if sc["score"] < 0.999:
                            issues["rl_self_score_below_1"].append((loc, sc))
                    else:
                        issues["invalid_t3a_rl_label_type"].append((loc, type(lbl).__name__))
            else:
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

    if len(seen_prompt_hashes) > 1:
        issues["inconsistent_prompt_hash"].append(sorted(seen_prompt_hashes))
    if len(seen_pruner_hashes) > 1:
        issues["inconsistent_pruner_hash"].append(sorted(seen_pruner_hashes))
    if len(seen_ui_formats) > 1:
        issues["inconsistent_ui_format"].append(sorted(seen_ui_formats))

    # Cross-split group_key & prompt-fingerprint zero-overlap gates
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
    if train_gks & val_gks:
        issues["train_val_group_key_leak"].append(sorted(train_gks & val_gks)[:5])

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
    }
    zero_overlap_gates["all_zero"] = all(v == 0 for v in zero_overlap_gates.values())
    if not zero_overlap_gates["all_zero"]:
        issues["cross_split_prompt_overlap"].append(zero_overlap_gates)

    return {
        "miles_dir": str(miles_dir),
        "counts": counts,
        "gxml_sft_audited": gxml_sft_audited,
        "gxml_rl_audited": gxml_rl_audited,
        "distinct_click_ids": len(click_id_hist),
        "ui_formats": sorted(seen_ui_formats),
        "pruner_hashes": sorted(seen_pruner_hashes),
        "prompt_hashes": sorted(seen_prompt_hashes),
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
    args = ap.parse_args(argv)

    if args.miles_dir is not None:
        rep = audit_miles_v3_dir(args.miles_dir, expected_schema=args.expected_schema)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0 if rep["passed"] else 1
    return run_audit(args.data_dir)


if __name__ == "__main__":
    sys.exit(main())
