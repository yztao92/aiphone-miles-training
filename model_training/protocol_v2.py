#!/usr/bin/env python3
"""
Byte-identical Python mirror of Runtime v2 Commander Protocol:
  - `ProtocolV2.kt` (`SYSTEM_PROMPT`, `renderUser`, `renderHistory`, `forbidden`, `parseOutput`)
  - `HistoryRenderer.kt` (`render`, `renderEvent`, `×N` folding, pinned `SUBGOAL_DONE`)
  - `LoopGuard.kt` (`deadHint`)

Validated against Kotlin by `ProtocolParityTest.kt` via `protocol_v2_fixtures.json`.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from commander_protocol import detect_unpurchasable_reason, enrich_goal

COMMANDER_V2_SYSTEM_PROMPT = """你是端侧手机智能体主脑。根据【总目标】【当前子目标】【计划】【记忆】【历史】与【页面】XML结构树，仅输出一行严格JSON（若开启<think>，限40字内中文对比[id]与[id:excluded]排除项）：
- 点击/长按：{"action":"click_id","id":数字,"label":"控件短名"} | {"action":"long_press","id":数字,"label":"控件短名"}
- 视觉点（空屏或目标不在树中）：{"action":"visual_click","target":"方位+控件描述"}
- 输入：{"action":"type","id":输入框编号或0,"text":"内容"}（仅填表不提交加"submit":false）
- 滑动：{"action":"scroll","direction":"down"|"up"|"left"|"right"}
- 导航：{"action":"back"} | {"action":"home"} | {"action":"open","text":"应用名"}
- 回答/完成：{"action":"answer","text":"回答内容"} | {"action":"terminate","status":"done"|"fail"}（done=完成，fail=无法完成）
可选字段（并入任一动作）："done":[里程碑编号]表示当前页面已达成【计划】中的▶里程碑（系统会核验）；"note":"关键信息"把跨页/跨应用要用的信息写入【记忆】。
准则：只推进▶里程碑，严禁做【计划】以外的事（支付、填写个人信息等）；【禁止】中的动作严禁重复；遇升级/广告/权限弹窗先点关闭/跳过/取消或back；全部里程碑完成时立即answer或terminate。"""

DEFAULT_HISTORY_WINDOW = 6

OUTCOME_ZH: Dict[str, str] = {
    "NONE": "",
    "PENDING": "",
    "HOME": "进入首页",
    "NEW_PAGE": "进入新页面",
    "UPDATED": "页面已更新",
    "OVERLAY": "弹出自绘浮层",
    "UNCHANGED": "⚠️页面无变化",
    "BLOCKED": "⛔已拦截",
    "BACKED": "已回退",
    "REJECTED": "驳回",
}


def normalize_protocol(raw: str | None) -> str:
    return "v2" if (raw or "").strip().lower() == "v2" else "v1compat"


def is_renderable_event(event: Dict[str, Any]) -> bool:
    kind = str(event.get("kind", "") or "").upper()
    if kind in ("OPEN_APP", "ACTION", "NOTE", "SUBGOAL_DONE"):
        return True
    if kind == "RECOVERY":
        return str(event.get("outcome", "") or "").upper() == "BACKED"
    return False


def render_event(event: Dict[str, Any]) -> str:
    outcome = str(event.get("outcome", "NONE") or "NONE").upper()
    zh = OUTCOME_ZH.get(outcome, "")
    reason = str(event.get("reason", "") or "")
    desc = str(event.get("desc", "") or "")
    if outcome in ("NONE", "PENDING", "BACKED"):
        suffix = ""
    elif outcome in ("BLOCKED", "REJECTED"):
        suffix = f"（{zh}:{reason}）" if reason.strip() else f"（{zh}）"
    else:
        suffix = f"（{zh}）" if zh else ""
    return desc + suffix


def render_history_v1compat(
    events: Sequence[Dict[str, Any]],
    current_subgoal_idx: int,
    window: int = DEFAULT_HISTORY_WINDOW,
) -> str:
    """Exact mirror of `HistoryRenderer.render`."""
    groups: List[List[Any]] = []  # [text, count, pinned]
    for e in events:
        if not is_renderable_event(e):
            continue
        sg_idx = int(e.get("subgoal_idx", 0))
        kind = str(e.get("kind", "") or "").upper()
        if sg_idx < current_subgoal_idx and kind != "SUBGOAL_DONE":
            continue
        text = render_event(e)
        pinned = kind == "SUBGOAL_DONE"
        if groups and groups[-1][0] == text and not groups[-1][2]:
            groups[-1][1] += 1
        else:
            groups.append([text, 1, pinned])
    if not groups:
        return ""
    eff_win = max(1, int(window))
    start = max(0, len(groups) - eff_win)
    parts: List[str] = []
    for idx, (text, count, pinned) in enumerate(groups):
        if idx >= start or pinned:
            times = f"×{count}" if count > 1 else ""
            parts.append(f"Step {idx + 1}: {text}{times}")
    return " -> ".join(parts)


def render_history_v2(
    events: Sequence[Dict[str, Any]],
    current_subgoal_idx: int,
    window: int = DEFAULT_HISTORY_WINDOW,
) -> str:
    """Exact mirror of `ProtocolV2.renderHistory`."""
    earlier: List[str] = []
    for sg in range(current_subgoal_idx):
        has_done = any(
            int(e.get("subgoal_idx", 0)) == sg and str(e.get("kind", "")).upper() == "SUBGOAL_DONE"
            for e in events
        )
        if not has_done:
            continue
        n_actions = sum(
            1
            for e in events
            if int(e.get("subgoal_idx", 0)) == sg and str(e.get("kind", "")).upper() == "ACTION"
        )
        earlier.append(f"✅子目标{sg + 1}({n_actions}步)")
    cur_events = [e for e in events if int(e.get("subgoal_idx", 0)) == current_subgoal_idx]
    current = render_history_v1compat(cur_events, current_subgoal_idx, window=window)
    head = ("早期: " + "、".join(earlier)) if earlier else ""
    return " | ".join(p for p in (head, current) if p)


def format_forbidden(dead_descs: Sequence[str], max_items: int = 4) -> str:
    """Exact mirror of `ProtocolV2.forbidden`."""
    tail = list(dead_descs)[-max_items:] if max_items > 0 else []
    return "、".join(d[:20] for d in tail)


def format_dead_hint(dead_descs: Sequence[str], max_items: int = 4) -> str:
    """Exact mirror of `LoopGuard.deadHint`."""
    if not dead_descs:
        return ""
    return "本页已确认无效的动作（严禁重复）：" + format_forbidden(dead_descs, max_items=max_items)


def render_user_v2(
    goal: str,
    subgoal: str,
    subgoal_idx: int,
    subgoal_count: int,
    home_address: str = "",
    plan: str = "",
    notes: Iterable[str] | None = None,
    history: str = "",
    milestone_remaining: int = 0,
    global_remaining: int = 0,
    activity: str = "",
    elem_count: int = 0,
    xml: str = "",
    has_active_input: bool = False,
    excluded_candidates: Iterable[str] | None = None,
    raw_text: str = "",
    forbidden: str = "",
    warning: str = "",
    known_path: str = "",
) -> str:
    """Exact byte-identical mirror of `ProtocolV2.renderUser`."""
    goal_trim = (goal or "").strip()[:60]
    subgoal_enriched = enrich_goal(subgoal or "", home_address=home_address or "")
    act_short = (activity or "").split(".")[-1].strip() or "Unknown"
    tree = (xml or "").strip()
    note_list = [n.strip() for n in (notes or []) if n and n.strip()]
    ex_list = list(excluded_candidates or [])
    unpurchasable = detect_unpurchasable_reason(activity or "", raw_text or "", tree)

    lines: List[str] = [
        f"【总目标】{goal_trim}\n",
        f"【当前子目标】({int(subgoal_idx) + 1}/{max(1, int(subgoal_count))}) {subgoal_enriched}\n",
        f"【计划】{(plan or '').strip() or '无'}\n",
    ]
    if (known_path or "").strip():
        lines.append(f"【已知路径】{known_path.strip()}\n")
    lines.extend([
        f"【记忆】{'；'.join(note_list) if note_list else '无'}\n",
        f"【历史】{(history or '').strip() or '无（第1步）'}\n",
        f"【剩余】本里程碑 {int(milestone_remaining)} 步 / 总 {int(global_remaining)} 步\n",
    ])
    if ex_list:
        lines.append("【已排除不可买】" + "；".join(f"「{x[:20]}」" for x in ex_list) + "\n")
    if has_active_input:
        lines.append("【输入就绪】当前输入框已激活，可直接调用 type 输入关键词。\n")
    if elem_count == 0 or not tree or tree == "<empty/>":
        lines.append(f"【页面】act={act_short} nodes=0\n<empty/>")
    else:
        lines.append(f"【页面】act={act_short} nodes={int(elem_count)}\n{tree}")
    if (forbidden or "").strip():
        lines.append(f"\n【禁止】{forbidden.strip()}")
    if unpurchasable is not None:
        lines.append(f"\n⛔ 当前页提示「{unpurchasable}」且无可用直购按钮，不可买，请立即输出 back 返回列表顺延下一件。")
    if (warning or "").strip():
        lines.append(f"\n⚠️ {warning.strip()}")
    return "".join(lines)


def _strip_think_prefix(raw: str) -> str:
    cleaned = re.sub(r"<think(?:ing)?>.*?</think(?:ing)?>", "", raw or "", flags=re.DOTALL)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1]
    if "</thinking>" in cleaned:
        cleaned = cleaned.split("</thinking>")[-1]
    return cleaned


def parse_output_v2(raw: str) -> Tuple[List[int], str]:
    """Exact mirror of `ProtocolV2.parseOutput`: returns `(done_list, merged_note)`."""
    cleaned = _strip_think_prefix(raw).replace("```json", "").replace("```", "").strip()
    m = re.search(r"\{[^{}]*\"action\"[^{}]*\}", cleaned, flags=re.DOTALL)
    if not m:
        return [], ""
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return [], ""
    if not isinstance(obj, dict):
        return [], ""

    done: List[int] = []
    d = obj.get("done")
    if isinstance(d, list):
        for v in d:
            if isinstance(v, int) and not isinstance(v, bool) and v > 0 and v not in done:
                done.append(v)
    elif isinstance(d, int) and not isinstance(d, bool) and d > 0:
        done.append(d)

    if obj.get("action") == "note":
        note = ""
    else:
        raw_note = obj.get("note", "")
        note_str = str(raw_note) if isinstance(raw_note, (str, int, float)) and not isinstance(raw_note, bool) else ""
        note = re.sub(r"\s+", " ", note_str).strip()[:100]
    return done, note
