#!/usr/bin/env python3
"""
Unified Grouped-XML Commander Protocol for Qwen3-4B & Qwen3-1.7B SFT.
100% compatible with `AgentMemoryAndPlanner.kt` & `AgentOrchestrator.kt` in the Android APK.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, Optional, Tuple

COMMANDER_XML_SYSTEM_PROMPT = """你是端侧手机智能体主脑。根据【目标】、【历史】与【页面XML结构树】，仅输出一行严格JSON（若开启<think>，限40字内中文对比[id]与[id:excluded]排除项）：
- 点击/长按：{"action":"click_id","id":数字,"label":"控件短名"} | {"action":"long_press","id":数字,"label":"控件短名"}
- 视觉点（空屏或目标不在树中）：{"action":"visual_click","target":"方位+控件描述"}
- 输入：{"action":"type","id":输入框编号或0,"text":"内容"}（仅填表不提交加"submit":false）
- 滑动：{"action":"scroll","direction":"down"|"up"|"left"|"right"}
- 导航：{"action":"back"} | {"action":"home"} | {"action":"open","text":"应用名"}
- 记录信息（跨页/跨应用留存）：{"action":"note","text":"关键信息"}
- 回答/完成：{"action":"answer","text":"回答内容"} | {"action":"terminate","status":"done"|"fail"}（done=完成，fail=无法完成）
准则：遇升级/广告/权限弹窗先点关闭/跳过/取消或back；按当前页面已有表单字段、搜索框或▼下拉项逐步操作，避开[id:excluded]项且严禁重复“页面无变化”的动作；屏幕已呈现目标所需结果页时立即调answer或terminate（勿乱点无关筛选项或超步下单）。"""

COMMANDER_XML_PURCHASE_ADDENDUM = (
    "购物补充：找商品先走搜索框（无搜索框调visual_click点顶部搜索框）；"
    "买最便宜/最贵时若无直接价格项，先点▼排序下拉菜单展开再选价格从低到高/从高到低，避开小样配件与:excluded项；"
    "遇:disabled或无货限售立即back；无直购时加购再去购物车单件结算（禁点全选）；"
    "到达确认订单页核对地址无误即terminate（严禁点支付/提交订单/打白条）。"
)


def commander_xml_system_prompt(is_purchase: bool = False) -> str:
    if is_purchase:
        return f"{COMMANDER_XML_SYSTEM_PROMPT}\n{COMMANDER_XML_PURCHASE_ADDENDUM}"
    return COMMANDER_XML_SYSTEM_PROMPT

DETAIL_UNAVAILABLE_SIGNALS = (
    "暂不支持销售",
    "该地区限售",
    "当前地区无货",
    "所选地区无货",
    "暂时无货",
    "活动商品已抢光",
    "商品已下架",
    "已售罄",
    "不支持配送",
    "不在配送范围",
)

LIST_OR_OTHER_ACTIVITIES = (
    "list", "search", "mainframe", "home", "cart", "settlement", "fillorder", "cashier"
)


def enrich_goal(goal: str, home_address: str = "") -> str:
    g = goal.strip()
    if home_address and home_address not in g and any(k in g for k in ("我家", "家里", "默认地址")):
        g = f"{g}（收货地址：{home_address}）"
    return g


def detect_unpurchasable_reason(activity: str, raw_text: str, xml_text: str) -> Optional[str]:
    act_low = (activity or "").split(".")[-1].lower()
    if any(k in act_low for k in LIST_OR_OTHER_ACTIVITIES):
        return None
    combined = f"{raw_text}\n{xml_text}"
    if "全选" in combined and "结算" in combined:
        return None
    hit = next((s for s in DETAIL_UNAVAILABLE_SIGNALS if s in combined), None)
    if not hit:
        return None
    for line in xml_text.splitlines():
        if "置灰不可用" not in line and ":disabled" not in line and any(k in line for k in ("立即购买", "领券购买", "立即抢购", "去结算", "结算")):
            return None
    return hit


def apply_exclusions(xml: str, labels: Iterable[str]) -> Tuple[str, str]:
    clean: list[str] = []
    seen: set[str] = set()
    for raw in labels:
        s = raw.strip()
        if s and s not in seen:
            seen.add(s)
            clean.append(s)
    if not clean:
        return xml, ""
    warning = "本页刚误触跑偏的控件（严禁再点）：" + "、".join(f"「{lbl[:16]}」" for lbl in clean)
    txt = xml
    for bad in clean:
        bare_bad = bad.rstrip("▼")
        if not bare_bad:
            continue
        pat = re.compile(rf"(\[(\d+)(?::([a-z_]+))?\]\s*)({re.escape(bare_bad)}▼?)(?=\s*(?:\||</|\n|$))")

        def _repl(m: re.Match[str]) -> str:
            id_num = m.group(2)
            cur_state = m.group(3) or ""
            if cur_state in ("input", "hint"):
                return m.group(0)
            return f"[{id_num}:excluded]{m.group(4)}"

        txt = pat.sub(_repl, txt)
    return txt, warning


def build_commander_xml_user_prompt(
    goal: str,
    xml_tree_text: str,
    elem_count: int,
    history_text: str = "",
    activity: str = "AppActivity",
    home_address: str = "",
    excluded_candidates: Optional[Iterable[str]] = None,
    has_active_input: bool = False,
    raw_text: str = "",
    extra_warning: str = "",
    notes: Optional[Iterable[str]] = None,
) -> str:
    enriched = enrich_goal(goal, home_address=home_address)
    act_short = (activity or "Unknown").split(".")[-1] or "Unknown"
    hist = history_text.strip() if history_text.strip() else "无（第1步）"
    ex_list = [x.strip() for x in (excluded_candidates or []) if x.strip()]
    note_list = [x.strip() for x in (notes or []) if x.strip()]

    parts = [
        f"【目标】{enriched}",
        f"【历史】{hist}",
    ]
    if note_list:
        parts.append("【已记录信息】" + "；".join(note_list))
    if ex_list:
        parts.append("【已排除不可买】" + "；".join(f"「{x[:20]}」" for x in ex_list))
    if has_active_input:
        parts.append("【输入就绪】当前输入框已激活，可直接调用 type 输入关键词。")

    tree_body = xml_tree_text.strip()
    if elem_count == 0 or tree_body in ("", "<empty/>"):
        parts.append(f"【页面XML】act={act_short}, nodes=0\n<empty/>\n<!-- 0节点自绘界面，请调用 visual_click 或若已达成目标调 terminate -->")
    else:
        parts.append(f"【页面XML】act={act_short}, nodes={elem_count}\n{tree_body}")

    unpurchasable = detect_unpurchasable_reason(act_short, raw_text, tree_body)
    if unpurchasable:
        parts.append(f"⛔ 当前页提示「{unpurchasable}」且无可用直购按钮，不可买，请立即输出 back 返回列表顺延下一件。")
    if extra_warning.strip():
        parts.append(f"⚠️ {extra_warning.strip()}")

    return "\n".join(parts)


TERMINATE_DONE_STATUSES = frozenset({"done", "success", "completed", "complete"})
TERMINATE_FAIL_STATUSES = frozenset({"fail", "failed", "infeasible", "impossible", "error"})


def normalize_terminate_status(raw_status: Any) -> str:
    """Normalizes `terminate` status to `'done'` or `'fail'` (1:1 Kotlin/Python parity)."""
    s = str(raw_status or "").strip().lower()
    if s in TERMINATE_FAIL_STATUSES:
        return "fail"
    if s in TERMINATE_DONE_STATUSES or not s:
        return "done"
    return "done"


def format_commander_json(
    action: str,
    id_val: Optional[int] = None,
    label: str = "",
    text: str = "",
    target: str = "",
    direction: str = "",
    status: str = "",
    submit: Optional[bool] = None,
) -> str:
    obj: Dict[str, Any] = {"action": action}
    if action in ("click_id", "long_press"):
        assert id_val is not None and id_val > 0
        obj["id"] = int(id_val)
        if label:
            obj["label"] = label[:16].strip()
    elif action == "visual_click":
        obj["target"] = target.strip() or "点击目标控件"
    elif action == "type":
        obj["id"] = int(id_val) if (id_val is not None and id_val >= 0) else 0
        obj["text"] = text.strip()
        if submit is False:
            obj["submit"] = False
    elif action == "scroll":
        obj["direction"] = direction if direction in ("up", "down", "left", "right") else "down"
    elif action in ("open", "note", "answer"):
        obj["text"] = text.strip()
    elif action == "terminate":
        obj["status"] = normalize_terminate_status(status)
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def parse_commander_json(raw: str) -> Optional[Dict[str, Any]]:
    cleaned = re.sub(r"<think(?:ing)?>.*?</think(?:ing)?>", "", raw or "", flags=re.DOTALL)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1]
    if "</thinking>" in cleaned:
        cleaned = cleaned.split("</thinking>")[-1]
    cleaned = cleaned.replace("```json", "").replace("```", "").strip()
    m = re.search(r"\{[^{}]*\"action\"[^{}]*\}", cleaned, flags=re.DOTALL)
    cand = m.group(0) if m else (cleaned if cleaned.startswith("{") and cleaned.endswith("}") else None)
    if not cand:
        return None
    try:
        obj = json.loads(cand)
        inner = obj.get("arguments", obj) if isinstance(obj, dict) else None
        if not isinstance(inner, dict) or "action" not in inner:
            return None
        act = str(inner["action"]).strip().lower()
        norm_act = {
            "click": "click_id",
            "click_node": "click_id",
            "longclick": "long_press",
            "long_click": "long_press",
            "fallback_vision": "visual_click",
            "use_vision": "visual_click",
            "swipe": "scroll",
            "done": "terminate",
            "finish": "terminate",
            "reply": "answer",
            "record": "note",
            "memo": "note",
        }.get(act, act)
        inner["action"] = norm_act
        if "id" not in inner and "clickable_id" in inner:
            inner["id"] = inner["clickable_id"]
        if isinstance(inner.get("id"), int) and not isinstance(inner.get("id"), bool) and inner["id"] <= 0:
            if norm_act != "type":
                inner["id"] = None
        if not inner.get("label") and inner.get("clickable_text"):
            inner["label"] = str(inner["clickable_text"]).strip()
        elif isinstance(inner.get("label"), str):
            inner["label"] = inner["label"].strip()
        if isinstance(inner.get("text"), str):
            inner["text"] = inner["text"].strip()
        if norm_act == "visual_click":
            tgt = str(inner.get("target") or "").strip()
            inner["target"] = tgt or str(inner.get("text") or "").strip()
        if norm_act == "scroll":
            inner["direction"] = str(inner.get("direction") or "down").strip().lower() or "down"
        if norm_act == "type":
            sub_raw = inner.get("submit", True)
            inner["submit"] = not (sub_raw is False or str(sub_raw).strip().lower() == "false")
        if norm_act == "terminate":
            inner["status"] = normalize_terminate_status(inner.get("status"))
        else:
            inner["status"] = ""
        return inner
    except Exception:
        return None
