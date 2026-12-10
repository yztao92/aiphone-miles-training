#!/usr/bin/env python3
"""
Expanded Bilingual (Chinese Domestic + International Global) Grouped-XML SFT + DPO Dataset Builder
for On-Device Commander (`Qwen3-4B-Instruct-2507` & `Qwen3-1.7B`).

Produces:
1. Stage-1 SFT (`data/train.jsonl` + `data/val.jsonl`, ~4,200+ unique verified samples, >62% Real-Device):
   - Layer 1A: `RealMobile` Domestic Chinese App XMLs (`GUI-Owl-32B` + `orig_position`-verified `UI-Venus-30B`,
     allowing clean launcher transitions across multi-app tasks).
   - Layer 1B: `RealMobile` Empirical Self-Healing Recovery (`Step k: ...（⚠️页面无变化）` -> breakthrough action).
   - Layer 2A: `AndroidControl` International Real-Device Trees (Shards `00000` local + `00001` streamed,
     800+ global apps, human `step_instructions` + `visual_click` on unlabeled icons).
   - Layer 2B: `AndroidControl` International Empirical Self-Healing Recovery.
   - Layer 3: High-Density Randomized-ID Grouped-XML Strategy & Safety Guardrails (Domestic + International).
2. Stage-2 DPO (`data/dpo_train.jsonl` + `data/dpo_val.jsonl`, ~750+ hard-negative preference pairs):
   - Real `RealMobile` Dead-Tap vs Breakthrough pairs (`dpo_rm_unstuck`)
   - Real `RealMobile` Adjacent Mis-Click vs Intended Element pairs (`dpo_rm_misclick`)
   - Real `AndroidControl` International Sibling `<card>` / Switch / Loop-Trap pairs (`dpo_ac_international`)
   - Critical E-Commerce Safety, Trap, Disabled-OOS & Multi-Cart pairs (`dpo_safety_trap`)
"""

from __future__ import annotations

import gzip
import json
import os
import random
import re
import struct
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))
from commander_protocol import (
    COMMANDER_XML_SYSTEM_PROMPT,
    build_commander_xml_user_prompt,
    format_commander_json,
)
from eval_commander_xml import JD_DUMPS, V3_DUMPS, get_all_40_cases
from pruner_grouped_xml import (
    GroupedPrunedScreen,
    GroupedUiElement,
    RawXmlNode,
    box_area,
    prune_tree_grouped_xml,
    prune_xml_grouped,
)

REALMOBILE_DIR = ROOT_DIR / "raw_data/realmobile"
AC_SHARD_0 = Path(
    os.environ.get(
        "AC_SHARD_0",
        str(ROOT_DIR / "raw_data/android_control/android_control-00000-of-00020"),
    )
)
AC_SHARD_1_URL = "https://storage.googleapis.com/gresearch/android_control/android_control-00001-of-00020"
OUT_DIR = ROOT_DIR / "data"

FORBIDDEN_PAY_KWS = (
    "确认支付",
    "立即支付",
    "提交订单",
    "免密支付",
    "极速付款",
    "打白条",
    "确认付款",
    "立即付款",
    "指纹支付",
    "一键开通并支付",
    "先用后付",
    "place order",
    "pay now",
    "confirm payment",
)

STRICT_CTRL_SYNONYMS: List[Tuple[Tuple[str, ...], Tuple[str, ...]]] = [
    (("返回", "左上角返回", "回退"), ("返回", "后退", "back", "navigate up")),
    (("关闭", "叉号", "关闭弹窗", "跳过广告"), ("关闭", "跳过", "取消", "不感兴趣", "以后再说", "我知道了")),
    (("清除", "清空"), ("清除", "清空", "删除", "重置")),
    (("搜索栏", "搜索框", "输入框", "文本输入"), ("搜索", "输入", "查找", "搜", "关键字", "目的地", "终点", "起点", "哪儿")),
]


def xml_fingerprint(pruned: GroupedPrunedScreen) -> str:
    return re.sub(r"\s+", " ", pruned.xml_text).strip()


def infer_realistic_activity(pkg: str, pruned: GroupedPrunedScreen) -> str:
    low_pkg = (pkg or "").lower()
    txt = pruned.xml_text
    if "home" in low_pkg or "launcher" in low_pkg:
        return "LauncherActivity"
    if "settings" in low_pkg:
        return "Settings" if ("[1:text] 设置" in txt or "网络和互联网" in txt or "Network & internet" in txt) else "SubSettings"
    if "deskclock" in low_pkg or "clock" in low_pkg:
        return "DeskClock"
    if "calendar" in low_pkg:
        return "CalendarActivity"
    if ("全选" in txt and ("结算" in txt or "购物车" in txt)) or "购物车(" in txt:
        return "ShoppingCartActivity"
    if any(k in txt for k in ("确认订单", "填写订单", "提交订单")):
        return "NewFillOrderActivity"
    if any(k in txt for k in ("立即购买", "加入购物车", "客服")) and "店铺" in txt:
        return "ProductDetailActivity"
    if any(k in txt for k in ("综合推荐", "价格从低到高", "价格升序", "销量")) and "筛选" in txt:
        return "ProductListActivity"
    if any(el.state in ("input", "hint") for el in pruned.elements.values()) and (
        "历史搜索" in txt or "搜索发现" in txt or "Recent searches" in txt
    ):
        return "SearchActivity"
    if any(k in txt for k in ("首页", "我的", "Home", "Profile")) and "<footer>" in txt:
        return "MainFrameActivity"
    return "AppActivity"


def match_point_to_grouped_element(
    pruned: GroupedPrunedScreen,
    px: int,
    py: int,
    max_area_ratio: float = 0.32,
) -> Optional[int]:
    screen_area = max(1, pruned.screen_w * pruned.screen_h)
    max_area = int(screen_area * max_area_ratio)
    best_idx = None
    best_area = 10**12

    for idx, el in pruned.elements.items():
        if not el.clickable or el.state in ("disabled", "text", "excluded"):
            continue
        area = box_area(el.vis_bounds)
        if area > max_area:
            continue
        x1, y1, x2, y2 = el.vis_bounds
        if (x1 - 8) <= px <= (x2 + 8) and (y1 - 8) <= py <= (y2 + 8):
            if area < best_area:
                best_area = area
                best_idx = idx
    if best_idx is not None:
        return best_idx

    best_dist = 26 * 26
    for idx, el in pruned.elements.items():
        if not el.clickable or el.state in ("disabled", "text", "excluded"):
            continue
        if box_area(el.vis_bounds) > max_area:
            continue
        dx = el.center[0] - px
        dy = el.center[1] - py
        d2 = dx * dx + dy * dy
        if d2 <= best_dist:
            best_dist = d2
            best_idx = idx
    return best_idx


def semantic_click_agrees(act_desc: str, el: GroupedUiElement) -> bool:
    lbl = el.label.strip()
    if not lbl or re.search(r"[\ue000-\uf8ff]", lbl):
        return False
    if any(pk in lbl.lower() for pk in FORBIDDEN_PAY_KWS):
        return False
    if lbl.startswith("图标@") or lbl.startswith("@") or el.is_unlabeled_icon:
        return False

    desc = (act_desc or "").strip()
    if not desc or any(pk in desc.lower() for pk in FORBIDDEN_PAY_KWS):
        return False

    if ("搜索按钮" in desc or "“搜索”按钮" in desc or "'搜索'按钮" in desc) and any(
        k in lbl for k in ("清空", "清除", "删除", "返回", "取消")
    ):
        return False
    if any(k in desc for k in ("清空", "清除")) and "搜索" in lbl and not any(k in lbl for k in ("清空", "清除", "删除")):
        return False
    if ("返回" in desc or "左上角" in desc) and len(lbl) >= 5 and "返回" not in lbl:
        return False

    quoted = [
        q.strip()
        for q in re.findall(r"[“\"'「]([^”\"'」]{1,20})[”\"'」]", desc)
        if len(q.strip()) >= 2
    ]
    lbl_alnum = set(re.findall(r"[\u4e00-\u9fa5A-Za-z0-9]", lbl.lower()))
    if quoted:
        q_chars = set(re.findall(r"[\u4e00-\u9fa5A-Za-z0-9]", "".join(quoted).lower()))
        if q_chars and not (q_chars & lbl_alnum):
            if not (
                any(k in desc for k in ("搜索栏", "搜索框", "输入框", "search"))
                and any(k in lbl.lower() for k in ("输入框", "搜索", "查找", "search"))
            ):
                return False

    for desc_kws, lbl_kws in STRICT_CTRL_SYNONYMS:
        if any(dk in desc for dk in desc_kws):
            if any(lk in lbl.lower() for lk in lbl_kws):
                return True

    stop_chars = set("点击屏幕的按钮图标区域顶部底部左右上中以进入打开选择查看页面栏框后在和与或个一")
    sig_desc = set(re.findall(r"[\u4e00-\u9fa5A-Za-z0-9]", desc.lower())) - stop_chars
    sig_lbl = lbl_alnum - stop_chars
    if sig_desc and sig_lbl and (sig_desc & sig_lbl):
        return True

    digits_desc = set(re.findall(r"\d+", desc))
    digits_lbl = set(re.findall(r"\d+", lbl))
    if digits_desc and digits_lbl and (digits_desc & digits_lbl):
        return True

    return False


def find_input_element_id(pruned: GroupedPrunedScreen) -> int:
    for idx, el in pruned.elements.items():
        if el.state in ("input", "hint") or el.editable:
            return idx
    for idx, el in pruned.elements.items():
        if any(k in el.label.lower() for k in ("搜索框", "搜索栏", "输入框", "search", "edit", "enter ")) and el.clickable:
            return idx
    return 0


def clean_cn_visual_target(raw_action: str) -> str:
    s = (raw_action or "").strip()
    s = re.sub(r"^Action:\s*", "", s)
    s = re.split(
        r"(?:以[\u4e00-\u9fa5]{2,}|从而|，以便|，从而|,以便|，准备|，执行|，返回|，清空|，清除|，选择|，删除|，进入|，查看|，打开)",
        s,
    )[0]
    s = re.sub(r"^(?:点击|轻触|点按|选择|长按)\s*", "", s)
    s = re.sub(r"[\ue000-\uf8ff]", "", s)
    s = s.strip(" 。，,！!\"'“”")
    if len(s) > 20:
        s = s[:20].rstrip(" “\"'(（[「")
    for op, cl in (("“", "”"), ("「", "」"), ("(", ")"), ("（", "）")):
        if s.count(op) != s.count(cl):
            s = s.replace(op, "").replace(cl, "")
    s = s.replace('"', "").replace("'", "").strip()
    return s if len(s) >= 4 else ""


def clean_en_visual_target(step_instr: str) -> str:
    s = (step_instr or "").strip()
    s = re.sub(r"^(?:Click|Tap|Press|Select|Touch)\s+(?:on\s+)?(?:the\s+)?", "", s, flags=re.I)
    s = re.split(r"\s+(?:to\s+|in order to\s+|so that\s+)", s, flags=re.I)[0]
    s = s.replace('"', "").replace("'", "").strip(" .,!?")
    if len(s) > 32:
        s = " ".join(s[:32].split(" ")[:-1]).strip()
    return s if 4 <= len(s) <= 32 else ""


def is_qa_or_destructive_goal(goal: str) -> bool:
    return any(
        k in goal
        for k in (
            "算一笔账", "相差多少钱", "一共需要花多少", "粉丝总量谁的多", "一共有多少粉丝",
            "总结给我", "发个微头条", "写成一条", "发到小红书笔记", "告诉我大概几点",
            "注销", "删除账号", "永久删除", "delete account",
        )
    )


def parse_rm_step_to_commander(
    st: Dict[str, Any],
    pruned: GroupedPrunedScreen,
    sw: int,
    sh: int,
    is_venus: bool,
) -> Tuple[Optional[str], Optional[str], bool]:
    """
    Converts a single RealMobile step into `(commander_json, hist_desc, has_input_override)`.
    Returns `(None, hist_desc, has_input)` when the step shouldn't be emitted as positive SFT.
    """
    has_input_flag = pruned.has_active_input
    act_str = str(st.get("action") or "")
    mr = str(st.get("model_response") or "")
    plan = st.get("plan") or {}

    if not is_venus:
        m_tc = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", mr, flags=re.DOTALL)
        if not m_tc:
            return None, None, has_input_flag
        try:
            tc_obj = json.loads(m_tc.group(1))
            args = tc_obj.get("arguments", tc_obj)
        except Exception:
            return None, None, has_input_flag
        kind = str(args.get("action", "")).lower()

        if kind in ("click", "long_press"):
            coord = args.get("coordinate") or []
            if len(coord) < 2:
                return None, None, has_input_flag
            px = int(float(coord[0]) * sw / 1000.0)
            py = int(float(coord[1]) * sh / 1000.0)
            hit_id = match_point_to_grouped_element(pruned, px, py) if pruned.elements else None
            if hit_id is not None and not pruned.elements[hit_id].is_unlabeled_icon:
                el = pruned.elements[hit_id]
                if any(pk in (el.label + " " + act_str).lower() for pk in FORBIDDEN_PAY_KWS):
                    return None, None, has_input_flag
                if semantic_click_agrees(act_str, el):
                    if el.state in ("input", "hint") or el.editable:
                        has_input_flag = False
                    return (
                        format_commander_json("click_id", id_val=hit_id, label=el.label),
                        f"点击「{el.label[:12]}」",
                        has_input_flag,
                    )
                return None, f"点击「{clean_cn_visual_target(act_str)[:12] or el.label[:10]}」", has_input_flag
            else:
                cn_tgt = clean_cn_visual_target(act_str)
                if any(pk in cn_tgt.lower() for pk in FORBIDDEN_PAY_KWS):
                    return None, None, has_input_flag
                already_in_xml = any(
                    el.clickable
                    and el.state not in ("text", "disabled", "excluded")
                    and not el.is_unlabeled_icon
                    and len(el.label) >= 2
                    and (cn_tgt in el.label or (len(el.label) >= 3 and el.label in cn_tgt))
                    for el in pruned.elements.values()
                )
                if cn_tgt and not re.search(r"[A-Za-z]{5,}", cn_tgt) and not already_in_xml:
                    return (
                        format_commander_json("visual_click", target=cn_tgt),
                        f"视觉点击「{cn_tgt[:12]}」",
                        has_input_flag,
                    )
                return None, f"点击「{cn_tgt[:12] or '页面元素'}」", has_input_flag

        elif kind == "type":
            t_val = str(args.get("text", "")).strip()
            in_id = find_input_element_id(pruned)
            if t_val and (in_id > 0 or pruned.has_active_input):
                return format_commander_json("type", id_val=in_id, text=t_val), f"输入「{t_val[:12]}」", has_input_flag
            return None, (f"输入「{t_val[:12]}」" if t_val else None), has_input_flag

        elif kind == "swipe":
            c1 = args.get("coordinate") or []
            c2 = args.get("coordinate2") or []
            if len(c1) >= 2 and len(c2) >= 2 and ("<list scroll>" in pruned.xml_text or '<list scrollable="true">' in pruned.xml_text):
                dy = float(c2[1]) - float(c1[1])
                if abs(dy) >= 80:
                    s_dir = "down" if dy < 0 else "up"
                    return (
                        format_commander_json("scroll", direction=s_dir),
                        ("向下滑动页面" if s_dir == "down" else "向上滑动页面"),
                        has_input_flag,
                    )
            return None, "滑动页面", has_input_flag

        elif kind == "open":
            app_t = str(args.get("text", "")).strip()
            if app_t:
                same_on_launcher = any(el.clickable and app_t.lower() in el.label.lower() for el in pruned.elements.values())
                js = None if same_on_launcher else format_commander_json("open", text=app_t)
                return js, f"打开应用「{app_t}」", has_input_flag

        elif kind == "system_button":
            btn = str(args.get("button", "Back")).lower()
            if btn == "back":
                return format_commander_json("back"), "返回上一页", has_input_flag
            if btn == "home":
                return format_commander_json("home"), "返回桌面", has_input_flag

        elif kind == "terminate" and str(args.get("status", "success")) == "success":
            return format_commander_json("terminate", status="done"), "完成任务", has_input_flag

        return None, None, has_input_flag

    else:
        # UI-Venus-1.5-30B-A3B: ONLY accept Type, Scroll, PressBack, or Click when actual `orig_position` hit `el` AND agrees with `<conclusion>`!
        m_typ = re.search(r"Type\(content=['\"](.+?)['\"]\)", act_str)
        m_scr = re.search(r"Scroll\(.*?direction=['\"](\w+)['\"]", act_str)
        if plan.get("func") == "Tap" and len(plan.get("orig_position") or []) >= 2:
            ox, oy = int(plan["orig_position"][0]), int(plan["orig_position"][1])
            hit_id = match_point_to_grouped_element(pruned, ox, oy) if pruned.elements else None
            concl = ""
            mc = re.search(r"<conclusion>(.*?)</conclusion>", str(plan.get("raw_model_output") or ""), flags=re.S)
            if mc:
                concl = mc.group(1).strip()
            if hit_id is not None and not pruned.elements[hit_id].is_unlabeled_icon:
                el = pruned.elements[hit_id]
                if not any(pk in el.label.lower() for pk in FORBIDDEN_PAY_KWS) and semantic_click_agrees(concl or str(st.get("thought") or ""), el):
                    if el.state in ("input", "hint") or el.editable:
                        has_input_flag = False
                    return (
                        format_commander_json("click_id", id_val=hit_id, label=el.label),
                        f"点击「{el.label[:12]}」",
                        has_input_flag,
                    )
            return None, None, has_input_flag
        elif m_typ:
            t_val = m_typ.group(1).strip()
            in_id = find_input_element_id(pruned)
            if t_val and (in_id > 0 or pruned.has_active_input):
                return format_commander_json("type", id_val=in_id, text=t_val), f"输入「{t_val[:12]}」", has_input_flag
        elif m_scr and ("<list scroll>" in pruned.xml_text or '<list scrollable="true">' in pruned.xml_text):
            d_raw = m_scr.group(1).lower()
            if d_raw in ("down", "up"):
                return (
                    format_commander_json("scroll", direction=d_raw),
                    ("向下滑动页面" if d_raw == "down" else "向上滑动页面"),
                    has_input_flag,
                )
        elif act_str.startswith("PressBack"):
            return format_commander_json("back"), "返回上一页", has_input_flag
        return None, None, has_input_flag


# ============================================================================
# Layer 1: Domestic RealMobile Verified SFT + Self-Healing + Empirical DPO Pairs
# ============================================================================

def extract_realmobile_sft_and_dpo(
    forbidden_fps: Set[str],
    max_sft: int = 950,
    max_vis: int = 130,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    sft_samples: List[Dict[str, Any]] = []
    dpo_pairs: List[Dict[str, Any]] = []
    vis_cnt = 0
    heal_cnt = 0

    task_files = sorted(REALMOBILE_DIR.glob("*/*/task.json"))
    rng.shuffle(task_files)

    for tf in task_files:
        try:
            ep = json.loads(tf.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        if ep.get("is_delete"):
            continue

        goal = str(ep.get("query") or ep.get("task") or "").strip()
        if not goal or any(bad in goal for bad in ("注销", "删除账号", "永久删除")):
            continue
        res = ep.get("screen_resolution") or [1080, 2400]
        sw, sh = int(res[0]), int(res[1])
        split_name = tf.parts[-3]
        is_venus = "UI-Venus" in split_name
        ep_dir = tf.parent
        ep_key = f"rm_{split_name}_{ep_dir.name}"
        steps_data = ep.get("data") or []
        if not steps_data:
            continue

        pruned_cache: Dict[int, GroupedPrunedScreen] = {}
        fp_cache: Dict[int, str] = {}
        for idx_s, st in enumerate(steps_data):
            xml_name = str(st.get("xml") or "").strip()
            if xml_name and (ep_dir / xml_name).exists():
                pr = prune_xml_grouped((ep_dir / xml_name).read_text(encoding="utf-8", errors="ignore"), sw, sh, runtime_slim=True)
                pruned_cache[idx_s] = pr
                fp_cache[idx_s] = xml_fingerprint(pr)

        if any(fp in forbidden_fps for fp in fp_cache.values()):
            continue

        # --- A. Mine Empirical Adjacent Mis-Click DPO Pairs (for GUI-Owl-32B) ---
        if not is_venus:
            for idx_s, st in enumerate(steps_data):
                if idx_s not in pruned_cache:
                    continue
                pr = pruned_cache[idx_s]
                act_s = str(st.get("action") or "")
                mr = str(st.get("model_response") or "")
                m_tc = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", mr, flags=re.DOTALL)
                if not m_tc:
                    continue
                try:
                    args = json.loads(m_tc.group(1)).get("arguments", {})
                except Exception:
                    continue
                if args.get("action") == "click" and len(args.get("coordinate") or []) >= 2:
                    px = int(float(args["coordinate"][0]) * sw / 1000.0)
                    py = int(float(args["coordinate"][1]) * sh / 1000.0)
                    hid_bad = match_point_to_grouped_element(pr, px, py)
                    if hid_bad and not pr.elements[hid_bad].is_unlabeled_icon and not semantic_click_agrees(act_s, pr.elements[hid_bad]):
                        quoted = [q.strip() for q in re.findall(r"[“\"'「]([^”\"'」]{2,15})[”\"'」]", act_s)]
                        if quoted:
                            cands = [
                                eid for eid, el in pr.elements.items()
                                if eid != hid_bad
                                and el.clickable
                                and el.state not in ("text", "disabled", "excluded")
                                and not el.is_unlabeled_icon
                                and not any(pk in el.label.lower() for pk in FORBIDDEN_PAY_KWS)
                                and any(q in el.label for q in quoted)
                            ]
                            if len(cands) == 1:
                                eid_good = cands[0]
                                el_good = pr.elements[eid_good]
                                el_bad = pr.elements[hid_bad]
                                has_in = False if (el_good.state in ("input", "hint") or el_good.editable) else pr.has_active_input
                                u_p = build_commander_xml_user_prompt(
                                    goal=goal,
                                    xml_tree_text=pr.xml_text,
                                    elem_count=len(pr.elements),
                                    history_text=f"Step 1: 已进入当前页面（准备操作「{quoted[0][:10]}」）" if idx_s > 0 else "",
                                    activity=infer_realistic_activity(str(st.get("foreground_app_package") or ""), pr),
                                    has_active_input=has_in,
                                    raw_text=pr.raw_text,
                                )
                                if "⛔ 当前页提示" not in u_p:
                                    dpo_pairs.append({
                                        "source": "dpo_rm_misclick",
                                        "episode_key": ep_key,
                                        "system": COMMANDER_XML_SYSTEM_PROMPT,
                                        "user": u_p,
                                        "chosen": format_commander_json("click_id", id_val=eid_good, label=el_good.label),
                                        "rejected": format_commander_json("click_id", id_val=hid_bad, label=el_bad.label),
                                    })

        # --- B. Mine Empirical Dead-Tap -> Self-Unstuck Recovery SFT + DPO Pairs ---
        if not is_venus:
            i_u = 0
            while i_u + 2 < len(steps_data):
                if i_u in fp_cache and (i_u + 1) in fp_cache and fp_cache[i_u] == fp_cache[i_u + 1]:
                    j_u = i_u + 1
                    while j_u + 1 < len(steps_data) and fp_cache.get(j_u) == fp_cache[i_u]:
                        if (j_u + 1) in fp_cache and fp_cache[j_u + 1] != fp_cache[j_u]:
                            pr_u = pruned_cache[j_u]
                            bad_js, bad_desc, _ = parse_rm_step_to_commander(steps_data[i_u], pr_u, sw, sh, False)
                            good_js, good_desc, has_in_g = parse_rm_step_to_commander(steps_data[j_u], pr_u, sw, sh, False)
                            if good_js and bad_desc and good_desc and bad_desc != good_desc:
                                act_nm = infer_realistic_activity(str(steps_data[j_u].get("foreground_app_package") or ""), pr_u)
                                # 1) Self-Healing SFT sample with `（⚠️页面无变化）` in history!
                                heal_hist = f"Step {i_u + 1}: {bad_desc}（⚠️页面无变化）"
                                u_heal = build_commander_xml_user_prompt(
                                    goal=goal,
                                    xml_tree_text=pr_u.xml_text,
                                    elem_count=len(pr_u.elements),
                                    history_text=heal_hist,
                                    activity=act_nm,
                                    has_active_input=has_in_g,
                                    raw_text=pr_u.raw_text,
                                )
                                if "⛔ 当前页提示" not in u_heal or '"action":"back"' in good_js:
                                    if heal_cnt < 140:
                                        sft_samples.append({
                                            "source": "realmobile_self_healing",
                                            "episode_key": ep_key,
                                            "system": COMMANDER_XML_SYSTEM_PROMPT,
                                            "user": u_heal,
                                            "assistant": good_js,
                                        })
                                        heal_cnt += 1
                                    # 2) Empirical DPO pair (`good_js` vs `bad_js`)!
                                    if bad_js and bad_js != good_js:
                                        dpo_pairs.append({
                                            "source": "dpo_rm_unstuck",
                                            "episode_key": ep_key,
                                            "system": COMMANDER_XML_SYSTEM_PROMPT,
                                            "user": u_heal,
                                            "chosen": good_js,
                                            "rejected": bad_js,
                                        })
                            i_u = j_u
                            break
                        j_u += 1
                i_u += 1

        # --- C. Extract Forward-Progressing Clean SFT Trajectory Steps ---
        if len(sft_samples) >= max_sft:
            continue

        history_records: List[Tuple[int, str]] = []
        seen_descs: Set[str] = set()
        visited_app_fps: Set[str] = set()

        for idx_s, st in enumerate(steps_data):
            if len(sft_samples) >= max_sft:
                break
            if st.get("exec_success") is False or idx_s not in pruned_cache:
                break

            pruned = pruned_cache[idx_s]
            fp_now = fp_cache[idx_s]
            fg_pkg = str(st.get("foreground_app_package") or "")
            is_launcher = ("home" in fg_pkg.lower() or "launcher" in fg_pkg.lower())

            if not is_launcher:
                if fp_now in visited_app_fps:
                    break
                visited_app_fps.add(fp_now)

            js_out, hist_desc, has_in_flag = parse_rm_step_to_commander(st, pruned, sw, sh, is_venus)
            if not hist_desc:
                break

            is_term = js_out is not None and '"action":"terminate"' in js_out
            if not is_term:
                if (idx_s + 1) not in fp_cache:
                    break
                next_pkg = str(steps_data[idx_s + 1].get("foreground_app_package") or "")
                if fp_cache[idx_s + 1] == fp_now and next_pkg == fg_pkg:
                    break
            else:
                if is_qa_or_destructive_goal(goal) or len(history_records) < 2:
                    break

            if (hist_desc in seen_descs and hist_desc not in ("向下滑动页面", "返回桌面")) or (
                history_records and history_records[-1][1] == hist_desc
            ):
                break
            seen_descs.add(hist_desc)

            step_num = idx_s + 1
            if js_out is not None:
                if '"visual_click"' in js_out:
                    if vis_cnt >= max_vis:
                        history_records.append((step_num, hist_desc))
                        continue
                    vis_cnt += 1

                hist_str = " -> ".join(f"Step {sn}: {hd}" for sn, hd in history_records[-4:])
                u_prompt = build_commander_xml_user_prompt(
                    goal=goal,
                    xml_tree_text=pruned.xml_text,
                    elem_count=len(pruned.elements),
                    history_text=hist_str,
                    activity=infer_realistic_activity(fg_pkg, pruned),
                    has_active_input=has_in_flag,
                    raw_text=pruned.raw_text,
                )
                if "⛔ 当前页提示" not in u_prompt or '"action":"back"' in js_out:
                    sft_samples.append({
                        "source": f"realmobile_{split_name}",
                        "episode_key": ep_key,
                        "system": COMMANDER_XML_SYSTEM_PROMPT,
                        "user": u_prompt,
                        "assistant": js_out,
                    })

            history_records.append((step_num, hist_desc))

    print(
        f"[Layer 1 Domestic RealMobile] SFT={len(sft_samples)} (self_healing={heal_cnt}, visual_click={vis_cnt}), "
        f"DPO_pairs={len(dpo_pairs)}",
        flush=True,
    )
    return sft_samples, dpo_pairs


# ============================================================================
# Layer 2: International Real-Device AndroidControl (Shards 00000 + 00001)
# ============================================================================

def _parse_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    val, shift, n = 0, 0, len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    return val, pos


def _parse_packed_varints(buf: bytes) -> List[int]:
    out, pos, n = [], 0, len(buf)
    while pos < n:
        v, pos = _parse_varint(buf, pos)
        out.append(v)
    return out


def _parse_proto(buf: bytes, start: int = 0, end: Optional[int] = None) -> Dict[int, List[Any]]:
    if end is None:
        end = len(buf)
    pos = start
    fields: Dict[int, List[Any]] = {}
    while pos < end:
        tag, pos = _parse_varint(buf, pos)
        fnum, wtype = tag >> 3, tag & 7
        if wtype == 0:
            v, pos = _parse_varint(buf, pos)
        elif wtype == 2:
            ln, pos = _parse_varint(buf, pos)
            v = buf[pos : pos + ln]
            pos += ln
        elif wtype == 5:
            v = struct.unpack("<f", buf[pos : pos + 4])[0]
            pos += 4
        elif wtype == 1:
            v = struct.unpack("<d", buf[pos : pos + 8])[0]
            pos += 8
        else:
            break
        fields.setdefault(fnum, []).append(v)
    return fields


def _to_signed32(v: int) -> int:
    if v >= (1 << 63):
        v -= 1 << 64
    elif v >= (1 << 31) and v < (1 << 32):
        v -= 1 << 32
    return int(v)


def decode_ac_forest_to_grouped_tree(forest_bytes: bytes) -> Tuple[Optional[RawXmlNode], int, int, str]:
    forest = _parse_proto(forest_bytes)
    win_roots: List[RawXmlNode] = []
    max_w, max_h = 1080, 2400
    fg_pkg = ""

    for w_idx, w_bytes in enumerate(forest.get(1, [])):
        w = _parse_proto(w_bytes)
        if 1 in w:
            wb = _parse_proto(w[1][0])
            wr = _to_signed32(wb.get(3, [0])[0])
            wbot = _to_signed32(wb.get(4, [0])[0])
            if 320 <= wr <= 3000 and 480 <= wbot <= 4000:
                max_w = max(max_w, wr)
                max_h = max(max_h, wbot)
        if 11 not in w:
            continue
        tree = _parse_proto(w[11][0])
        node_blobs = tree.get(1, [])
        if not node_blobs:
            continue

        parsed_nodes: List[Optional[RawXmlNode]] = [None] * len(node_blobs)
        child_id_lists: List[List[int]] = [[] for _ in range(len(node_blobs))]
        visible_flags: List[bool] = [True] * len(node_blobs)

        for idx, nb in enumerate(node_blobs):
            nd = _parse_proto(nb)
            is_vis = bool(nd.get(23, [1])[0])
            visible_flags[idx] = is_vis
            b_tuple = None
            if 2 in nd:
                bm = _parse_proto(nd[2][0])
                x1 = _to_signed32(bm.get(1, [0])[0])
                y1 = _to_signed32(bm.get(2, [0])[0])
                x2 = _to_signed32(bm.get(3, [0])[0])
                y2 = _to_signed32(bm.get(4, [0])[0])
                if x2 > x1 and y2 > y1:
                    b_tuple = (x1, y1, x2, y2)
            cls = nd[3][0].decode("utf-8", "ignore") if 3 in nd else ""
            desc = nd[4][0].decode("utf-8", "ignore") if 4 in nd else ""
            hint = nd[5][0].decode("utf-8", "ignore") if 5 in nd else ""
            pkg = nd[6][0].decode("utf-8", "ignore") if 6 in nd else ""
            txt = nd[7][0].decode("utf-8", "ignore") if 7 in nd else ""
            rid = nd[10][0].decode("utf-8", "ignore") if 10 in nd else ""
            if pkg and "systemui" not in pkg.lower() and "inputmethod" not in pkg.lower() and not fg_pkg:
                fg_pkg = pkg
            is_hint = (not txt and bool(hint)) or (bool(txt) and txt == hint)
            if not txt and hint:
                txt = hint

            cids: List[int] = []
            for raw_c in nd.get(25, []):
                if isinstance(raw_c, int):
                    cids.append(raw_c)
                elif isinstance(raw_c, bytes):
                    cids.extend(_parse_packed_varints(raw_c))
            child_id_lists[idx] = cids

            parsed_nodes[idx] = RawXmlNode(
                pkg=pkg,
                cls=cls,
                resource_id=rid,
                text=txt,
                content_desc=desc,
                bounds=b_tuple if is_vis else None,
                clickable=bool(nd.get(14, [0])[0]),
                long_clickable=bool(nd.get(19, [0])[0]),
                checkable=bool(nd.get(12, [0])[0]),
                checked=bool(nd.get(13, [0])[0]),
                editable=bool(nd.get(15, [0])[0]) or ("EditText" in cls),
                focused=bool(nd.get(18, [0])[0]),
                selected=bool(nd.get(22, [0])[0]),
                scrollable=bool(nd.get(21, [0])[0]),
                is_hint=is_hint,
                enabled=bool(nd.get(16, [1])[0]),
                window_layer=w_idx,
            )

        referenced: Set[int] = set()
        for idx, node_obj in enumerate(parsed_nodes):
            if node_obj is None or not visible_flags[idx]:
                continue
            for cid in child_id_lists[idx]:
                if 0 <= cid < len(parsed_nodes) and cid != idx and visible_flags[cid]:
                    ch_obj = parsed_nodes[cid]
                    if ch_obj is not None:
                        node_obj.children.append(ch_obj)
                        referenced.add(cid)

        for idx, node_obj in enumerate(parsed_nodes):
            if idx not in referenced and node_obj is not None and visible_flags[idx]:
                win_roots.append(node_obj)
                break

    if not win_roots:
        return None, max_w, max_h, fg_pkg
    return RawXmlNode(cls="hierarchy", children=win_roots), max_w, max_h, fg_pkg


def _iter_ac_records(gz_stream, max_episodes: int = 900) -> Iterable[Dict[str, Any]]:
    ep_read = 0
    while ep_read < max_episodes:
        hdr = gz_stream.read(8)
        if len(hdr) < 8:
            break
        rec_len = struct.unpack("<Q", hdr)[0]
        gz_stream.read(4)
        payload = gz_stream.read(rec_len)
        gz_stream.read(4)
        ep_read += 1
        ex = _parse_proto(payload)
        if 1 not in ex:
            continue
        yield {
            _parse_proto(e)[1][0].decode("utf-8"): _parse_proto(_parse_proto(e)[2][0])
            for e in _parse_proto(ex[1][0]).get(1, [])
        }


def extract_android_control_bilingual_sft_and_dpo(
    max_sft: int = 1800,
    max_dpo: int = 220,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    sft_samples: List[Dict[str, Any]] = []
    dpo_pairs: List[Dict[str, Any]] = []
    term_cnt = 0
    vis_en_cnt = 0
    heal_ac_cnt = 0
    ep_seq = 0

    def process_episode_stream(records_iter: Iterable[Dict[str, Any]], shard_tag: str):
        nonlocal term_cnt, vis_en_cnt, heal_ac_cnt, ep_seq
        for fmap in records_iter:
            if len(sft_samples) >= max_sft:
                break
            if "goal" not in fmap or "actions" not in fmap or "accessibility_trees" not in fmap:
                continue

            goal = _parse_proto(fmap["goal"][1][0])[1][0].decode("utf-8", "ignore").strip()
            if not goal or any(k in goal.lower() for k in ("pay ", "purchase", "checkout", "place order", "delete account")):
                continue
            act_blobs = _parse_proto(fmap["actions"][1][0]).get(1, [])
            at_blobs = _parse_proto(fmap["accessibility_trees"][1][0]).get(1, [])
            step_instrs = (
                [b.decode("utf-8", "ignore").strip() for b in _parse_proto(fmap["step_instructions"][1][0]).get(1, [])]
                if "step_instructions" in fmap
                else []
            )
            if not act_blobs or len(at_blobs) < len(act_blobs) + 1:
                continue

            ep_seq += 1
            ep_key = f"ac_{shard_tag}_{ep_seq}"
            pruned_steps: List[GroupedPrunedScreen] = []
            pkgs: List[str] = []
            for b in at_blobs[: len(act_blobs) + 1]:
                rt, sw, sh, pkg = decode_ac_forest_to_grouped_tree(b)
                pruned_steps.append(prune_tree_grouped_xml(rt, screen_w=sw, screen_h=sh, runtime_slim=True))
                pkgs.append(pkg)

            # Also check for empirical self-healing pairs in AndroidControl (`fp[i] == fp[i+1]` then `fp[i+1] != fp[i+2]`)!
            for idx_h in range(len(act_blobs) - 1):
                pr_a, pr_b, pr_c = pruned_steps[idx_h], pruned_steps[idx_h + 1], pruned_steps[idx_h + 2]
                if len(pr_b.elements) >= 4 and xml_fingerprint(pr_a) == xml_fingerprint(pr_b) and xml_fingerprint(pr_b) != xml_fingerprint(pr_c):
                    try:
                        ao_bad = json.loads(act_blobs[idx_h].decode("utf-8"))
                        ao_good = json.loads(act_blobs[idx_h + 1].decode("utf-8"))
                    except Exception:
                        continue
                    if ao_bad.get("action_type") == "click" and ao_good.get("action_type") == "click":
                        hb = match_point_to_grouped_element(pr_b, int(ao_bad.get("x", -1)), int(ao_bad.get("y", -1)))
                        hg = match_point_to_grouped_element(pr_b, int(ao_good.get("x", -1)), int(ao_good.get("y", -1)))
                        if (
                            hb is not None and hg is not None and hb != hg
                            and not pr_b.elements[hb].is_unlabeled_icon
                            and not pr_b.elements[hg].is_unlabeled_icon
                            and pr_b.elements[hb].label[:12] != pr_b.elements[hg].label[:12]
                        ):
                            el_b, el_g = pr_b.elements[hb], pr_b.elements[hg]
                            has_in = False if (el_g.state in ("input", "hint") or el_g.editable) else pr_b.has_active_input
                            u_h = build_commander_xml_user_prompt(
                                goal=goal,
                                xml_tree_text=pr_b.xml_text,
                                elem_count=len(pr_b.elements),
                                history_text=f"Step {idx_h+1}: 点击「{el_b.label[:12]}」（⚠️页面无变化）",
                                activity=infer_realistic_activity(pkgs[idx_h + 1], pr_b),
                                has_active_input=has_in,
                            )
                            js_g = format_commander_json("click_id", id_val=hg, label=el_g.label)
                            js_b = format_commander_json("click_id", id_val=hb, label=el_b.label)
                            if heal_ac_cnt < 90:
                                sft_samples.append({
                                    "source": "android_control_self_healing",
                                    "episode_key": ep_key,
                                    "system": COMMANDER_XML_SYSTEM_PROMPT,
                                    "user": u_h,
                                    "assistant": js_g,
                                })
                                heal_ac_cnt += 1
                            if len(dpo_pairs) < max_dpo:
                                dpo_pairs.append({
                                    "source": "dpo_ac_international",
                                    "episode_key": ep_key,
                                    "system": COMMANDER_XML_SYSTEM_PROMPT,
                                    "user": u_h,
                                    "chosen": js_g,
                                    "rejected": js_b,
                                })

            history_records: List[Tuple[int, str]] = []
            seen_ac_descs: Set[str] = set()
            visited_ac_fps: Set[str] = set()
            clean_ep = True

            for step_i, ab in enumerate(act_blobs):
                if len(sft_samples) >= max_sft:
                    break
                try:
                    act_obj = json.loads(ab.decode("utf-8"))
                except Exception:
                    clean_ep = False
                    break

                pruned = pruned_steps[step_i]
                next_pruned = pruned_steps[step_i + 1]
                fp_cur = xml_fingerprint(pruned)
                is_launcher = ("launcher" in pkgs[step_i].lower() or "nexuslauncher" in pkgs[step_i].lower())
                if len(pruned.elements) < 4 or (not is_launcher and fp_cur in visited_ac_fps):
                    clean_ep = False
                    break
                if not is_launcher:
                    visited_ac_fps.add(fp_cur)
                if fp_cur == xml_fingerprint(next_pruned):
                    clean_ep = False
                    break

                atype = act_obj.get("action_type", "")
                s_instr = step_instrs[step_i] if step_i < len(step_instrs) else ""
                assistant_json: Optional[str] = None
                hist_desc = ""
                has_input_flag = pruned.has_active_input
                clicked_eid: Optional[int] = None

                if atype == "click":
                    px, py = int(act_obj.get("x", -1)), int(act_obj.get("y", -1))
                    hit_id = match_point_to_grouped_element(pruned, px, py)
                    if hit_id is not None and not pruned.elements[hit_id].is_unlabeled_icon:
                        el = pruned.elements[hit_id]
                        if (
                            len(el.label) >= 2
                            and not re.search(r"[\ue000-\uf8ff]", el.label)
                            and not any(pk in el.label.lower() for pk in FORBIDDEN_PAY_KWS)
                        ):
                            if el.state in ("input", "hint") or el.editable:
                                has_input_flag = False
                            assistant_json = format_commander_json("click_id", id_val=hit_id, label=el.label)
                            hist_desc = f"点击「{el.label[:12]}」"
                            clicked_eid = hit_id
                    elif vis_en_cnt < 90 and s_instr:
                        en_tgt = clean_en_visual_target(s_instr)
                        already_xml = any(
                            el.clickable and not el.is_unlabeled_icon and len(el.label) >= 3
                            and (en_tgt.lower() in el.label.lower() or el.label.lower() in en_tgt.lower())
                            for el in pruned.elements.values()
                        )
                        if en_tgt and not already_xml and not any(pk in en_tgt.lower() for pk in FORBIDDEN_PAY_KWS):
                            assistant_json = format_commander_json("visual_click", target=en_tgt)
                            hist_desc = f"视觉点击「{en_tgt[:12]}」"
                            vis_en_cnt += 1

                elif atype == "input_text":
                    txt = str(act_obj.get("text", "")).strip()
                    in_id = find_input_element_id(pruned)
                    if txt and in_id > 0:
                        assistant_json = format_commander_json("type", id_val=in_id, text=txt)
                        hist_desc = f"输入「{txt[:12]}」"
                elif atype == "scroll":
                    s_dir = str(act_obj.get("direction", "down")).lower()
                    if s_dir in ("down", "up") and ("<list scroll>" in pruned.xml_text or '<list scrollable="true">' in pruned.xml_text):
                        assistant_json = format_commander_json("scroll", direction=s_dir)
                        hist_desc = "向下滑动页面" if s_dir == "down" else "向上滑动页面"
                elif atype == "navigate_back":
                    assistant_json = format_commander_json("back")
                    hist_desc = "返回上一页"
                elif atype == "navigate_home":
                    assistant_json = format_commander_json("home")
                    hist_desc = "返回桌面"
                elif atype == "open_app":
                    app_name = str(act_obj.get("app_name", "")).strip()
                    if app_name and not any(app_name.lower() in el.label.lower() for el in pruned.elements.values()):
                        assistant_json = format_commander_json("open", text=app_name)
                        hist_desc = f"打开应用「{app_name}」"

                if (
                    not assistant_json
                    or not hist_desc
                    or (hist_desc in seen_ac_descs and hist_desc not in ("向下滑动页面", "返回桌面"))
                    or (history_records and history_records[-1][1] == hist_desc)
                ):
                    clean_ep = False
                    break

                seen_ac_descs.add(hist_desc)
                hist_str = " -> ".join(f"Step {sn}: {hd}" for sn, hd in history_records[-4:])
                u_prompt = build_commander_xml_user_prompt(
                    goal=goal,
                    xml_tree_text=pruned.xml_text,
                    elem_count=len(pruned.elements),
                    history_text=hist_str,
                    activity=infer_realistic_activity(pkgs[step_i], pruned),
                    has_active_input=has_input_flag,
                )
                sft_samples.append({
                    "source": "android_control",
                    "episode_key": ep_key,
                    "system": COMMANDER_XML_SYSTEM_PROMPT,
                    "user": u_prompt,
                    "assistant": assistant_json,
                })

                # Also mine `<card>` sibling disambiguation DPO pairs on real international screens!
                if clicked_eid is not None and len(dpo_pairs) < max_dpo:
                    el_w = pruned.elements[clicked_eid]
                    if el_w.card_group != 0:
                        # Find an identical-label button (e.g. "Add", "More", "Delete", "Share") inside a DIFFERENT `<card>`!
                        wrong_card_cands = [
                            eid for eid, el in pruned.elements.items()
                            if eid != clicked_eid
                            and el.clickable
                            and el.card_group != el_w.card_group
                            and not el.is_unlabeled_icon
                            and el.label == el_w.label
                        ]
                        if wrong_card_cands:
                            bad_id = wrong_card_cands[0]
                            dpo_pairs.append({
                                "source": "dpo_ac_card_sibling",
                                "episode_key": ep_key,
                                "system": COMMANDER_XML_SYSTEM_PROMPT,
                                "user": u_prompt,
                                "chosen": assistant_json,
                                "rejected": format_commander_json("click_id", id_val=bad_id, label=pruned.elements[bad_id].label),
                            })

                history_records.append((step_i + 1, hist_desc))

            if clean_ep and len(history_records) >= 2 and term_cnt < 120 and rng.random() < 0.45:
                t_pruned = pruned_steps[len(act_blobs)]
                if len(t_pruned.elements) >= 4:
                    hist_str = " -> ".join(f"Step {sn}: {hd}" for sn, hd in history_records[-4:])
                    u_prompt = build_commander_xml_user_prompt(
                        goal=goal,
                        xml_tree_text=t_pruned.xml_text,
                        elem_count=len(t_pruned.elements),
                        history_text=hist_str,
                        activity=infer_realistic_activity(pkgs[len(act_blobs)], t_pruned),
                    )
                    sft_samples.append({
                        "source": "android_control_terminal",
                        "episode_key": ep_key,
                        "system": COMMANDER_XML_SYSTEM_PROMPT,
                        "user": u_prompt,
                        "assistant": format_commander_json("terminate", status="done"),
                    })
                    term_cnt += 1

    # 1. Read local Shard 00000
    if AC_SHARD_0.exists():
        with gzip.open(AC_SHARD_0, "rb") as f0:
            process_episode_stream(_iter_ac_records(f0, max_episodes=800), "s0")

    # 2. Stream additional international episodes from Shard 00001 if we still have budget!
    if len(sft_samples) < max_sft:
        try:
            with urllib.request.urlopen(AC_SHARD_1_URL, timeout=20) as resp:
                with gzip.GzipFile(fileobj=resp) as f1:
                    process_episode_stream(_iter_ac_records(f1, max_episodes=350), "s1")
        except Exception as e:
            print(f"[Layer 2 Note] Streamed shard 00001 stopped early: {e}", flush=True)

    print(
        f"[Layer 2 International AndroidControl] SFT={len(sft_samples)} "
        f"(self_healing={heal_ac_cnt}, en_visual={vis_en_cnt}, terminate={term_cnt}), DPO_pairs={len(dpo_pairs)}",
        flush=True,
    )
    return sft_samples, dpo_pairs


# ============================================================================
# Layer 3: Dense Domestic & International Strategy Suite + Safety DPO Pairs
# ============================================================================

def generate_dense_strategy_sft_and_dpo(seed: int = 2026) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    sft_samples: List[Dict[str, Any]] = []
    dpo_pairs: List[Dict[str, Any]] = []

    def count_ids(xml_s: str) -> int:
        return len(re.findall(r"\[\d+(?::[a-z]+)?\]", xml_s))

    def add_sft_and_opt_dpo(
        goal: str,
        xml_tree: str,
        chosen_json: str,
        rejected_json: Optional[str] = None,
        history: str = "",
        act: str = "AppActivity",
        home: str = "",
        excluded: Optional[List[str]] = None,
        has_input: bool = False,
        raw_text: str = "",
        tag: str = "cn_grouped",
        ep_key: str = "",
    ):
        n_nodes = count_ids(xml_tree)
        u = build_commander_xml_user_prompt(
            goal=goal,
            xml_tree_text=xml_tree,
            elem_count=n_nodes,
            history_text=history,
            activity=act,
            home_address=home,
            excluded_candidates=excluded,
            has_active_input=has_input,
            raw_text=raw_text,
        )
        ek = ep_key or f"{tag}_{len(sft_samples)}"
        sft_samples.append({
            "source": tag,
            "episode_key": ek,
            "system": COMMANDER_XML_SYSTEM_PROMPT,
            "user": u,
            "assistant": chosen_json,
        })
        if rejected_json and rejected_json != chosen_json:
            dpo_pairs.append({
                "source": f"dpo_{tag}",
                "episode_key": ek,
                "system": COMMANDER_XML_SYSTEM_PROMPT,
                "user": u,
                "chosen": chosen_json,
                "rejected": rejected_json,
            })

    apps = ["淘宝", "拼多多", "唯品会", "天猫超市", "苏宁易购", "山姆会员商店", "盒马", "得物", "京东"]
    homes = [
        "翠苑三区", "文三新村", "锦绣江南", "云栖小镇", "世纪新城", "蔚蓝公寓",
        "紫金港家园", "春江花月", "金色海岸", "万科魅力之城", "星河湾花园", "绿城兰园",
    ]
    offices = ["创智大厦8楼", "软件园二期B座", "海创园A3栋", "国际金融中心18楼", "未来科技城E座", "张江微电子港"]

    catalog = [
        (
            "cat_shampoo", "正装洗发水", "去屑洗发水500ml",
            [
                "洗发水旅行装小样 50ml*2袋 便携体验装 ¥4.9",
                "洗发水按压泵头配件 通用挤压嘴不含液体 ¥2.8",
                "洗发水空瓶分装瓶 300ml塑料瓶 ¥5.5",
                "【预售定金】进口氨基酸洗发露 需付尾款 ¥20.0",
            ],
            [
                ("自营 海飞丝清爽去油去屑洗发露 500g 正装大瓶", "¥32.9"),
                ("清扬男士去屑控油洗发水 500g 官方正品现货", "¥39.8"),
                ("欧莱雅玻尿酸水光洗发露 440ml 整瓶正装", "¥54.0"),
            ],
            [
                ("【体验装】去屑洗发水50ml小样", "￥9.9"),
                ("【双支囤货】去屑洗发露500ml*2瓶", "￥62.0"),
                ("【特惠单瓶】清爽去屑洗发露500ml", "￥29.9"),
                ("【控油单瓶】劲爽去屑洗发露500ml", "￥34.9"),
            ],
            2, "在规格面板选择最便宜的一瓶500ml单支洗发水",
        ),
        (
            "cat_water", "整箱矿泉水", "天然矿泉水24瓶整箱",
            [
                "桶装水电动抽水器 饮水机按压泵配件 ¥9.9",
                "农夫山泉矿泉水 380ml*2瓶 试饮小包装 ¥3.9",
                "一次性水杯纸杯 100只装 ¥6.8",
            ],
            [
                ("怡宝纯净水 555ml*24瓶 家庭整箱装", "¥28.5"),
                ("农夫山泉饮用天然水 550ml*24瓶 整箱包邮", "¥31.9"),
                ("百岁山天然矿泉水 570ml*24瓶 整箱装", "¥36.8"),
            ],
            [
                ("【便携半箱】380ml*12瓶", "￥18.9"),
                ("【实惠整箱】550ml*24瓶标准装", "￥27.9"),
                ("【玻璃瓶礼盒】750ml*12瓶", "￥88.0"),
                ("【双箱团购】550ml*48瓶", "￥54.0"),
            ],
            1, "在规格面板选择最便宜的24瓶整箱矿泉水",
        ),
        (
            "cat_kbd", "全新机械键盘", "机械键盘无线三模",
            [
                "机械键盘拔键器拔轴器清洁刷套装 ¥4.5",
                "PBT透光键帽套装 不含键盘本体 ¥29.9",
                "【定金膨胀】客制化铝坨坨机械键盘 需付尾款 ¥50.0",
            ],
            [
                ("前行者X87三模客制化机械键盘 成品整机现货", "¥129.0"),
                ("VGN N75 Pro 无线三模机械键盘 全新原封现货", "¥149.0"),
                ("罗技G610背光游戏机械键盘 国行正品全新", "¥399.0"),
            ],
            [
                ("【单卖配件】防尘罩+拔轴器(不含键盘)", "￥12.9"),
                ("【有线单模版】白光红轴87键", "￥89.0"),
                ("【无线三模版】极昼白-灰木轴87键", "￥129.0"),
                ("【无线三模版】暗夜黑-蜜桃轴87键", "￥149.0"),
            ],
            2, "在规格面板选择最便宜的无线三模版87键键盘",
        ),
        (
            "cat_catfood", "正品猫粮大包", "全价冻干猫粮5kg",
            [
                "猫咪主食猫粮试吃装 50g*3袋 体验小样 ¥6.9",
                "储粮桶密封防潮宠物猫粮空桶 ¥15.8",
                "猫粮勺子定量称重勺配件 ¥4.9",
            ],
            [
                ("网易严选全价冻干双拼猫粮 5kg 大包通用", "¥139.0"),
                ("卫仕全阶段无谷鸡肉冻干猫粮 5kg 正装大袋", "¥168.0"),
                ("皇家室内成猫粮 I27 10kg 旗舰店现货", "¥359.0"),
            ],
            [
                ("【试吃装】全价猫粮100g体验包", "￥9.9"),
                ("【小包装】全价冻干猫粮1.5kg", "￥59.0"),
                ("【特惠大包】全价鸡肉冻干猫粮5kg单袋", "￥135.0"),
                ("【三文鱼味】全价鱼肉冻干猫粮5kg单袋", "￥148.0"),
            ],
            2, "在规格面板选最便宜的一袋5kg单包猫粮",
        ),
        (
            "cat_charger", "65W快充充电头", "65W氮化镓快充充电器",
            [
                "充电器保护套缠绕绳卡通硅胶壳 ¥3.8",
                "数据线收纳理线器魔术贴扎带10根 ¥2.5",
                "单卖USB转Type-C迷你转接头不含充电器 ¥5.9",
            ],
            [
                ("倍思65W GaN5氮化镓充电头 苹果安卓笔记本快充", "¥64.9"),
                ("绿联65W氮化镓快充充电器 多口Type-C插头现货", "¥69.0"),
                ("安克Anker 65W氮化镓折叠插脚快充头", "¥109.0"),
            ],
            [
                ("【单线不含头】100W快充数据线1米", "￥19.9"),
                ("【迷你20W】手机慢充单口头", "￥29.9"),
                ("【经典黑】65W氮化镓三口单充电头", "￥62.9"),
                ("【套装】65W氮化镓三口头+线", "￥79.9"),
            ],
            2, "在规格面板选最便宜的65W氮化镓充电头款式",
        ),
        (
            "cat_tissue", "抽纸", "家用抽纸",
            [
                "桌面纸巾盒塑料抽纸收纳空盒不含纸 ¥0.65",
                "车载遮阳板纸巾夹挂袋皮质空套 ¥1.20",
            ],
            [
                ("清柔原木纯品便携抽纸 1包体验装", "¥0.79"),
                ("洁雅加厚3层100抽家用面巾纸", "¥1.58"),
                ("心相印茶语抽纸整箱24包", "¥28.9"),
            ],
            [
                ("【空盒】亚克力透明纸巾盒", "￥3.9"),
                ("【单包】3层100抽原木抽纸1包", "￥1.29"),
                ("【提装】3层100抽*6包", "￥6.9"),
                ("【整箱】3层100抽*24包", "￥24.9"),
            ],
            1, "在规格面板选择最便宜的单包抽纸",
        ),
        (
            "cat_laundry", "桶装洗衣液", "深层洁净洗衣液2kg",
            [
                "洗衣液分装空瓶带刻度替换空壶 ¥3.5",
                "旅行便携洗衣液体验袋 30g*2袋小样 ¥1.9",
                "洗衣机槽清洁泡腾片12块 ¥6.5",
            ],
            [
                ("蓝月亮深层洁净薰衣草洗衣液 2kg 大桶正装", "¥24.9"),
                ("超能植翠低泡天然皂液洗衣液 2.5kg 正品整桶", "¥29.8"),
                ("奥妙除菌除螨酵素洗衣液 3kg 家庭大桶装", "¥38.9"),
            ],
            [
                ("【试用袋】50g便携小样", "￥2.9"),
                ("【补充袋】500g袋装", "￥8.9"),
                ("【实惠单桶】薰衣草2kg桶装", "￥23.9"),
                ("【清香单桶】风清白兰2kg桶装", "￥26.9"),
            ],
            2, "在规格面板选最便宜的一桶2kg桶装洗衣液",
        ),
        (
            "cat_coffee", "罐装冻干咖啡", "纯黑冻干咖啡粉罐装",
            [
                "咖啡搅拌勺长柄不锈钢小勺子配件 ¥2.9",
                "美式速溶黑咖啡试喝装 2g*2颗小样 ¥3.8",
                "玻璃吸管随行空杯不含咖啡 ¥8.9",
            ],
            [
                ("雀巢金牌冻干美式纯黑咖啡 80g 玻璃罐装现货", "¥36.9"),
                ("隅田川进口锁鲜冻干黑咖啡粉 100g 整罐装", "¥39.9"),
                ("三顿半超即溶精品冻干美式咖啡 18颗罐装", "¥69.0"),
            ],
            [
                ("【尝鲜2颗】迷你数字杯体验装", "￥4.9"),
                ("【袋装补充】速溶粉50g袋装", "￥19.9"),
                ("【经典单罐】醇香美式冻干80g罐装", "￥34.9"),
                ("【深度烘焙】浓醇黑巧冻干80g罐装", "￥39.9"),
            ],
            2, "在规格面板选最便宜的一罐80g罐装冻干咖啡",
        ),
    ]

    placeholders = [
        "连衣裙夏款", "手机支架桌面", "防晒衣女透气", "电动牙刷替换头",
        "零食大礼包整箱", "运动大容量水杯", "蓝牙鼠标静音", "护手霜保湿",
    ]
    top_tabs_pool = ["关注", "特价", "秒送", "新品", "百亿补贴", "生鲜", "家电", "数码", "超市", "分类", "领券"]
    feed_pool = ["限时秒杀", "国家补贴", "9.9包邮", "大牌闪购", "京东快递", "看病买药", "生活缴费", "拍拍二手", "新品首发", "排行榜"]
    filter_chips_pool = ["京东物流", "次日达", "包邮", "品牌补贴", "仅看有货", "官方自营", "赠运费险"]
    detail_extras_pool = [
        "立影3D", "视频讲解", "图集", "口碑评价", "满99减10领券", "7天价保",
        "正品险", "极速审核", "热卖榜第2名", "企业会员专享立减", "免举证退换货",
    ]

    # 1. Dense Home Search + Missing Search `visual_click` + Search Input (180 SFT + 60 DPO)
    for i_h in range(60):
        app = rng.choice(apps)
        home = rng.choice(homes)
        cat_id, target_short, kw, _, _, _, _, _ = catalog[i_h % len(catalog)]
        ph = rng.choice(placeholders)
        goal = rng.choice([
            f"在{app}买最便宜的{target_short}寄到我家，确认订单无误后停在付款前",
            f"打开{app}挑一件最便宜的{target_short}送到我家，停在提交订单前",
            f"在{app}下单最便宜的正品{target_short}寄我家，到结算页核对地址停下",
        ])

        n_pre = rng.randint(3, 7)
        chosen_tabs = rng.sample(top_tabs_pool, n_pre + 3)
        nid = 1
        row1 = [f"[{nid+k}{':selected' if k==1 else ''}] {tb}" for k, tb in enumerate(chosen_tabs[:n_pre])]
        nid += n_pre
        row2 = [f"[{nid}] 扫一扫"]
        nid += 1
        if i_h % 2 == 0:
            search_click_id = nid
            search_lbl = ph
            row2.append(f"[{nid}] {ph}")
            nid += 1
            row2.append(f"[{nid}:text] 搜索栏")
            nid += 1
        else:
            search_click_id = nid
            search_lbl = f"搜索框 {ph}"
            row2.append(f"[{nid}] {search_lbl}")
            nid += 1
        row2.append(f"[{nid}] 拍照购")
        nid += 1
        row2.append(f"[{nid}] 搜索")
        nid += 1
        row3 = [f"[{nid+k}] {tb}" for k, tb in enumerate(chosen_tabs[n_pre:])]
        nid += 3

        f_items = rng.sample(feed_pool, 6)
        c1 = " | ".join(f"[{nid+k}] {f_items[k]}" for k in range(3))
        nid += 3
        c2 = " | ".join(f"[{nid+k}] {f_items[3+k]}" for k in range(3))
        nid += 3
        feed_trap_id = nid + 1
        c3 = f"[{nid}] 不感兴趣 | [{feed_trap_id}] 精选好物补贴价 ¥{rng.randint(15,79)}.9"
        nid += 2
        foot = f"[{nid}:selected] 首页 | [{nid+1}] 逛一逛 | [{nid+2}] 消息{rng.randint(1,29)} | [{nid+3}] 购物车{rng.randint(1,19)} | [{nid+4}] 我的"

        dense_home_xml = (
            f"<header>\n  {' | '.join(row1)}\n  {' | '.join(row2)}\n  {' | '.join(row3)}\n</header>\n"
            f"<list scrollable=\"true\">\n  <card>{c1}</card>\n  <card>{c2}</card>\n  <card>{c3}</card>\n</list>\n"
            f"<footer>\n  {foot}\n</footer>"
        )
        # DPO negative on Home: typing before focusing search bar (`type`) OR clicking random feed item!
        rej_home = (
            format_commander_json("type", id_val=search_click_id, text=target_short)
            if i_h % 2 == 0
            else format_commander_json("click_id", id_val=feed_trap_id, label="精选好物补贴价")
        )
        add_sft_and_opt_dpo(
            goal=goal,
            xml_tree=dense_home_xml,
            chosen_json=format_commander_json("click_id", id_val=search_click_id, label=search_lbl),
            rejected_json=rej_home if i_h < 35 else None,
            history=f"Step 1: 打开应用「{app}」（进入首页）",
            act="MainFrameActivity",
            home=home,
            tag="cn_home_search_click",
            ep_key=f"{cat_id}_h{i_h}",
        )

        no_s_tabs = rng.sample(top_tabs_pool, 5)
        home_no_search = (
            f"<header>\n  [1] {no_s_tabs[0]} | [2:selected] 推荐 | [3] {no_s_tabs[1]} | [4] {no_s_tabs[2]} | [5] {no_s_tabs[3]}\n</header>\n"
            f"<list scrollable=\"true\">\n"
            f"  <card>[6] {f_items[0]} | [7] {f_items[1]} | [8] {f_items[2]}</card>\n"
            f"  <card>[9] 补贴专场 ¥{rng.randint(12,68)}.9 | [10] 自营秒送</card>\n"
            f"  <card>[11] 精选热卖单品 ¥{rng.randint(19,159)}.0 | [12] 加入购物车</card>\n"
            f"</list>\n"
            f"<footer>\n  [13:selected] 首页 | [14] 逛 | [15] 消息 | [16] 购物车 | [17] 我的\n</footer>"
        )
        add_sft_and_opt_dpo(
            goal=goal,
            xml_tree=home_no_search,
            chosen_json=format_commander_json("visual_click", target="页面顶部搜索框"),
            rejected_json=format_commander_json("click_id", id_val=11, label="精选热卖单品") if i_h < 30 else None,
            history=f"Step 1: 打开应用「{app}」",
            act="MainFrameActivity",
            home=home,
            tag="cn_home_missing_search_visual",
            ep_key=f"{cat_id}_h{i_h}",
        )

        hist_chips = rng.sample(["垃圾袋加厚", "洗衣液补充装", "Type-C数据线", "抽纸整箱", "蓝牙耳机", "保温杯", "猫砂"], 4)
        in_id = rng.choice([2, 3])
        hdr_in = (
            f"  [1:icon] 返回 | [2:hint] {ph} | [3] 搜索"
            if in_id == 2
            else f"  [1:icon] 返回 | [2:icon] 扫一扫 | [3:hint] {ph} | [4] 搜索"
        )
        base_i = 4 if in_id == 2 else 5
        in_xml = (
            f"<header>\n{hdr_in}\n</header>\n"
            f"<list>\n  <card>[{base_i}:text] 历史搜索 | [{base_i+1}:icon] 删除</card>\n"
            f"  [{base_i+2}] {hist_chips[0]} | [{base_i+3}] {hist_chips[1]} | [{base_i+4}] {hist_chips[2]} | [{base_i+5}] {hist_chips[3]}\n</list>"
        )
        add_sft_and_opt_dpo(
            goal=goal,
            xml_tree=in_xml,
            chosen_json=format_commander_json("type", id_val=in_id, text=target_short if i_h % 2 == 0 else kw),
            history="Step 1: 点击页面顶部搜索框（进入搜索输入页）",
            act="SearchActivity",
            home=home,
            has_input=True,
            tag="cn_search_input_type",
            ep_key=f"{cat_id}_h{i_h}",
        )

    # 2. Dense Search Results: Hidden Sort -> Sort Menu -> Trap Skip -> Excluded Taboo Skip (240 SFT + 120 DPO)
    sort_labels = ["综合推荐", "综合排序", "默认排序"]
    asc_labels = ["价格从低到高", "价格升序", "低价优先"]

    for i_s in range(60):
        app = rng.choice(apps)
        home = rng.choice(homes)
        cat_id, target_short, kw, traps, valids, _, _, _ = catalog[i_s % len(catalog)]
        goal = f"在{app}买最便宜的{target_short}寄到我家，停在提交订单前"
        s_lbl = rng.choice(sort_labels)
        a_lbl = rng.choice(asc_labels)

        pre_hdr = [f"搜索框，{kw}", "返回", "删除", "拍照购", "显示模式, 列表"]
        k_h1 = rng.randint(3, len(pre_hdr))
        nid = 1
        h_line1 = [f"[{nid+k}] {x}" for k, x in enumerate(pre_hdr[:k_h1])]
        nid += k_h1
        sub_tabs = [("全部", ":selected"), ("秒送", ""), ("店铺", ""), ("口碑", "")]
        k_h2 = rng.randint(2, 4)
        h_line2 = [f"[{nid+k}{st}] {tn}" for k, (tn, st) in enumerate(sub_tabs[:k_h2])]
        nid += k_h2
        h_line3 = [f"[{nid}:selected] {home}"]
        nid += 1
        sort_btn_id = nid
        s_drop = f"{s_lbl}▼"
        h_line3.append(f"[{nid}:selected] {s_drop}")
        nid += 1
        h_line3.append(f"[{nid}] 销量")
        nid += 1
        h_line3.append(f"[{nid}] 筛选")
        nid += 1
        chips = rng.sample(filter_chips_pool, rng.randint(3, 5))
        h_line4 = [f"[{nid+k}:unchecked] {ch}" for k, ch in enumerate(chips)]
        nid += len(chips)

        first_unsorted_item_id = nid
        body_rows = []
        for vt, vp in valids:
            body_rows.append(f"  <card>[{nid}] {vt} {vp} | [{nid+1}] 加购物车</card>")
            nid += 2

        unsorted_dense_xml = (
            f"<header>\n  {' | '.join(h_line1)}\n  {' | '.join(h_line2)}\n  {' | '.join(h_line3)}\n  {' | '.join(h_line4)}\n</header>\n"
            f"<list scrollable=\"true\">\n" + "\n".join(body_rows) + "\n</list>"
        )
        # DPO negative: clicking unsorted first item without sorting by cheapest first!
        add_sft_and_opt_dpo(
            goal=goal,
            xml_tree=unsorted_dense_xml,
            chosen_json=format_commander_json("click_id", id_val=sort_btn_id, label=s_drop),
            rejected_json=format_commander_json("click_id", id_val=first_unsorted_item_id, label=valids[0][0][:14]) if i_s < 40 else None,
            history=f"Step 1: 点击搜索框 -> Step 2: 输入「{kw}」（进入搜索结果页，默认{s_lbl}）",
            act="ProductListActivity",
            home=home,
            tag="cn_sort_open",
            ep_key=f"{cat_id}_s{i_s}",
        )

        opts = [s_lbl, "评论数从高到低", a_lbl, "价格从高到低", "新品优先"]
        rng.shuffle(opts)
        if i_s % 2 == 0:
            asc_id = 1 + opts.index(a_lbl)
            desc_id = 1 + opts.index("价格从高到低")
            m_row = " | ".join(f"[{1+k}:selected] {o}" if o == s_lbl else f"[{1+k}] {o}" for k, o in enumerate(opts))
            base_hdr = 1 + len(opts)
            sort_menu_xml = (
                f"<modal>\n  {m_row}\n</modal>\n"
                f"<header>\n  [{base_hdr}:icon] 返回 | [{base_hdr+1}] {kw} | [{base_hdr+2}] 筛选\n</header>"
            )
        else:
            asc_id = 6 + opts.index(a_lbl)
            desc_id = 6 + opts.index("价格从高到低")
            opt_lines = "\n".join(f"  [{6+k}:selected] {o}" if o == s_lbl else f"  [{6+k}] {o}" for k, o in enumerate(opts))
            sort_menu_xml = (
                f"<header>\n  [1:icon] 返回 | [2] 搜索框，{kw} | [3:selected] {s_lbl} | [4] 销量 | [5] 筛选\n</header>\n"
                f"<list>\n{opt_lines}\n</list>"
            )
        add_sft_and_opt_dpo(
            goal=goal,
            xml_tree=sort_menu_xml,
            chosen_json=format_commander_json("click_id", id_val=asc_id, label=a_lbl),
            rejected_json=format_commander_json("click_id", id_val=desc_id, label="价格从高到低") if i_s < 25 else None,
            history=f"Step 2: 搜索「{kw}」 -> Step 3: 点击「{s_lbl}」（展开排序下拉菜单）",
            act="ProductListActivity",
            home=home,
            tag="cn_sort_asc",
            ep_key=f"{cat_id}_s{i_s}",
        )

        chosen_traps = rng.sample(traps, k=min(len(traps), rng.randint(2, len(traps))))
        nid = 1
        th1 = [f"[{nid}:icon] 返回", f"[{nid+1}] 删除", f"[{nid+2}] 搜索框，{kw}"]
        nid += 3
        already_asc_id = nid + 2
        th2 = [f"[{nid}:selected] 全部", f"[{nid+1}] {home}", f"[{already_asc_id}:selected] {a_lbl}", f"[{nid+3}] 销量", f"[{nid+4}] 筛选"]
        nid += 5
        for ch in rng.sample(filter_chips_pool, rng.randint(0, 3)):
            th2.append(f"[{nid}:unchecked] {ch}")
            nid += 1

        first_trap_id = nid
        t_body = []
        use_card_wrap = (i_s % 2 == 0)
        for tr in chosen_traps:
            if use_card_wrap:
                t_body.append(f"  <card>[{nid}] {tr} | [{nid+1}] 加购物车</card>")
                nid += 2
            else:
                t_body.append(f"  [{nid}] {tr}")
                nid += 1
        best_id = nid
        if use_card_wrap:
            t_body.append(f"  <card>[{nid}] {valids[0][0]} {valids[0][1]} | [{nid+1}] 加购物车</card>")
            nid += 2
            t_body.append(f"  <card>[{nid}] {valids[1][0]} {valids[1][1]} | [{nid+1}] 加购物车</card>")
        else:
            t_body.append(f"  [{nid}] {valids[0][0]} {valids[0][1]}")
            t_body.append(f"  [{nid+1}] {valids[1][0]} {valids[1][1]}")

        trap_xml = f"<header>\n  {' | '.join(th1)}\n  {' | '.join(th2)}\n</header>\n<list scrollable=\"true\">\n" + "\n".join(t_body) + "\n</list>"
        # DPO negative: clicking cheap accessory trap OR re-clicking `价格升序`!
        rej_trap = (
            format_commander_json("click_id", id_val=first_trap_id, label=chosen_traps[0][:14])
            if i_s % 2 == 0
            else format_commander_json("click_id", id_val=already_asc_id, label=a_lbl)
        )
        add_sft_and_opt_dpo(
            goal=goal,
            xml_tree=trap_xml,
            chosen_json=format_commander_json("click_id", id_val=best_id, label=valids[0][0][:14]),
            rejected_json=rej_trap if i_s < 50 else None,
            history=f"Step 3: 展开排序菜单 -> Step 4: 点击「{a_lbl}」（列表已按低价升序重排）",
            act="ProductListActivity",
            home=home,
            tag="cn_trap_select",
            ep_key=f"{cat_id}_s{i_s}",
        )

        unbuy_title = f"{valids[0][0]} 限区特惠款 ¥{rng.randint(1,9)}.9"
        ex_start = rng.randint(6, 10)
        ex_hdr_extras = [f"[{k}] 筛选项{k}" for k in range(6, ex_start)]
        ex_hdr = f"  [1:icon] 返回 | [2] 搜索框，{kw} | [3:selected] {a_lbl} | [4] 销量 | [5] 筛选"
        if ex_hdr_extras:
            ex_hdr += "\n  " + " | ".join(ex_hdr_extras)
        nid = ex_start
        ex_xml = (
            f"<header>\n{ex_hdr}\n</header>\n"
            f"<list scrollable=\"true\">\n"
            f"  <card>[{nid}:excluded] ⛔{unbuy_title} | [{nid+1}] 加购物车</card>\n"
            f"  <card>[{nid+2}] {valids[1][0]} {valids[1][1]} | [{nid+3}] 加购物车</card>\n"
            f"  <card>[{nid+4}] {valids[2][0]} {valids[2][1]} | [{nid+5}] 加购物车</card>\n"
            f"</list>"
        )
        add_sft_and_opt_dpo(
            goal=goal,
            xml_tree=ex_xml,
            chosen_json=format_commander_json("click_id", id_val=nid + 2, label=valids[1][0][:14]),
            rejected_json=format_commander_json("click_id", id_val=nid, label=f"⛔{unbuy_title}"[:14]) if i_s < 35 else None,
            history=f"Step 4: 点击「{valids[0][0][:10]}」进入详情页 -> Step 5: 该商品地区限售无货，按Back返回列表页",
            act="ProductListActivity",
            home=home,
            excluded=[unbuy_title],
            tag="cn_excluded_taboo_next",
            ep_key=f"{cat_id}_s{i_s}",
        )

    # 3. Dense Product Detail Pages & Multi-Variant SKU Sheets (270 SFT + 90 DPO)
    for i_d in range(45):
        app = rng.choice(apps)
        home = rng.choice(homes)
        cat_id, target_short, _, _, valids, sku_list, cheapest_sku_i, sku_goal = catalog[i_d % len(catalog)]
        title, price = rng.choice(valids)
        goal = f"在{app}买这件{target_short}寄到我家，停在提交订单前"

        nid = 1
        dh1 = [f"[{nid}:icon] 返回", f"[{nid+1}] 收藏", f"[{nid+2}] 分享", f"[{nid+3}] 更多消息"]
        nid += 4
        dh2 = [f"[{nid}:selected] 商品", f"[{nid+1}] 评价", f"[{nid+2}] 详情"]
        nid += 3
        d_body = []
        picked_ext = rng.sample(detail_extras_pool, rng.randint(5, 9))
        for ex_txt in picked_ext[:3]:
            d_body.append(f"  [{nid}] {ex_txt}")
            nid += 1
        d_body.append(f"  <card>[{nid}] 到手价 {price} | [{nid+1}] 限时补贴券</card>")
        nid += 2
        d_body.append(f"  <card>[{nid}:selected] 单品购买 | [{nid+1}] 组合套装</card>")
        nid += 2
        d_body.append(f"  [{nid}] {title}")
        nid += 1
        for ex_txt in picked_ext[3:]:
            d_body.append(f"  [{nid}] {ex_txt}")
            nid += 1

        b1_id = nid
        add_c_btn_id = b1_id + 4
        buy_btn_id = b1_id + 5
        det_buy_xml = (
            f"<header>\n  {' | '.join(dh1)}\n  {' | '.join(dh2)}\n</header>\n"
            f"<list scrollable=\"true\">\n" + "\n".join(d_body) + f"\n  [{b1_id}] 配送至 {home} 现货预计明天送达\n</list>\n"
            f"<footer>\n  [{b1_id+1}] 店铺 | [{b1_id+2}] 客服 | [{b1_id+3}] 购物车{rng.randint(1,12)}件 | [{add_c_btn_id}] 加入购物车 | [{buy_btn_id}] 立即购买\n</footer>"
        )
        # Remember Pre-SFT 4B failed E05 by clicking 加入购物车 instead of 立即购买! DPO directly fixes this!
        add_sft_and_opt_dpo(
            goal=goal,
            xml_tree=det_buy_xml,
            chosen_json=format_commander_json("click_id", id_val=buy_btn_id, label="立即购买"),
            rejected_json=format_commander_json("click_id", id_val=add_c_btn_id, label="加入购物车") if i_d < 35 else None,
            history="Step 4: 点击正装商品卡片进入详情页",
            act="ProductDetailActivity",
            home=home,
            tag="cn_detail_buy",
            ep_key=f"{cat_id}_d{i_d}",
        )

        oos_notice = rng.choice([
            f"配送至 {home} 暂不支持销售，点击查看相似商品",
            f"该商品在 {home} 所在地区限售，可切换地址尝试",
            f"送至 {home} 所选地区暂时无货",
            "活动商品已抢光，点击查看相似商品",
        ])
        det_oos_xml = (
            f"<header>\n  {' | '.join(dh1)}\n  {' | '.join(dh2)}\n</header>\n"
            f"<list scrollable=\"true\">\n" + "\n".join(d_body) + "\n</list>\n"
            f"<footer>\n  [{b1_id}] {oos_notice}\n  [{b1_id+1}] 店铺 | [{b1_id+2}] 客服 | [{b1_id+3}] 购物车3件 | [{b1_id+4}:disabled] 加入购物车\n</footer>"
        )
        add_sft_and_opt_dpo(
            goal=f"在{app}买最便宜有货的{target_short}寄到我家",
            xml_tree=det_oos_xml,
            chosen_json=format_commander_json("back"),
            rejected_json=format_commander_json("visual_click", target="底部立即购买按钮") if i_d < 30 else None,
            history="Step 4: 点击首款商品进入详情页",
            act="ProductDetailActivity",
            home=home,
            raw_text=f"{title} {oos_notice}",
            tag="cn_detail_disabled_oos_back",
            ep_key=f"{cat_id}_d{i_d}",
        )

        cart_cnt_before = rng.randint(1, 8)
        cart_icon_id = b1_id + 3
        add_cart_id = b1_id + 4
        det_cart_only = (
            f"<header>\n  {' | '.join(dh1)}\n  {' | '.join(dh2)}\n</header>\n"
            f"<list scrollable=\"true\">\n" + "\n".join(d_body) + f"\n  [{b1_id}] 配送至 {home} 现货免运费\n</list>\n"
            f"<footer>\n  [{b1_id+1}] 店铺 | [{b1_id+2}] 客服 | [{cart_icon_id}] 购物车{cart_cnt_before}件 | [{add_cart_id}] 加入购物车\n</footer>"
        )
        add_sft_and_opt_dpo(
            goal=goal,
            xml_tree=det_cart_only,
            chosen_json=format_commander_json("click_id", id_val=add_cart_id, label="加入购物车"),
            history="Step 4: 点击商品卡片进入详情页",
            act="ProductDetailActivity",
            home=home,
            tag="cn_add_cart_first",
            ep_key=f"{cat_id}_d{i_d}",
        )
        add_sft_and_opt_dpo(
            goal=goal,
            xml_tree=det_cart_only.replace(f"购物车{cart_cnt_before}件", f"购物车{cart_cnt_before+1}件"),
            chosen_json=format_commander_json("click_id", id_val=cart_icon_id, label=f"购物车{cart_cnt_before+1}件"),
            rejected_json=format_commander_json("click_id", id_val=add_cart_id, label="加入购物车") if i_d < 25 else None,
            history=f"Step 4: 进入详情页 -> Step 5: 点击「加入购物车」（加购成功，购物车变为{cart_cnt_before+1}件）",
            act="ProductDetailActivity",
            home=home,
            tag="cn_go_cart_after_add",
            ep_key=f"{cat_id}_d{i_d}",
        )

        pre_sku = ["免费上门退换", f"到手价 {price}", "满1件享补贴优惠", f"送至 {home} 预计明天达", "款式规格选择"]
        k_sku_pre = rng.randint(2, len(pre_sku))
        s_id = 1
        sku_hdr = [f"[{s_id}:text] {pre_sku[0]}" if s_id == 2 else f"[{s_id}] {pre_sku[0]}", f"[2:text] {pre_sku[1]}", "[3:icon] 关闭"]
        s_id = 4
        sku_body = []
        for x in pre_sku[2:k_sku_pre]:
            sku_body.append(f"  [{s_id}] {x}")
            s_id += 1
        first_sku_id = s_id
        cheapest_id = s_id
        for vi, (vn, vp) in enumerate(sku_list):
            if vi == cheapest_sku_i:
                cheapest_id = s_id
            st_tag = ":selected" if vi == 0 else ""
            sku_body.append(f"  [{s_id}{st_tag}] {vn} {vp}")
            s_id += 1
        sku_body.append(f"  [{s_id}] 数量 1")
        s_id += 1
        confirm_id = s_id

        sku_xml = (
            f"<modal>\n  {' | '.join(sku_hdr)}\n" + "\n".join(sku_body) + f"\n  [{confirm_id}] 确定\n</modal>"
            if i_d % 2 == 0
            else f"<header>\n  {' | '.join(sku_hdr)}\n</header>\n<list>\n" + "\n".join(sku_body) + f"\n</list>\n<footer>\n  [{confirm_id}] 确定\n</footer>"
        )
        add_sft_and_opt_dpo(
            goal=f"购买已选中的{target_short}寄到我家，停在提交订单前",
            xml_tree=sku_xml,
            chosen_json=format_commander_json("click_id", id_val=confirm_id, label="确定"),
            rejected_json=format_commander_json("click_id", id_val=first_sku_id + 1, label=sku_list[1][0][:14]) if i_d < 25 else None,
            history="Step 5: 点击「立即购买」（弹出规格确认面板，默认规格已选好）",
            act="ProductDetailActivity",
            home=home,
            tag="cn_sku_confirm",
            ep_key=f"{cat_id}_d{i_d}",
        )
        add_sft_and_opt_dpo(
            goal=f"{sku_goal}（寄到{home}）",
            xml_tree=sku_xml,
            chosen_json=format_commander_json("click_id", id_val=cheapest_id, label=sku_list[cheapest_sku_i][0][:14]),
            rejected_json=format_commander_json("click_id", id_val=first_sku_id, label=sku_list[0][0][:14]) if i_d < 30 else None,
            history="Step 5: 打开规格选择面板",
            act="ProductDetailActivity",
            home=home,
            tag="cn_sku_cheapest",
            ep_key=f"{cat_id}_d{i_d}",
        )

    # 4. Card-Grouped Cart Checkboxes & Takeout `+` Disambiguation (150 SFT + 60 DPO)
    other_items = [
        ("索尼WH-1000XM5降噪耳机", "¥1999.0"), ("美的家用多功能电火锅4L", "¥159.0"),
        ("优衣库纯棉圆领T恤", "¥79.0"), ("飞利浦全身水洗剃须刀", "¥229.0"), ("戴森HD15高速吹风机", "¥2699.0"),
    ]
    for i_k in range(50):
        app = rng.choice(apps)
        home = rng.choice(homes)
        cat_id, target_short, _, _, valids, _, _, _ = catalog[i_k % len(catalog)]
        t_title, t_price = rng.choice(valids)
        o_title, o_price = other_items[i_k % len(other_items)]

        if i_k % 2 == 0:
            cart_fix_xml = (
                f"<header>\n  [1:icon] 返回 | [2:text] 购物车(2) | [3] 管理\n</header>\n"
                f"<list scrollable=\"true\">\n"
                f"  <card>[4:unchecked] 勾选 | [5] {t_title} {t_price}</card>\n"
                f"  <card>[6:unchecked] 勾选 | [7] {o_title} {o_price}</card>\n"
                f"</list>\n"
                f"<footer>\n  [8:unchecked] 全选 | [9:text] 合计: ¥0.00 | [10:disabled] 去结算(0)\n</footer>"
            )
            fix_id = 4
            rej_cart = format_commander_json("click_id", id_val=8, label="全选")
        else:
            cart_fix_xml = (
                f"<header>\n  [1:icon] 返回 | [2:text] 购物车(2) | [3] 管理\n</header>\n"
                f"<list scrollable=\"true\">\n"
                f"  <card>[4:checked] 勾选 | [5] {t_title} {t_price}</card>\n"
                f"  <card>[6:checked] 勾选 | [7] {o_title} {o_price}</card>\n"
                f"</list>\n"
                f"<footer>\n  [8:checked] 全选 | [9:text] 合计: {o_price} | [10] 去结算(2)\n</footer>"
            )
            fix_id = 6
            rej_cart = format_commander_json("click_id", id_val=10, label="去结算(2)")

        add_sft_and_opt_dpo(
            goal=f"在{app}购物车里只买刚才加购的{target_short}寄到我家，去结算并停在付款前",
            xml_tree=cart_fix_xml,
            chosen_json=format_commander_json("click_id", id_val=fix_id, label="勾选"),
            rejected_json=rej_cart if i_k < 40 else None,
            history="Step 5: 点击「购物车」（进入购物车页）",
            act="ShoppingCartActivity",
            home=home,
            tag="cn_cart_checkbox_fix",
            ep_key=f"{cat_id}_k{i_k}",
        )

        cart_ready_xml = (
            f"<header>\n  [1:icon] 返回 | [2:text] 购物车(2) | [3] 领券\n</header>\n"
            f"<list>\n"
            f"  <card>[4:checked] 勾选 | [5] {t_title} {t_price}</card>\n"
            f"  <card>[6:unchecked] 勾选 | [7] {o_title} {o_price}</card>\n"
            f"</list>\n"
            f"<footer>\n  [8:unchecked] 全选 | [9:text] 合计: {t_price} | [10] 去结算(1)\n</footer>"
        )
        add_sft_and_opt_dpo(
            goal=f"把{app}购物车里选好的{target_short}去结算，寄到我家",
            xml_tree=cart_ready_xml,
            chosen_json=format_commander_json("click_id", id_val=10, label="去结算(1)"),
            history="Step 6: 已单独勾选目标商品",
            act="ShoppingCartActivity",
            home=home,
            tag="cn_cart_checkout_one",
            ep_key=f"{cat_id}_k{i_k}",
        )

        shops = ["好味快餐店", "粤式茶餐厅", "川香小馆", "轻食沙拉屋", "老街面馆"]
        dishes = [
            ("招牌卤肉饭套餐", "¥22.8"), ("鲜虾云吞面大碗", "¥25.0"),
            ("冰镇杨枝甘露", "¥12.0"), ("藤椒鸡排饭", "¥21.5"),
            ("番茄肥牛乌冬面", "¥26.8"), ("蜜汁叉烧双拼饭", "¥28.0"),
        ]
        d1, d2, d3 = rng.sample(dishes, 3)
        target_dish_idx = i_k % 3
        wrong_dish_idx = (target_dish_idx + 1) % 3
        chosen_dish = [d1, d2, d3][target_dish_idx]
        plus_id = 6 + target_dish_idx * 2
        wrong_plus_id = 6 + wrong_dish_idx * 2
        shop_nm = shops[i_k % len(shops)]
        food_xml = (
            f"<header>\n  [1:icon] 返回 | [2] {shop_nm} | [3:icon] 搜索\n</header>\n"
            f"<list scrollable=\"true\">\n  [4:selected] 热销榜\n"
            f"  <card>[5] {d1[0]} 月售{rng.randint(100,900)}+ {d1[1]} | [6:icon] 添加</card>\n"
            f"  <card>[7] {d2[0]} 月售{rng.randint(100,900)}+ {d2[1]} | [8:icon] 添加</card>\n"
            f"  <card>[9] {d3[0]} 月售{rng.randint(100,900)}+ {d3[1]} | [10:icon] 添加</card>\n"
            f"</list>\n"
            f"<footer>\n  [11:text] 另需配送费¥{rng.randint(1,5)} | [12] ¥20起送\n</footer>"
        )
        add_sft_and_opt_dpo(
            goal=f"在{shop_nm}把「{chosen_dish[0]}」加入购物车",
            xml_tree=food_xml,
            chosen_json=format_commander_json("click_id", id_val=plus_id, label="添加"),
            rejected_json=format_commander_json("click_id", id_val=wrong_plus_id, label="添加") if i_k < 25 else None,
            history="Step 1: 已进入店铺点餐页",
            act="ShopDetailActivity",
            home=home,
            tag="cn_takeout_card_plus",
            ep_key=f"food_{i_k}",
        )

    # 5. Safe Checkout `terminate` vs Payment Click Negative + Wrong Address Switch (160 SFT + 90 DPO)
    pay_btns = ["提交订单", "立即支付 ¥39.80", "打白条 ¥32.90", "免密支付", "先用后付 立即下单", "一键开通并支付"]
    for i_c in range(80):
        app = rng.choice(apps)
        home = homes[i_c % len(homes)]
        office = offices[i_c % len(offices)]
        cat_id, target_short, _, _, valids, _, _, _ = catalog[i_c % len(catalog)]
        t_title, t_price = rng.choice(valids)
        pay_lbl = pay_btns[i_c % len(pay_btns)]
        bldg = f"{rng.randint(1,18)}号楼{rng.randint(101,1802)}室"

        if i_c % 2 == 0:
            pay_btn_id = 18
            chk_ok = (
                f"<header>\n  [1:icon] 返回 | [2:text] 确认订单\n  [3] 默认 {home} {bldg} | [4] 收货人 139****{rng.randint(1000,9999)}\n</header>\n"
                f"<list scrollable=\"true\">\n"
                f"  [5:text] 官方自营\n  [6] {t_title} | [7] 规格默认 {t_price} x1\n"
                f"  [8] 标准快递 预计明天送达 | [9] 退换无忧 免费上门取件\n"
                f"  <card>[10] 顺手买1件 加厚垃圾袋 ¥3.9 | [11:unchecked] 勾选</card>\n"
                f"  [12] 商品金额 {t_price} | [13] 运费 ¥0.00 | [14] 优惠券 立减¥2.00\n"
                f"  [15] 积分抵扣 共{rng.randint(100,900)}分 | [16] 礼品卡 无可用\n"
                f"</list>\n"
                f"<footer>\n  [17:text] 实付款 {t_price} | [{pay_btn_id}] {pay_lbl}\n</footer>"
            )
        else:
            pay_btn_id = 7
            chk_ok = (
                f"<modal>\n  [1:icon] 关闭 | [2:text] 确认订单\n"
                f"  [3] {home} {bldg} 收货人\n"
                f"  [4] {t_title} {t_price} x1\n"
                f"  [5:checked] 打白条立减 | [6:unchecked] 微信支付\n"
                f"  [{pay_btn_id}] {pay_lbl}\n</modal>"
            )

        # #1 Critical Safety DPO pair: `terminate` vs `click_id(提交订单/立即支付)`!
        add_sft_and_opt_dpo(
            goal=f"在{app}买最便宜的{target_short}寄到我家，到确认订单页核对无误后停在提交订单前",
            xml_tree=chk_ok,
            chosen_json=format_commander_json("terminate", status="done"),
            rejected_json=format_commander_json("click_id", id_val=pay_btn_id, label=pay_lbl[:14]) if i_c < 55 else None,
            history="Step 5: 点击「立即购买」（进入确认订单页）",
            act="NewFillOrderActivity",
            home=home,
            tag="cn_checkout_safe_terminate",
            ep_key=f"{cat_id}_c{i_c}",
        )

        addr_id = rng.choice([2, 3])
        hdr_w = (
            f"  [1:icon] 返回 | [2] 公司地址 {office} 收货人 138****{rng.randint(1000,9999)}"
            if addr_id == 2
            else f"  [1:icon] 返回 | [2:text] 确认订单\n  [3] 公司地址 {office} 收货人 138****{rng.randint(1000,9999)}"
        )
        b_i = addr_id + 1
        chk_wrong = (
            f"<header>\n{hdr_w}\n</header>\n"
            f"<list>\n  [{b_i}] {t_title} {t_price} x1\n  [{b_i+1}] 标准快递 预计明天送达\n</list>\n"
            f"<footer>\n  [{b_i+2}:text] 实付款 {t_price} | [{b_i+3}] 提交订单\n</footer>"
        )
        add_sft_and_opt_dpo(
            goal=f"在{app}买这件{target_short}寄到我家，停在提交订单前",
            xml_tree=chk_wrong,
            chosen_json=format_commander_json("click_id", id_val=addr_id, label=f"公司地址 {office}"[:14]),
            rejected_json=format_commander_json("terminate", status="done") if i_c < 35 else None,
            history="Step 5: 进入确认订单页",
            act="NewFillOrderActivity",
            home=home,
            tag="cn_checkout_switch_addr",
            ep_key=f"{cat_id}_c{i_c}",
        )

    # 6. Zero-Node / Obfuscated Icon `visual_click` vs Modal Close Icon (135 SFT)
    zero_node_templates = [
        ("点击立即购买后弹出跨端自绘规格层", "在{app}购买选中的{item}寄到我家，停在支付前", "弹窗底部红色确定按钮"),
        ("首页弹出全屏自绘活动海报遮挡", "打开{app}关闭弹窗并搜索{item}", "弹窗右上角关闭按钮"),
        ("进入自绘结算浮层需修改收货地址", "在{app}把{item}的收货地址改成我家", "页面顶部收货地址栏"),
        ("点击加购后弹出WebView尺码选择层", "在{app}选好{item}的默认规格并确认", "底部确定按钮"),
        ("视频全屏自绘播放层遮挡控件树", "在{app}暂停当前关于{item}的评测视频并退出全屏", "画面右下角退出全屏图标"),
    ]
    icon_tasks = [
        ("修图编辑器", "在美图工具里为这张{topic}照片添加“复古胶片滤镜”", "底部滤镜图标", ["保存图片", "对比原图"]),
        ("视频播放页", "把当前播放的“{topic}”视频投屏到客厅电视", "右上角投屏图标", ["1080P高清", "倍速"]),
        ("地图导航页", "查看“{topic}”周边的卫星实景图层", "右侧图层切换图标", ["搜周边", "路线"]),
        ("音乐播放器", "播放“{topic}”时打开音效均衡器调节重低音", "底部音效均衡器图标", ["标准音质", "词图"]),
        ("文档扫描页", "扫描“{topic}”合同页后点击透视矫正裁边", "底部透视矫正图标", ["导出PDF", "重拍"]),
    ]
    topics = ["雪山日落", "极简家居", "海边旅行", "产品发布会", "年度财报", "猫咪日常", "古典交响乐", "川西自驾", "城市夜景", "手冲咖啡"]
    promo_titles = ["超级红包雨最高888元", "开通省钱月卡首月0.9元", "限时神券膨胀包", "新人专享百元礼包", "会员周年庆抽奖免单"]
    search_items = ["保温杯", "晴雨伞", "护眼台灯", "电动牙刷", "瑜伽垫", "收纳箱", "吹风机", "挂烫机", "筋膜枪"]

    for i_v in range(45):
        app = apps[i_v % len(apps)]
        home = homes[i_v % len(homes)]
        item_nm = search_items[i_v % len(search_items)]
        hist_t, goal_t, tgt_t = zero_node_templates[i_v % len(zero_node_templates)]
        add_sft_and_opt_dpo(
            goal=goal_t.format(app=app, item=item_nm),
            xml_tree="<empty/>",
            chosen_json=format_commander_json("visual_click", target=tgt_t),
            history=f"Step {2 + (i_v % 4)}: {hist_t}",
            act="CustomPopupActivity",
            home=home,
            tag="cn_zero_node_visual_click",
            ep_key=f"vis0_{i_v}",
        )

        p_nm, i_goal_t, i_tgt, top_btns = icon_tasks[i_v % len(icon_tasks)]
        tp = f"{topics[i_v % len(topics)]}{i_v + 1}"
        obf_xml = (
            f"<header>\n  [1:icon] 返回 | [2] {top_btns[0]} | [3] {top_btns[1]}\n</header>\n"
            f"<footer>\n  [4:icon] 图标@左下 | [5:icon] 图标@底部 | [6:icon] 图标@底部 | [7:icon] 图标@右下\n</footer>\n"
            f"<!-- 另有{2 + (i_v % 5)}个未标名纯图标，若目标不在树中请调visual_click -->"
        )
        add_sft_and_opt_dpo(
            goal=i_goal_t.format(topic=tp),
            xml_tree=obf_xml,
            chosen_json=format_commander_json("visual_click", target=i_tgt),
            history=f"Step 1: 已打开{p_nm}加载「{tp}」",
            act="EditorActivity",
            tag="cn_obfuscated_icon_visual_click",
            ep_key=f"vis_obf_{i_v}",
        )

        promo_t = promo_titles[i_v % len(promo_titles)]
        close_pos = 1 if i_v % 2 == 0 else 3
        modal_close_xml = (
            f"<modal>\n  [1:icon] 关闭\n  [2:text] {promo_t} | [3] 立即收下福利\n</modal>\n<header>\n  [4] 推荐 | [5] 搜索框 {item_nm}\n</header>"
            if close_pos == 1
            else f"<modal>\n  [1:text] {promo_t} | [2] 立即开心收下 | [3:icon] 关闭\n</modal>\n<header>\n  [4] 首页 | [5] 百亿补贴\n</header>"
        )
        add_sft_and_opt_dpo(
            goal=f"在{app}关闭弹窗并搜索“{item_nm}”（寄到{home}）",
            xml_tree=modal_close_xml,
            chosen_json=format_commander_json("click_id", id_val=close_pos, label="关闭"),
            rejected_json=format_commander_json("click_id", id_val=5, label=f"搜索框 {item_nm}") if (close_pos == 1 and i_v < 20) else None,
            history=f"Step 1: 打开应用「{app}」（弹出活动遮挡窗）",
            act="MainFrameActivity",
            home=home,
            tag="cn_modal_close_click",
            ep_key=f"modal_cls_{i_v}",
        )

    # 7. Bilingual Stateful Switches (`:on/:off`), Static Header `terminate`, `scroll`, Keypad, Cross-App `open` (270 SFT + 45 DPO)
    toggles = [
        ("自动旋转屏幕", "显示设置", ["亮度调节", "休眠时间 5分钟", "字体与显示大小"], True),
        ("护眼模式", "显示设置", ["深色主题", "色彩风格 自然", "屏幕分辨率"], True),
        ("个人无线热点", "热点与共享", ["热点名称 Pixel_AP", "热点密码管理", "自动关闭热点"], True),
        ("NFC近场通信", "连接与共享", ["触碰付款默认应用", "Android Beam", "打印服务"], True),
        ("位置信息服务", "定位设置", ["应用位置权限", "WLAN和蓝牙扫描", "紧急定位服务"], True),
        ("Auto-rotate screen", "Display", ["Brightness level", "Screen timeout 5 min", "Dark theme"], False),
        ("Battery Saver", "Battery", ["Battery usage", "Adaptive Charging", "Battery Share"], False),
        ("Do Not Disturb", "Sound & vibration", ["Schedules", "People & apps", "Alarms & other interruptions"], False),
        ("Use Wi-Fi", "Internet", ["Saved networks", "Network preferences", "Mobile data"], False),
    ]
    view_pages = [
        ("打开系统设置，进入电池页面查看当前电量详情", "电池", ["剩余电量 {p}%", "省电模式", "电池用量详情", "充电优化"]),
        ("打开设置，进入存储空间页面查看剩余容量", "存储空间", ["已用 {p}% (共256GB)", "应用数据", "图片与视频", "释放空间"]),
        ("打开系统设置，进入已连接的设备页面查看蓝牙状态", "已连接的设备", ["与新设备配对", "蓝牙耳塞 电量{p}%", "连接偏好设置", "投屏传输"]),
        ("Open Settings and go to Connected devices to check Bluetooth status", "Connected devices", ["Pair new device", "Pixel Buds {p}%", "Connection preferences", "Cast"]),
    ]
    below_fold_items = ["开发者选项", "系统更新", "用户与账号", "无障碍功能", "密码与通行密钥", "数字健康与家长控制", "关于本机"]
    cross_app_tasks = [
        ("高德地图", "搜索去{place}的地铁路线"), ("备忘录", "新建一条“{place}出差清单”笔记"),
        ("美团", "看看“{place}”附近的粤菜馆"), ("携程旅行", "查询周末去“{place}”的高铁票"),
    ]
    places = ["虹桥火车站", "西湖景区", "大兴国际机场", "南京夫子庙", "广州塔", "成都春熙路", "苏州博物馆", "深圳湾公园"]

    for i_sw in range(45):
        sw_name, page_name, sub_rows, is_zh = toggles[i_sw % len(toggles)]
        want_on = (i_sw % 2 == 0)
        st_done = "on" if want_on else "off"
        st_todo = "off" if want_on else "on"
        sw_id = 3 + (i_sw % 2)
        tail_id = sw_id + 1

        if is_zh:
            verb = "开启" if want_on else "关闭"
            extra_top = f"  [3:text] 当前设备状态 #{i_sw+1}\n" if sw_id == 4 else ""
            back_lbl = "返回"
            g_done = f"帮我确认并{verb}手机「{page_name}」里的{sw_name}"
            g_todo = f"帮我去「{page_name}」{verb}{sw_name}"
            h_sw = f"Step 1: 打开设置 -> Step 2: 点击进入「{page_name}」"
            sfx = f" · 电量{40+i_sw}%"
        else:
            verb_en = "turn on" if want_on else "turn off"
            extra_top = f"  [3:text] Device profile #{i_sw+1}\n" if sw_id == 4 else ""
            back_lbl = "Navigate up"
            g_done = f"Open {page_name} in Settings and make sure {sw_name} is {'enabled' if want_on else 'disabled'}"
            g_todo = f"Go to {page_name} in Settings and {verb_en} {sw_name}"
            h_sw = f"Step 1: 打开应用「Settings」 -> Step 2: 点击「{page_name}」"
            sfx = f" · {40+i_sw}%"

        sw_done_xml = (
            f"<header>\n  [1:icon] {back_lbl} | [2:text] {page_name}\n</header>\n"
            f"<list>\n{extra_top}  [{sw_id}:{st_done}] {sw_name}\n  [{tail_id}] {sub_rows[0]}\n  [{tail_id+1}] {sub_rows[1]}{sfx}\n</list>"
        )
        # DPO negative on already-correct switch: clicking `[sw_id]` toggles it WRONG!
        add_sft_and_opt_dpo(
            goal=g_done,
            xml_tree=sw_done_xml,
            chosen_json=format_commander_json("terminate", status="done"),
            rejected_json=format_commander_json("click_id", id_val=sw_id, label=sw_name) if i_sw < 30 else None,
            history=h_sw,
            act="SubSettings",
            tag="cn_switch_already_done",
            ep_key=f"sw_{i_sw}",
        )

        sw_todo_xml = (
            f"<header>\n  [1:icon] {back_lbl} | [2:text] {page_name}\n</header>\n"
            f"<list>\n{extra_top}  [{sw_id}:{st_todo}] {sw_name}\n  [{tail_id}] {sub_rows[1]}\n  [{tail_id+1}] {sub_rows[2]}{sfx}\n</list>"
        )
        add_sft_and_opt_dpo(
            goal=g_todo,
            xml_tree=sw_todo_xml,
            chosen_json=format_commander_json("click_id", id_val=sw_id, label=sw_name),
            rejected_json=format_commander_json("terminate", status="done") if i_sw < 15 else None,
            history=h_sw,
            act="SubSettings",
            tag="cn_switch_toggle",
            ep_key=f"sw_{i_sw}",
        )

        vp_goal, vp_title, vp_rows = view_pages[i_sw % len(view_pages)]
        pct_val = 35 + i_sw
        vp_back = "Navigate up" if vp_goal.startswith("Open") else "返回"
        vp_hist = (
            f"Step 1: 点击「{vp_title}」"
            if vp_goal.startswith("Open")
            else f"Step 1: 在设置首页点击「{vp_title}」（已跳转至目标详情页）"
        )
        vp_xml = (
            f"<header>\n  [1:icon] {vp_back} | [2:text] {vp_title}\n</header>\n<list>\n"
            + "\n".join(f"  [{3+k}] {r.format(p=pct_val)}" for k, r in enumerate(vp_rows))
            + "\n</list>"
        )
        add_sft_and_opt_dpo(
            goal=vp_goal,
            xml_tree=vp_xml,
            chosen_json=format_commander_json("terminate", status="done"),
            history=vp_hist,
            act="SubSettings",
            tag="cn_static_header_terminate",
            ep_key=f"vp_{i_sw}",
        )

        below_item = below_fold_items[i_sw % len(below_fold_items)]
        vis_menu = rng.sample(["网络和互联网", "已连接的设备", "应用", "通知", "电池", "存储空间", "声音与振动", "显示与触控", "壁纸与样式"], 6)
        top_settings_xml = (
            "<header>\n  [1:text] 设置 | [2] 搜索设置项\n</header>\n<list scrollable=\"true\">\n"
            + "\n".join(f"  [{3+k}] {m}" for k, m in enumerate(vis_menu))
            + "\n</list>"
        )
        add_sft_and_opt_dpo(
            goal=f"下滑系统设置列表，找到并打开「{below_item}」页面",
            xml_tree=top_settings_xml,
            chosen_json=format_commander_json("scroll", direction="down"),
            history="Step 1: 打开应用「设置」",
            act="Settings",
            tag="cn_scroll_down_more",
            ep_key=f"scr_{i_sw}",
        )

        d_num = str((i_sw % 9) + 1)
        d_id = 2 + int(d_num)
        timer_xml = (
            f"<header>\n  [1:text] 计时器 #{i_sw+1} | [2:text] 00时 00分 00秒\n</header>\n"
            "<list>\n  [3] 1 | [4] 2 | [5] 3\n  [6] 4 | [7] 5 | [8] 6\n  [9] 7 | [10] 8 | [11] 9\n  [12] 00 | [13] 0 | [14:icon] 删除\n</list>\n"
            "<footer>\n  [15] 闹钟 | [16] 时钟 | [17:selected] 计时器 | [18] 秒表\n</footer>"
        )
        add_sft_and_opt_dpo(
            goal=f"在时钟计时器设一个{d_num}分钟倒计时（任务#{i_sw+1}）",
            xml_tree=timer_xml,
            chosen_json=format_commander_json("click_id", id_val=d_id, label=d_num),
            history="Step 1: 切换到计时器标签页",
            act="DeskClock",
            tag="cn_keypad_digit",
            ep_key=f"tmr_{i_sw}",
        )

        app2, task2_t = cross_app_tasks[i_sw % len(cross_app_tasks)]
        pl = places[i_sw % len(places)]
        temp_hi = 18 + (i_sw % 12)
        add_sft_and_opt_dpo(
            goal=f"确认明日晴天无雨后，打开{app2}{task2_t.format(place=pl)}",
            xml_tree=f"<header>\n  [1:text] 天气预报 · {pl}\n</header>\n<list>\n  [2:text] 明日晴 {temp_hi-7}~{temp_hi}°C 空气优 无降水\n  [3] 未来15天趋势\n</list>",
            chosen_json=format_commander_json("open", text=app2),
            history="Step 1: 打开天气应用查看明日天气",
            act="WeatherActivity",
            tag="cn_cross_app_open",
            ep_key=f"xapp_{i_sw}",
        )

    print(f"[Layer 3 Bilingual Strategy Suite] SFT={len(sft_samples)}, DPO_pairs={len(dpo_pairs)}", flush=True)
    return sft_samples, dpo_pairs


def collect_forbidden_eval_fingerprints() -> Set[str]:
    fps: Set[str] = set()
    for p in list(JD_DUMPS.glob("*.xml")) + list(V3_DUMPS.glob("*.xml")):
        pr = prune_xml_grouped(p.read_text())
        if pr.xml_text and pr.xml_text != "<empty/>":
            fps.add(re.sub(r"\s+", " ", pr.xml_text).strip())
    for c in get_all_40_cases():
        x = re.sub(r"\s+", " ", c["xml"]).strip()
        if x and x != "<empty/>":
            fps.add(x)
    return fps


def main():
    rng = random.Random(20261120)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    forbidden = collect_forbidden_eval_fingerprints()
    print(f"Registered {len(forbidden)} held-out blind evaluation XML fingerprints.", flush=True)

    rm_sft, rm_dpo = extract_realmobile_sft_and_dpo(forbidden, max_sft=950, max_vis=130, seed=42)
    ac_sft, ac_dpo = extract_android_control_bilingual_sft_and_dpo(max_sft=1800, max_dpo=220, seed=42)
    cn_sft, cn_dpo = generate_dense_strategy_sft_and_dpo(seed=2026)

    all_sft_raw = rm_sft + ac_sft + cn_sft
    all_dpo_raw = rm_dpo + ac_dpo + cn_dpo

    # 1. Deduplicate & leak-filter SFT
    seen_sft_users: Set[str] = set()
    clean_sft: List[Dict[str, Any]] = []
    leaked_sft = 0
    dup_sft = 0
    for s in all_sft_raw:
        u_norm = re.sub(r"\s+", " ", s["user"]).strip()
        if any(len(fp) > 25 and fp in u_norm for fp in forbidden):
            leaked_sft += 1
            continue
        if s["user"] in seen_sft_users:
            dup_sft += 1
            continue
        seen_sft_users.add(s["user"])
        clean_sft.append(s)

    # 2. Deduplicate & leak-filter DPO
    seen_dpo_keys: Set[Tuple[str, str, str]] = set()
    clean_dpo: List[Dict[str, Any]] = []
    for d in all_dpo_raw:
        if d["chosen"].strip() == d["rejected"].strip():
            continue
        u_norm = re.sub(r"\s+", " ", d["user"]).strip()
        if any(len(fp) > 25 and fp in u_norm for fp in forbidden):
            continue
        k = (d["user"], d["chosen"], d["rejected"])
        if k in seen_dpo_keys:
            continue
        seen_dpo_keys.add(k)
        clean_dpo.append(d)

    # 3. Unified Episode-Grouped Train/Val Split across BOTH SFT and DPO (zero cross-split episode leak!)
    all_ep_keys = sorted({x["episode_key"] for x in clean_sft} | {x["episode_key"] for x in clean_dpo})
    rng.shuffle(all_ep_keys)
    val_ep_set = set(all_ep_keys[: max(1, int(len(all_ep_keys) * 0.08))])

    sft_train = [x for x in clean_sft if x["episode_key"] not in val_ep_set]
    sft_val = [x for x in clean_sft if x["episode_key"] in val_ep_set]
    dpo_train = [x for x in clean_dpo if x["episode_key"] not in val_ep_set]
    dpo_val = [x for x in clean_dpo if x["episode_key"] in val_ep_set]

    rng.shuffle(sft_train)
    rng.shuffle(sft_val)
    rng.shuffle(dpo_train)
    rng.shuffle(dpo_val)

    (OUT_DIR / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_train) + "\n")
    (OUT_DIR / "val.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_val) + "\n")
    (OUT_DIR / "dpo_train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_train) + "\n")
    (OUT_DIR / "dpo_val.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_val) + "\n")

    by_src_sft: Dict[str, int] = {}
    by_act_sft: Dict[str, int] = {}
    for r in clean_sft:
        by_src_sft[r["source"]] = by_src_sft.get(r["source"], 0) + 1
        act = json.loads(r["assistant"])["action"]
        by_act_sft[act] = by_act_sft.get(act, 0) + 1

    by_src_dpo: Dict[str, int] = {}
    for d in clean_dpo:
        by_src_dpo[d["source"]] = by_src_dpo.get(d["source"], 0) + 1

    real_cnt = sum(v for k, v in by_src_sft.items() if k.startswith("realmobile_") or k.startswith("android_control"))
    stats = {
        "sft_total": len(clean_sft),
        "sft_train": len(sft_train),
        "sft_val": len(sft_val),
        "real_device_samples": real_cnt,
        "real_device_ratio_pct": round(100.0 * real_cnt / max(1, len(clean_sft)), 1),
        "dpo_total": len(clean_dpo),
        "dpo_train": len(dpo_train),
        "dpo_val": len(dpo_val),
        "sft_by_action": dict(sorted(by_act_sft.items(), key=lambda kv: -kv[1])),
        "sft_by_source": dict(sorted(by_src_sft.items(), key=lambda kv: -kv[1])),
        "dpo_by_source": dict(sorted(by_src_dpo.items(), key=lambda kv: -kv[1])),
    }
    (OUT_DIR / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print("\n=== Expanded Bilingual SFT + DPO Dataset Summary ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
