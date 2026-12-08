#!/usr/bin/env python3
"""
PrunerV5 (Grouped Lightweight XML):
Card-Grouped & Modal-Aware Compact UI Structure Optimizer for On-Device Qwen3 Commander.

Key Properties:
1. Preserves parent-child card ownership (`<card>[31] 颐和园 | [33] 打车 | [34] 路线</card>`)
   so sibling buttons (`+`, `打车`, `加入购物车`, checkboxes) never get confused across adjacent items.
2. Isolates foreground dialogs / bottom sheets into `<modal>...</modal>` at the top of the prompt.
3. Encodes widget states concisely via `[id:state]` (`:input`, `:hint`, `:selected`, `:disabled`,
   `:checked`, `:unchecked`, `:on`, `:off`, `:icon`, `:text`, `:excluded`).
4. Compresses 200KB+ raw Android XML dumps into ~250-460 tokens with 1:1 parity on Android APK.
"""

from __future__ import annotations

import dataclasses
import re
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Sequence, Set, Tuple

BOUNDS_RE = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")
IMG_FILENAME_RE = re.compile(
    r"^(?:[0-9a-fA-F_\-]{6,}|img_\d+|pic_\d+|icon_\d+)\.(?:jpg|jpeg|png|webp|gif|bmp|svg)$",
    re.IGNORECASE,
)
PRICE_EXTRACT_RE = re.compile(
    r"(?:[¥￥]\s*\d+(?:\.\d{1,2})?\s*起?|(?<![A-Za-z0-9.\-])\d{1,6}(?:\.\d{1,2})?\s*元)"
)
SPEC_EXTRACT_RE = re.compile(
    r"(?<![A-Za-z0-9])\d+(?:\.\d+)?\s*(?:ml|mL|ML|L|g|kg|斤|两|瓶|罐|箱|盒|袋|支|片|抽|包|只|件|寸)(?![A-Za-z0-9])"
)
PROMO_FLUFF_RE = re.compile(
    r"^(?:\d+小时热度飙升|近\d+天\d+\+?人(?:加购|浏览|买过)|回头客\d+[万千+]?|粉丝\d+(?:\.\d+)?[万千+]?|\d+人观看|进入直播间.*)$"
)
PURE_SYM_RE = re.compile(r"^[\s|·•,，.。:：;；/\\\-—_~+*=<>《》【】()（）]+$")
ANALYTICS_EXPOSURE_RE = re.compile(
    r"^[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*(?:_exposure|_impression|_click_track|_pv_track|_spm_id)$",
    re.IGNORECASE,
)
DEV_ID_LABEL_RE = re.compile(r"^[A-Za-z0-9_@#.\-]+$")


def is_developer_id_label(s: str) -> bool:
    return bool(s and DEV_ID_LABEL_RE.fullmatch(s) and any(c in s for c in ("_", "@", "#")))

RID_ICON_RULES: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"(?:^|_)(?:close|dismiss|cancel|exit|cross|iv_del|clear|clean)(?:_|$)", re.I), "关闭"),
    (re.compile(r"(?:^|_)(?:back|nav_back|up|return|left_btn|iv_left|navigate_up)(?:_|$)", re.I), "返回"),
    (re.compile(r"(?:^|_)(?:search|query|find)(?:_|$)", re.I), "搜索"),
    (re.compile(r"(?:^|_)(?:cart|shopping_cart|shopcart)(?:_|$)", re.I), "购物车"),
    (re.compile(r"(?:^|_)(?:delete|trash|remove|del_btn)(?:_|$)", re.I), "删除"),
    (re.compile(r"(?:^|_)(?:add|plus|increase|inc|fab)(?:_|$)", re.I), "添加"),
    (re.compile(r"(?:^|_)(?:minus|sub|decrease|dec|reduce)(?:_|$)", re.I), "减少"),
    (re.compile(r"(?:^|_)(?:more|overflow|menu|option)(?:_|$)", re.I), "更多"),
    (re.compile(r"(?:^|_)(?:filter|sift)(?:_|$)", re.I), "筛选"),
    (re.compile(r"(?:^|_)(?:share)(?:_|$)", re.I), "分享"),
    (re.compile(r"(?:^|_)(?:setting|settings|config)(?:_|$)", re.I), "设置"),
]

HIGH_SIGNAL_STATIC_KWS = (
    "¥", "￥", "元", "地址", "收货", "实付", "合计", "总计", "小计", "运费", "免邮",
    "无货", "缺货", "抢光", "售罄", "限售", "不支持销售", "不支持配送", "已下架", "起送", "还差",
    "订单", "确认", "验证", "安全", "成功", "失败", "错误", "提示", "已选", "已连接", "蓝牙",
)

RUNTIME_MAX_ITEMS = 30


@dataclasses.dataclass
class RawXmlNode:
    pkg: str = ""
    cls: str = ""
    resource_id: str = ""
    text: str = ""
    content_desc: str = ""
    bounds: Optional[Tuple[int, int, int, int]] = None
    clickable: bool = False
    long_clickable: bool = False
    checkable: bool = False
    checked: bool = False
    editable: bool = False
    focused: bool = False
    selected: bool = False
    scrollable: bool = False
    is_hint: bool = False
    enabled: bool = True
    window_layer: int = 0
    children: List["RawXmlNode"] = dataclasses.field(default_factory=list)
    absorbed: bool = False


@dataclasses.dataclass
class GroupedUiElement:
    id: int = 0
    label: str = ""
    state: str = ""  # "", "input", "hint", "selected", "disabled", "checked", "unchecked", "on", "off", "icon", "text"
    bounds: Tuple[int, int, int, int] = (0, 0, 0, 0)
    vis_bounds: Tuple[int, int, int, int] = (0, 0, 0, 0)
    center: Tuple[int, int] = (0, 0)
    norm_x: int = 50
    norm_y: int = 50
    clickable: bool = False
    editable: bool = False
    checkable: bool = False
    checked: bool = False
    enabled: bool = True
    is_hint: bool = False
    is_unlabeled_icon: bool = False
    in_modal: bool = False
    card_group: int = 0
    cls: str = ""
    resource_id: str = ""

    def format_token(self, is_excluded: bool = False) -> str:
        st = "excluded" if is_excluded else self.state
        id_part = f"[{self.id}:{st}]" if st else f"[{self.id}]"
        prefix = "⛔" if is_excluded else ""
        return f"{id_part} {prefix}{self.label}".rstrip()


def is_wide_primary_control(x: GroupedUiElement, screen_w: int, screen_h: int) -> bool:
    if not x.clickable or not x.enabled or x.is_unlabeled_icon or x.state == "text":
        return False
    if not x.label or len(x.label) > 12 or "," in x.label or "¥" in x.label or "￥" in x.label:
        return False
    safe_w = max(1, screen_w)
    safe_h = max(1, screen_h)
    bw = x.bounds[2] - x.bounds[0]
    bh = x.bounds[3] - x.bounds[1]
    return (bw * 100 >= safe_w * 42) and (safe_h * 3 <= bh * 100 <= safe_h * 9) and (34 <= x.norm_x <= 66)


def is_solo_centered_cta(
    x: GroupedUiElement,
    body_items: Sequence[GroupedUiElement],
    screen_w: int,
    screen_h: int,
) -> bool:
    if not x.clickable or not x.enabled or x.is_unlabeled_icon or x.state == "text":
        return False
    if not x.label or len(x.label) > 12 or "," in x.label or "¥" in x.label or "￥" in x.label:
        return False
    safe_w = max(1, screen_w)
    safe_h = max(1, screen_h)
    bw = x.bounds[2] - x.bounds[0]
    bh = x.bounds[3] - x.bounds[1]
    if bw * 100 < safe_w * 20 or not (safe_h * 3 <= bh * 100 <= safe_h * 9) or not (34 <= x.norm_x <= 66):
        return False
    return sum(1 for o in body_items if abs(o.norm_y - x.norm_y) <= 2) == 1


def is_major_content_block(x: GroupedUiElement, screen_w: int, screen_h: int) -> bool:
    if not x.clickable or not x.enabled or x.is_unlabeled_icon or x.state == "text":
        return False
    safe_w = max(1, screen_w)
    safe_h = max(1, screen_h)
    bw = x.bounds[2] - x.bounds[0]
    bh = x.bounds[3] - x.bounds[1]
    return (bw * 100 >= safe_w * 65) and (bh * 100 >= safe_h * 4)


def _canonical_sort(items: Sequence[GroupedUiElement]) -> List[GroupedUiElement]:
    if len(items) <= 1:
        return list(items)
    group_min_pos: Dict[int, Tuple[int, int]] = {}
    for x in items:
        if x.card_group != 0:
            pos = (x.norm_y // 3, x.norm_x)
            if x.card_group not in group_min_pos or pos < group_min_pos[x.card_group]:
                group_min_pos[x.card_group] = pos

    def _key(x: GroupedUiElement):
        modal_rank = 0 if x.in_modal else 1
        if x.card_group in group_min_pos:
            gy, gx = group_min_pos[x.card_group]
            return (modal_rank, gy, gx, x.card_group, x.norm_y // 2, x.norm_x)
        return (modal_rank, x.norm_y // 3, x.norm_x, 0, x.norm_y // 2, x.norm_x)

    return sorted(items, key=_key)


def slim_runtime_items(
    items: Sequence[GroupedUiElement],
    default_max: int = 60,
    screen_w: int = 960,
    screen_h: int = 2142,
) -> Tuple[List[GroupedUiElement], int]:
    """Unified pure-geometry runtime item budget (1:1 with `PrunerV3.slimRuntimeItems`)."""
    budget = max(1, min(default_max, RUNTIME_MAX_ITEMS))
    if not items:
        return [], budget

    sw = max(1, screen_w)
    sh = max(1, screen_h)
    ordered = _canonical_sort(items)
    if len(ordered) <= budget:
        return ordered, budget

    def _is_input(x: GroupedUiElement) -> bool:
        return x.editable or x.is_hint or x.state in ("input", "hint")

    def _is_active(x: GroupedUiElement) -> bool:
        return x.state in ("selected", "checked", "on")

    zone_m: List[Tuple[int, GroupedUiElement]] = []
    zone_h: List[Tuple[int, GroupedUiElement]] = []
    zone_b: List[Tuple[int, GroupedUiElement]] = []
    zone_f: List[Tuple[int, GroupedUiElement]] = []
    for idx, x in enumerate(ordered):
        if x.in_modal:
            zone_m.append((idx, x))
        elif x.norm_y <= 22:
            zone_h.append((idx, x))
        elif x.norm_y <= 85:
            zone_b.append((idx, x))
        else:
            zone_f.append((idx, x))

    body_raw_items = [x for _, x in zone_b]

    q_m = min(len(zone_m), budget)
    rem = budget - q_m
    q_f = min(len(zone_f), rem, min(6, budget // 4))
    q_h = min(len(zone_h), rem - q_f, min(14, budget // 2))
    q_b = min(len(zone_b), rem - q_f - q_h)

    surplus = budget - (q_m + q_f + q_h + q_b)
    if surplus > 0:
        add_b = min(surplus, len(zone_b) - q_b)
        q_b += add_b
        surplus -= add_b
    if surplus > 0:
        add_h = min(surplus, len(zone_h) - q_h)
        q_h += add_h
        surplus -= add_h
    if surplus > 0:
        add_f = min(surplus, len(zone_f) - q_f)
        q_f += add_f
        surplus -= add_f

    def _tier_m(x: GroupedUiElement) -> int:
        if _is_input(x):
            return 0
        if is_wide_primary_control(x, sw, sh):
            return 1
        if x.clickable and x.enabled and not x.is_unlabeled_icon and x.state != "text":
            return 2
        if not x.is_unlabeled_icon:
            return 3
        return 4

    def _tier_h(x: GroupedUiElement) -> int:
        if _is_input(x):
            return 0
        if not x.is_unlabeled_icon and (
            _is_active(x)
            or (x.clickable and x.enabled and x.state not in ("text", "unchecked", "off"))
        ):
            return 1
        if not x.is_unlabeled_icon and x.state in ("unchecked", "off", "disabled"):
            return 2
        if not x.is_unlabeled_icon:
            return 3
        return 4

    def _tier_b(x: GroupedUiElement) -> int:
        if _is_input(x):
            return 0
        if is_wide_primary_control(x, sw, sh) or is_solo_centered_cta(x, body_raw_items, sw, sh):
            return 1
        if not x.is_unlabeled_icon and (_is_active(x) or is_major_content_block(x, sw, sh)):
            return 2
        if x.clickable and x.enabled and not x.is_unlabeled_icon and x.state != "text":
            return 3
        if not x.is_unlabeled_icon:
            return 4
        return 5

    def _tier_f(x: GroupedUiElement) -> int:
        if _is_input(x):
            return 0
        if not x.is_unlabeled_icon and (is_wide_primary_control(x, sw, sh) or _is_active(x)):
            return 1
        if not x.is_unlabeled_icon and x.state != "text":
            return 2
        if not x.is_unlabeled_icon:
            return 3
        return 4

    picked: List[Tuple[int, GroupedUiElement]] = []
    picked.extend(sorted(zone_m, key=lambda p: (_tier_m(p[1]), p[0]))[:q_m])
    picked.extend(sorted(zone_h, key=lambda p: (_tier_h(p[1]), p[0]))[:q_h])
    picked.extend(sorted(zone_b, key=lambda p: (_tier_b(p[1]), p[0]))[:q_b])
    picked.extend(sorted(zone_f, key=lambda p: (_tier_f(p[1]), -p[0]))[:q_f])

    picked.sort(key=lambda p: p[0])
    kept = [x for _, x in picked]
    return _canonical_sort(kept), budget


@dataclasses.dataclass
class GroupedPrunedScreen:
    xml_text: str
    raw_text: str
    elements: Dict[int, GroupedUiElement]
    has_active_input: bool
    has_scrollable: bool
    has_modal: bool
    unlabeled_icon_count: int
    screen_w: int
    screen_h: int


def clean_str(s: Optional[str]) -> str:
    if not s:
        return ""
    s = (
        s.replace("\u200b", "")
        .replace("\ufeff", "")
        .replace("\u200c", "")
        .replace("\u200d", "")
        .replace("\xa0", " ")
        .replace("|", " ")
    )
    s = re.sub(r"[\x00-\x1f\x7f\ue000-\uf8ff\U000f0000-\U0010ffff]", "", s)
    # Collapse kerning-spaced / comma-grouped prices like "¥ 1 0 5" -> "¥105", "¥ 1,299.00" -> "¥1299.00"
    s = re.sub(
        r"([¥￥])\s*((?:\d[\s,]*)+(?:\.\s*\d{1,2})?)",
        lambda m: m.group(1) + re.sub(r"[\s,]", "", m.group(2)),
        s,
    )
    s = re.sub(r",,+", ",", s)
    s = re.sub(r"\s+", " ", s).strip(" ,")
    if not s or IMG_FILENAME_RE.match(s) or PURE_SYM_RE.match(s) or ANALYTICS_EXPOSURE_RE.match(s):
        return ""
    return s


def parse_bounds(b: str) -> Optional[Tuple[int, int, int, int]]:
    m = BOUNDS_RE.match((b or "").strip())
    if not m:
        return None
    x1, y1, x2, y2 = map(int, m.groups())
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def clip_to_screen(
    b: Optional[Tuple[int, int, int, int]], screen_w: int, screen_h: int
) -> Optional[Tuple[int, int, int, int]]:
    if b is None:
        return None
    vx1 = max(0, b[0])
    vy1 = max(0, b[1])
    vx2 = min(screen_w, b[2])
    vy2 = min(screen_h, b[3])
    if (vx2 - vx1) < 10 or (vy2 - vy1) < 10:
        return None
    return (vx1, vy1, vx2, vy2)


def box_area(b: Tuple[int, int, int, int]) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def box_contains(outer: Tuple[int, int, int, int], inner: Tuple[int, int, int, int], pad: int = 8) -> bool:
    return (
        inner[0] >= outer[0] - pad
        and inner[1] >= outer[1] - pad
        and inner[2] <= outer[2] + pad
        and inner[3] <= outer[3] + pad
    )


def _node_own_label(n: RawXmlNode) -> str:
    t = clean_str(n.text)
    d = clean_str(n.content_desc)
    if d and t and d != t:
        if t in d:
            return d
        if d in t:
            return t
        if len(d) + len(t) <= 42:
            return f"{d} {t}"
        return d if len(d) >= len(t) else t
    return d or t


def _is_editable(n: RawXmlNode) -> bool:
    cls = n.cls or ""
    if n.editable or "EditText" in cls or "AutoCompleteTextView" in cls:
        return True
    desc_txt = f"{n.content_desc} {n.text}"
    if n.focused and n.clickable and ("搜索" in desc_txt or "输入" in desc_txt):
        return True
    return False


def _is_checkable(n: RawXmlNode) -> bool:
    cls = n.cls or ""
    return n.checkable or any(
        k in cls for k in ("CheckBox", "Switch", "ToggleButton", "RadioButton", "CompoundButton")
    )


def _is_switch(n: RawXmlNode) -> bool:
    cls = n.cls or ""
    return "Switch" in cls or "ToggleButton" in cls


def _is_interactive_or_disabled_btn(n: RawXmlNode) -> bool:
    if n.clickable or _is_editable(n) or _is_checkable(n):
        return True
    if not n.enabled and ("Button" in (n.cls or "") or any(k in _node_own_label(n) for k in ("购买", "购物车", "结算", "确定", "提交"))):
        return True
    return False


def compact_rich_label(parts: Sequence[str], max_len: int = 48) -> str:
    uniq: List[str] = []
    prices: List[str] = []
    for raw_p in parts:
        p = clean_str(raw_p)
        if not p:
            continue
        if PROMO_FLUFF_RE.match(p) and len(uniq) >= 1:
            continue
        if p in ("人民币", "人民币 ¥"):
            continue
        if p in ("¥", "￥") and not prices:
            uniq.append(p)
            continue
        if uniq and uniq[-1] in ("¥", "￥") and re.match(r"^\d+(?:\.\d{1,2})?$", p):
            merged_price = f"¥{p}"
            uniq[-1] = merged_price
            prices.append(merged_price)
            continue
        for pm in PRICE_EXTRACT_RE.findall(p):
            pm_clean = pm.replace(" ", "")
            if pm_clean not in prices:
                prices.append(pm_clean)
        if any(p == ex or (len(p) >= 2 and p in ex) for ex in uniq):
            continue
        uniq.append(p)

    full = " ".join(uniq).strip()
    full = re.sub(r"([¥￥])\s+(\d)", r"\1\2", full)
    if len(full) <= max_len:
        return full

    head_budget = max_len - 14
    head = full[:head_budget].rstrip(" ,，")
    tail = full[head_budget:]
    keep_rec: List[str] = []
    for spec_m in SPEC_EXTRACT_RE.findall(tail):
        if spec_m not in head and spec_m not in keep_rec:
            keep_rec.append(spec_m)
            break
    for pr in prices:
        if pr not in head and pr not in keep_rec:
            keep_rec.append(pr)
            break
    if keep_rec:
        return f"{head}.. {' '.join(keep_rec)}"
    return full[: max_len - 2].rstrip() + ".."


def infer_icon_label(n: RawXmlNode, norm_x: int, norm_y: int) -> Tuple[str, bool]:
    rid_tail = (n.resource_id or "").split("/")[-1]
    if rid_tail:
        for pat, tag_lbl in RID_ICON_RULES:
            if pat.search(rid_tail):
                return tag_lbl, False

    cls_short = (n.cls or "").split(".")[-1]
    if "SeekBar" in cls_short or "Slider" in cls_short:
        return "滑块", False

    if norm_y <= 18:
        pos = "左上" if norm_x <= 28 else ("右上" if norm_x >= 72 else "顶部")
    elif norm_y >= 86:
        pos = "左下" if norm_x <= 28 else ("右下" if norm_x >= 72 else "底部")
    else:
        pos = "右侧" if norm_x >= 75 else ("左侧" if norm_x <= 25 else "中部")
    return f"图标@{pos}", True


def _detect_modal_subtree_ids(root: RawXmlNode, screen_w: int, screen_h: int) -> Set[int]:
    """Detects foreground dialog / bottom-sheet subtrees sitting above main content."""
    modal_ids: Set[int] = set()
    screen_area = max(1, screen_w * screen_h)
    top_children = root.children
    if len(top_children) >= 2:
        # Multi-window hierarchy (e.g., AndroidControl forest or multi-root XML):
        # if later window covers 10%..88% of screen while an earlier window is full-screen
        has_bg_full = False
        for ch in top_children:
            if ch.pkg == "com.android.systemui":
                continue
            vb = clip_to_screen(ch.bounds, screen_w, screen_h)
            if not vb:
                continue
            ratio = box_area(vb) / screen_area
            if ratio >= 0.75 and not has_bg_full:
                has_bg_full = True
            elif has_bg_full and 0.03 <= ratio <= 0.84:
                modal_ids.add(id(ch))

    def scan_dialog(n: RawXmlNode, d: int = 0):
        if d > 8:
            return
        rid_low = (n.resource_id or "").lower()
        cls_low = (n.cls or "").lower()
        vb = clip_to_screen(n.bounds, screen_w, screen_h)
        if vb is not None:
            ratio = box_area(vb) / screen_area
            spans_full_height = vb[1] <= int(screen_h * 0.08) and vb[3] >= int(screen_h * 0.88)
            if not spans_full_height and 0.04 <= ratio <= 0.80 and (
                any(k in rid_low for k in ("dialog", "popup", "bottom_sheet", "modal", "sku_panel", "alert"))
                or any(k in cls_low for k in ("dialog", "bottomsheet", "popupwindow"))
            ):
                modal_ids.add(id(n))
                return
        for c in n.children:
            scan_dialog(c, d + 1)

    scan_dialog(root, 0)
    return modal_ids


def prune_tree_grouped_xml(
    root: Optional[RawXmlNode],
    screen_w: int = 960,
    screen_h: int = 2142,
    max_items: int = 60,
    max_label_len: int = 48,
    excluded_NormKeys: Optional[Set[str]] = None,
    runtime_slim: bool = False,
) -> GroupedPrunedScreen:
    if root is None:
        return GroupedPrunedScreen("<empty/>", "", {}, False, False, False, 0, screen_w, screen_h)

    if root.bounds:
        rw, rh = root.bounds[2] - root.bounds[0], root.bounds[3] - root.bounds[1]
        if 320 <= rw <= 3000 and 480 <= rh <= 4000:
            screen_w, screen_h = max(screen_w, rw), max(screen_h, rh)
    for ch in root.children[:4]:
        if ch.bounds:
            cw, ch_h = ch.bounds[2] - ch.bounds[0], ch.bounds[3] - ch.bounds[1]
            if 320 <= cw <= 3000 and 480 <= ch_h <= 4000 and ch.pkg != "com.android.systemui":
                screen_w, screen_h = max(screen_w, cw), max(screen_h, ch_h)

    def _has_fg(n: RawXmlNode, d: int = 0) -> bool:
        if d > 30:
            return False
        low_p = (n.pkg or "").lower()
        if n.pkg and "systemui" not in low_p and n.pkg != "com.aiphone.agent" and "inputmethod" not in low_p:
            return True
        return any(_has_fg(c, d + 1) for c in n.children)

    filter_sys = _has_fg(root)
    modal_roots = _detect_modal_subtree_ids(root, screen_w, screen_h)
    raw_text_parts: List[str] = []
    has_active_input = False
    has_scrollable = False
    screen_area = max(1, screen_w * screen_h)

    def _skip_pkg(pkg: str) -> bool:
        if not pkg:
            return False
        low = pkg.lower()
        if pkg == "com.aiphone.agent" or "inputmethod" in low or ".ime" in low or "subscreenui" in low:
            return True
        if filter_sys and "systemui" in low:
            return True
        return False

    def _count_interactive_desc(n: RawXmlNode, depth: int = 0) -> int:
        if depth > 14:
            return 0
        cnt = 0
        for c in n.children:
            if _skip_pkg(c.pkg):
                continue
            vb = clip_to_screen(c.bounds, screen_w, screen_h)
            if vb is not None and _is_interactive_or_disabled_btn(c):
                cnt += 1
            cnt += _count_interactive_desc(c, depth + 1)
            if cnt >= 3:
                return cnt
        return cnt

    def _collect_static_frags(n: RawXmlNode, out: List[str], depth: int = 0):
        if depth > 12 or len(out) >= 16:
            return
        for c in n.children:
            if _skip_pkg(c.pkg):
                continue
            vb = clip_to_screen(c.bounds, screen_w, screen_h)
            if vb is not None and _is_interactive_or_disabled_btn(c):
                continue
            lbl = _node_own_label(c)
            if lbl:
                out.append(lbl)
                c.absorbed = True
            _collect_static_frags(c, out, depth + 1)

    DROPDOWN_EXCLUDE_BTNS = ("搜索", "返回", "关闭", "取消", "更多", "分享", "筛选", "删除")

    def _has_dropdown_chevron(n: RawXmlNode, vb: Tuple[int, int, int, int], ny: int, inter_desc: int) -> bool:
        vw, vh = vb[2] - vb[0], vb[3] - vb[1]
        if ny > 28 or inter_desc > 0 or vw > int(screen_w * 0.42) or vh > int(screen_h * 0.075):
            return False
        if "Spinner" in (n.cls or ""):
            return True
        txt_boxes: List[Tuple[str, Tuple[int, int, int, int]]] = []
        icon_boxes: List[Tuple[int, int, int, int]] = []

        def _scan(sub: RawXmlNode, d: int = 0):
            if d > 5 or _skip_pkg(sub.pkg):
                return
            svb = clip_to_screen(sub.bounds, screen_w, screen_h)
            lbl = _node_own_label(sub)
            if svb is not None:
                if lbl:
                    txt_boxes.append((lbl, svb))
                elif "ImageView" in (sub.cls or "") or "Icon" in (sub.cls or ""):
                    iw, ih = svb[2] - svb[0], svb[3] - svb[1]
                    if 6 <= iw <= int(screen_w * 0.065) and 6 <= ih <= int(screen_h * 0.035):
                        icon_boxes.append(svb)
            for c in sub.children:
                _scan(c, d + 1)

        _scan(n, 0)
        if len(txt_boxes) != 1 or len(icon_boxes) != 1:
            return False
        t_lbl, tb = txt_boxes[0]
        if len(t_lbl) > 12 or t_lbl in DROPDOWN_EXCLUDE_BTNS:
            return False
        ib = icon_boxes[0]
        icy = (ib[1] + ib[3]) // 2
        return ib[0] >= tb[2] - 8 and ib[2] <= vb[2] + 4 and (tb[1] - 12) <= icy <= (tb[3] + 12)

    candidates: List[GroupedUiElement] = []

    SEARCH_UTILITY_BTNS = ("扫一扫", "扫啊扫", "扫码", "拍照购", "拍照", "相机", "识图", "语音", "返回", "关闭", "取消", "删除", "筛选")
    OVERLAY_HINTS = ("dialog", "popup", "dropdown", "suggest", "auto_complete", "bottom_sheet", "modal", "sku_panel", "alert", "filter")

    def _count_interactive_self_or_desc(n: RawXmlNode, cap: int = 4) -> int:
        total = 1 if (not _skip_pkg(n.pkg) and clip_to_screen(n.bounds, screen_w, screen_h) is not None and _is_interactive_or_disabled_btn(n)) else 0
        if total >= cap:
            return total

        def _rec(cur: RawXmlNode, d: int = 0):
            nonlocal total
            if d > 14 or total >= cap:
                return
            for c in cur.children:
                if _skip_pkg(c.pkg):
                    continue
                if clip_to_screen(c.bounds, screen_w, screen_h) is not None and _is_interactive_or_disabled_btn(c):
                    total += 1
                    if total >= cap:
                        return
                _rec(c, d + 1)

        _rec(n, 0)
        return total

    def _is_scroll_surface(n: RawXmlNode, vb: Tuple[int, int, int, int]) -> bool:
        def _scroll_cls(x: RawXmlNode) -> bool:
            return x.scrollable or any(k in (x.cls or "") for k in ("RecyclerView", "ListView", "ScrollView", "GridView"))

        if _scroll_cls(n):
            return True
        v_area = max(1, box_area(vb))
        for ch in n.children:
            cvb = clip_to_screen(ch.bounds, screen_w, screen_h)
            if cvb is None:
                continue
            if box_area(cvb) * 100 >= v_area * 70 and (_scroll_cls(ch) or any(_scroll_cls( sub ) for sub in ch.children)):
                return True
        return False

    def _box_intersect_area(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> int:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        return (ix2 - ix1) * (iy2 - iy1) if (ix2 > ix1 and iy2 > iy1) else 0

    def _sibling_occluder_box(parent_is_hier: bool, later: RawXmlNode) -> Optional[Tuple[int, int, int, int]]:
        if _skip_pkg(later.pkg):
            return None
        vb = clip_to_screen(later.bounds, screen_w, screen_h)
        if vb is None:
            return None
        inter = _count_interactive_self_or_desc(later, cap=4)
        if inter == 0:
            return None
        if parent_is_hier:
            return (0, 0, screen_w, screen_h) if (id(later) in modal_roots) else vb
        vw, vh = vb[2] - vb[0], vb[3] - vb[1]
        v_area = box_area(vb)
        if vw * 100 < screen_w * 48 or vh * 100 < screen_h * 8 or v_area * 100 < screen_area * 6:
            return None
        if id(later) in modal_roots:
            return vb
        rid_cls_low = f"{later.resource_id or ''} {later.cls or ''}".lower()
        if inter >= 2 and any(k in rid_cls_low for k in OVERLAY_HINTS):
            return vb
        if inter >= 3 and _is_scroll_surface(later, vb):
            return vb
        return None

    def _is_occluded(cx: int, cy: int, occluders: Sequence[Tuple[int, int, int, int]]) -> bool:
        return any((o[0] + 2) <= cx <= (o[2] - 2) and (o[1] + 2) <= cy <= (o[3] - 2) for o in occluders)

    def walk(
        n: RawXmlNode,
        depth: int = 0,
        parent_row_label: str = "",
        cur_card_group: int = 0,
        in_modal: bool = False,
        in_search_bar: bool = False,
        occluders: Sequence[Tuple[int, int, int, int]] = (),
    ):
        nonlocal has_active_input, has_scrollable
        if depth > 30 or _skip_pkg(n.pkg):
            return

        now_modal = in_modal or (id(n) in modal_roots)
        if n.scrollable or any(k in (n.cls or "") for k in ("RecyclerView", "ListView", "ScrollView", "GridView")):
            has_scrollable = True

        own_lbl = _node_own_label(n)
        if own_lbl and not n.is_hint:
            raw_text_parts.append(own_lbl)

        vb = clip_to_screen(n.bounds, screen_w, screen_h)
        next_card_group = cur_card_group
        if vb is not None and cur_card_group == 0 and len(n.children) >= 2:
            vw, vh = vb[2] - vb[0], vb[3] - vb[1]
            ny_top = vb[1] * 100 // max(1, screen_h)
            # Identify card / list-item containers (width >= 36% screen, height 4%..36% screen, in content zone)
            if vw >= int(screen_w * 0.36) and int(screen_h * 0.035) <= vh <= int(screen_h * 0.36) and 18 <= ny_top <= 86:
                if _count_interactive_desc(n) >= 2:
                    next_card_group = id(n)

        editable = _is_editable(n)
        checkable = _is_checkable(n)
        is_sw = _is_switch(n)
        interactive = _is_interactive_or_disabled_btn(n)
        next_parent_label = parent_row_label
        now_search_bar = in_search_bar

        if vb is not None:
            cx = (vb[0] + vb[2]) // 2
            cy = (vb[1] + vb[3]) // 2
            nx = min(99, max(0, round(cx * 100 / max(1, screen_w))))
            ny = min(99, max(0, round(cy * 100 / max(1, screen_h))))
            vw = vb[2] - vb[0]
            if (
                not interactive
                and ny <= 22
                and vw >= int(screen_w * 0.40)
                and (
                    own_lbl in ("搜索栏", "搜索框", "搜索条")
                    or any(k in (n.resource_id or "").lower() for k in ("home_search", "search_bar", "search_box"))
                )
                and _count_interactive_desc(n) >= 1
            ):
                now_search_bar = True
                n.absorbed = True
            is_narrow_counter = bool(re.match(r"^\d+$", own_lbl)) and vw < screen_w // 3
            if editable and n.enabled and not is_narrow_counter and n.focused:
                has_active_input = True

            if (
                not interactive
                and not parent_row_label
                and 2 <= len(n.children) <= 6
                and (vb[3] - vb[1]) <= int(screen_h * 0.20)
            ):
                row_frags = [
                    cl for ch in n.children
                    if not _is_interactive_or_disabled_btn(ch) and (cl := _node_own_label(ch))
                ]
                if row_frags:
                    row_lbl = compact_rich_label(row_frags, max_len=28)
                    if not is_developer_id_label(row_lbl):
                        next_parent_label = row_lbl

            if interactive:
                v_area = box_area(vb)
                inter_desc = _count_interactive_desc(n)
                is_giant_backdrop = v_area >= 0.45 * screen_area and not editable and not checkable
                if not is_giant_backdrop:
                    frags: List[str] = []
                    if own_lbl:
                        frags.append(own_lbl)
                    _collect_static_frags(n, frags)
                    merged_lbl = compact_rich_label(frags, max_len=max_label_len)
                    if is_developer_id_label(merged_lbl):
                        merged_lbl = ""
                    if merged_lbl:
                        next_parent_label = merged_lbl.split(" ")[0][:16]

                    if not merged_lbl and inter_desc >= 1 and not editable and not checkable:
                        pass
                    else:
                        is_unlabeled_icon = False
                        is_icon_state = False
                        if not merged_lbl:
                            if editable:
                                merged_lbl = "输入框"
                            elif is_sw:
                                merged_lbl = f"{parent_row_label}开关".strip() if parent_row_label else "开关"
                            elif checkable:
                                merged_lbl = "勾选"
                            else:
                                vh = vb[3] - vb[1]
                                if vw <= int(screen_w * 0.32) and vh <= int(screen_h * 0.14):
                                    merged_lbl, is_unlabeled_icon = infer_icon_label(n, nx, ny)
                                    is_icon_state = True

                        if is_sw and parent_row_label and merged_lbl in ("开启", "关闭", "开关"):
                            merged_lbl = compact_rich_label([parent_row_label, merged_lbl], max_len=max_label_len)
                        if merged_lbl:
                            if (
                                now_search_bar
                                and not is_icon_state
                                and not editable
                                and "搜索" not in merged_lbl
                                and merged_lbl not in SEARCH_UTILITY_BTNS
                                and not merged_lbl.startswith(("扫", "拍照"))
                            ):
                                merged_lbl = compact_rich_label([f"搜索框({merged_lbl})"], max_len=max_label_len)
                            state = ""
                            if not n.enabled:
                                state = "disabled"
                            elif editable and n.is_hint:
                                state = "hint"
                            elif editable:
                                state = "input"
                            elif is_sw:
                                state = "on" if n.checked else "off"
                            elif checkable:
                                state = "checked" if n.checked else "unchecked"
                            elif n.selected or "已选中" in merged_lbl or "已选定" in merged_lbl:
                                state = "selected"
                                merged_lbl = re.sub(r"^(?:已选定[，,\s]*|已选中[，,\s]*)|(?:[,，\s]*已选中)$", "", merged_lbl).strip() or merged_lbl
                            elif is_icon_state:
                                state = "icon"

                            if (
                                not now_search_bar
                                and not editable
                                and not checkable
                                and not is_icon_state
                                and "▼" not in merged_lbl
                                and _has_dropdown_chevron(n, vb, ny, inter_desc)
                            ):
                                merged_lbl = f"{merged_lbl}▼"

                            if not _is_occluded(cx, cy, occluders):
                                candidates.append(
                                    GroupedUiElement(
                                        id=0,
                                        label=merged_lbl,
                                        state=state,
                                        bounds=n.bounds or vb,
                                        vis_bounds=vb,
                                        center=(cx, cy),
                                        norm_x=nx,
                                        norm_y=ny,
                                        clickable=n.enabled,
                                        editable=editable and n.enabled,
                                        checkable=checkable,
                                        checked=n.checked,
                                        enabled=n.enabled,
                                        is_hint=n.is_hint,
                                        is_unlabeled_icon=is_unlabeled_icon,
                                        in_modal=now_modal,
                                        card_group=next_card_group,
                                        cls=n.cls,
                                        resource_id=n.resource_id,
                                    )
                                )
            elif not n.absorbed and own_lbl and not is_developer_id_label(own_lbl):
                is_fluff = bool(PROMO_FLUFF_RE.match(own_lbl))
                is_calendar_cell = bool(re.match(r"^星期[一二三四五六日天]\s+\d{1,2}\s+", own_lbl))
                is_high_signal = (
                    now_modal
                    or ny <= 16
                    or ny >= 88
                    or any(k in own_lbl for k in HIGH_SIGNAL_STATIC_KWS)
                )
                if not is_fluff and not is_calendar_cell and is_high_signal and own_lbl not in ("人民币", "¥", "￥") and not _is_occluded(cx, cy, occluders):
                    candidates.append(
                        GroupedUiElement(
                            id=0,
                            label=compact_rich_label([own_lbl], max_len=max_label_len),
                            state="text",
                            bounds=n.bounds or vb,
                            vis_bounds=vb,
                            center=(cx, cy),
                            norm_x=nx,
                            norm_y=ny,
                            clickable=False,
                            editable=False,
                            checkable=False,
                            checked=False,
                            enabled=n.enabled,
                            is_hint=False,
                            is_unlabeled_icon=False,
                            in_modal=now_modal,
                            card_group=next_card_group,
                            cls=n.cls,
                            resource_id=n.resource_id,
                        )
                    )

        if len(n.children) >= 2:
            parent_is_hier = (n.cls == "hierarchy")
            child_occs = [_sibling_occluder_box(parent_is_hier, ch) for ch in n.children]
            child_vbs = [clip_to_screen(ch.bounds, screen_w, screen_h) for ch in n.children]
            for idx_c, c in enumerate(n.children):
                cvb = child_vbs[idx_c]
                child_occluders = occluders
                if cvb is not None:
                    c_area = max(1, box_area(cvb))
                    extra_occs: List[Tuple[int, int, int, int]] = []
                    for j in range(idx_c + 1, len(n.children)):
                        occ = child_occs[j]
                        if occ is None:
                            continue
                        min_a = min(c_area, max(1, box_area(occ)))
                        if parent_is_hier or _box_intersect_area(cvb, occ) * 100 >= min_a * 30:
                            extra_occs.append(occ)
                    if extra_occs:
                        child_occluders = list(occluders) + extra_occs
                walk(c, depth + 1, next_parent_label, next_card_group, now_modal, now_search_bar, child_occluders)
        else:
            for c in n.children:
                walk(c, depth + 1, next_parent_label, next_card_group, now_modal, now_search_bar, occluders)

    walk(root, 0)

    if not candidates:
        return GroupedPrunedScreen("<empty/>", " ".join(raw_text_parts), {}, False, has_scrollable, False, 0, screen_w, screen_h)

    # Deduplicate overlapping wrappers & redundant static texts
    deduped: List[GroupedUiElement] = []
    for cand in candidates:
        merged = False
        for idx_ex, ex in enumerate(deduped):
            iou = box_iou(ex.vis_bounds, cand.vis_bounds)
            same_spot = abs(ex.center[0] - cand.center[0]) <= 14 and abs(ex.center[1] - cand.center[1]) <= 14
            nested_same = ex.label == cand.label and (
                box_contains(ex.vis_bounds, cand.vis_bounds, pad=12)
                or box_contains(cand.vis_bounds, ex.vis_bounds, pad=12)
            )
            if iou >= 0.78 or (same_spot and ex.label == cand.label) or nested_same:
                c_prio = (int(cand.editable or cand.checkable), int(cand.clickable), int(not cand.is_unlabeled_icon), len(cand.label))
                e_prio = (int(ex.editable or ex.checkable), int(ex.clickable), int(not ex.is_unlabeled_icon), len(ex.label))
                if c_prio > e_prio:
                    if cand.card_group == 0 and ex.card_group != 0:
                        cand.card_group = ex.card_group
                    deduped[idx_ex] = cand
                merged = True
                break
            if cand.state == "text" and ex.clickable and box_contains(ex.vis_bounds, cand.vis_bounds):
                if cand.label in ex.label:
                    merged = True
                    break
            if (
                cand.clickable
                and ex.clickable
                and cand.state == ""
                and ex.state == ""
                and cand.card_group != 0
                and cand.card_group == ex.card_group
                and box_contains(ex.vis_bounds, cand.vis_bounds, pad=10)
                and len(cand.label) >= 2
                and cand.label in ex.label
                and ex.label.startswith(cand.label[: min(4, len(cand.label))])
            ):
                merged = True
                break
        if not merged:
            deduped.append(cand)

    unlabeled_icons = [x for x in deduped if x.is_unlabeled_icon]
    total_unlabeled = len(unlabeled_icons)
    if total_unlabeled > 4:
        unlabeled_sorted = sorted(
            unlabeled_icons,
            key=lambda x: (0 if (x.in_modal or x.norm_y <= 22 or x.norm_y >= 86 or x.norm_x >= 75) else 1, x.norm_y),
        )
        keep_ids = {id(x) for x in unlabeled_sorted[:4]}
        deduped = [x for x in deduped if (not x.is_unlabeled_icon) or (id(x) in keep_ids)]

    if runtime_slim:
        deduped, max_items = slim_runtime_items(
            deduped,
            default_max=max_items,
            screen_w=screen_w,
            screen_h=screen_h,
        )

    # Sort: modal items first, then reading order (keeping items of the same card_group contiguous!)
    group_min_pos: Dict[int, Tuple[int, int]] = {}
    for x in deduped:
        if x.card_group != 0:
            pos = (x.norm_y // 3, x.norm_x)
            if x.card_group not in group_min_pos or pos < group_min_pos[x.card_group]:
                group_min_pos[x.card_group] = pos

    def sort_key(x: GroupedUiElement):
        modal_rank = 0 if x.in_modal else 1
        if x.card_group != 0 and x.card_group in group_min_pos:
            gy, gx = group_min_pos[x.card_group]
            return (modal_rank, gy, gx, x.card_group, x.norm_y // 2, x.norm_x)
        return (modal_rank, x.norm_y // 3, x.norm_x, 0, x.norm_y // 2, x.norm_x)

    deduped.sort(key=sort_key)

    if len(deduped) > max_items:
        modals = [x for x in deduped if x.in_modal]
        non_modals = [x for x in deduped if not x.in_modal]
        top_cap = min(16, max_items // 3)
        bot_cap = min(10, max_items // 4)
        top_z = [x for x in non_modals if x.norm_y <= 22][:top_cap]
        bot_z = [x for x in non_modals if x.norm_y >= 86][-bot_cap:]
        mid_z = [x for x in non_modals if 22 < x.norm_y < 86]
        mid_budget = max(min(8, max_items // 2), max_items - len(modals) - len(top_z) - len(bot_z))
        if len(mid_z) > mid_budget:
            mid_wide = [x for x in mid_z if is_wide_primary_control(x, screen_w, screen_h)]
            mid_inter = [x for x in mid_z if x.state != "text" and not is_wide_primary_control(x, screen_w, screen_h)]
            mid_txt = [x for x in mid_z if x.state == "text"]
            chosen_ids = {id(x) for x in (mid_wide + mid_inter + mid_txt)[:mid_budget]}
            mid_keep = [x for x in mid_z if id(x) in chosen_ids]
        else:
            mid_keep = mid_z
        deduped = modals + top_z + mid_keep + bot_z
        deduped.sort(key=sort_key)

    def _is_excluded(lbl: str) -> bool:
        if not excluded_NormKeys:
            return False
        norm_l = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9]", "", lbl)
        if len(norm_l) < 4:
            return False
        for c in excluded_NormKeys:
            if len(c) < 4:
                continue
            plen = min(10, len(c), len(norm_l))
            if (plen >= 6 and norm_l[:plen] == c[:plen]) or norm_l == c:
                return True
        return False

    modal_items = [x for x in deduped if x.in_modal]
    header_items = [x for x in deduped if not x.in_modal and x.norm_y <= 22]
    body_items = [x for x in deduped if not x.in_modal and 22 < x.norm_y < 86]
    footer_items = [x for x in deduped if not x.in_modal and x.norm_y >= 86]

    ordered_emit = modal_items + header_items + body_items + footer_items
    elem_map: Dict[int, GroupedUiElement] = {}
    for idx, el in enumerate(ordered_emit, start=1):
        el.id = idx
        elem_map[idx] = el

    def _emit_compact_bar(items: List[GroupedUiElement]) -> List[str]:
        """Joins horizontal bar items on the same y-band with ` | `."""
        if not items:
            return []
        rows: List[List[str]] = []
        cur_band = None
        for it in items:
            band = it.norm_y // 4
            tok = it.format_token(_is_excluded(it.label))
            if cur_band is None or band != cur_band or len(" | ".join(rows[-1])) + len(tok) > 86:
                rows.append([tok])
                cur_band = band
            else:
                rows[-1].append(tok)
        return ["  " + " | ".join(r) for r in rows]

    def _emit_card_grouped_body(items: List[GroupedUiElement]) -> List[str]:
        out_lines: List[str] = []
        i = 0
        n = len(items)
        while i < n:
            cg = items[i].card_group
            if cg != 0:
                j = i + 1
                while j < n and items[j].card_group == cg:
                    j += 1
                grp = items[i:j]
                if len(grp) >= 2:
                    joined = " | ".join(x.format_token(_is_excluded(x.label)) for x in grp)
                    out_lines.append(f"  <card>{joined}</card>")
                    i = j
                    continue
            out_lines.append("  " + items[i].format_token(_is_excluded(items[i].label)))
            i += 1
        return out_lines

    xml_lines: List[str] = []
    if modal_items:
        xml_lines.append("<modal>")
        xml_lines.extend(_emit_compact_bar(modal_items))
        xml_lines.append("</modal>")
    if header_items:
        xml_lines.append("<header>")
        xml_lines.extend(_emit_compact_bar(header_items))
        xml_lines.append("</header>")
    if body_items:
        list_open = '<list scrollable="true">' if has_scrollable else "<list>"
        xml_lines.append(list_open)
        xml_lines.extend(_emit_card_grouped_body(body_items))
        xml_lines.append("</list>")
    if footer_items:
        xml_lines.append("<footer>")
        xml_lines.extend(_emit_compact_bar(footer_items))
        xml_lines.append("</footer>")
    effective_unlabeled = 0 if runtime_slim else total_unlabeled
    if effective_unlabeled > 4:
        xml_lines.append(f"<!-- 另有{effective_unlabeled - 4}个未标名纯图标，若目标不在树中请调visual_click -->")

    return GroupedPrunedScreen(
        xml_text="\n".join(xml_lines),
        raw_text=" ".join(raw_text_parts),
        elements=elem_map,
        has_active_input=has_active_input,
        has_scrollable=has_scrollable,
        has_modal=bool(modal_items),
        unlabeled_icon_count=effective_unlabeled,
        screen_w=screen_w,
        screen_h=screen_h,
    )


def xml_str_to_raw_tree(xml_text: str) -> Optional[RawXmlNode]:
    try:
        root_el = ET.fromstring(xml_text)
    except ET.ParseError:
        return None

    def _conv(el: ET.Element, win_idx: int = 0) -> Optional[RawXmlNode]:
        if el.tag == "hierarchy":
            ch_nodes = [c for i, sub in enumerate(el) if (c := _conv(sub, i)) is not None]
            return RawXmlNode(cls="hierarchy", children=ch_nodes)
        if el.tag != "node":
            return None
        a = el.attrib
        disp_id = a.get("display-id", "")
        if disp_id and disp_id != "0":
            return None
        cls = a.get("class") or ""
        txt = a.get("text") or ""
        hint = a.get("hint") or ""
        is_hint = a.get("hint") == txt and bool(txt)
        if ("EditText" in cls) and txt and any(k in txt for k in ("搜索", "请输入", "输入关键", "搜一搜", "查找")):
            is_hint = True
        return RawXmlNode(
            pkg=a.get("package") or "",
            cls=cls,
            resource_id=a.get("resource-id") or "",
            text=txt or hint,
            content_desc=a.get("content-desc") or "",
            bounds=parse_bounds(a.get("bounds", "")),
            clickable=a.get("clickable") == "true",
            long_clickable=a.get("long-clickable") == "true",
            checkable=a.get("checkable") == "true",
            checked=a.get("checked") == "true",
            editable=("EditText" in cls) or (a.get("editable") == "true"),
            focused=a.get("focused") == "true",
            selected=a.get("selected") == "true",
            scrollable=a.get("scrollable") == "true",
            is_hint=is_hint,
            enabled=a.get("enabled", "true") != "false",
            window_layer=win_idx,
            children=[c for sub in el if (c := _conv(sub, win_idx)) is not None],
        )

    return _conv(root_el)


def prune_xml_grouped(
    xml_text: str,
    screen_w: int = 960,
    screen_h: int = 2142,
    max_items: int = 60,
    max_label_len: int = 48,
    excluded_NormKeys: Optional[Set[str]] = None,
    runtime_slim: bool = False,
) -> GroupedPrunedScreen:
    raw_root = xml_str_to_raw_tree(xml_text)
    if raw_root is None:
        return GroupedPrunedScreen("<empty/>", "", {}, False, False, False, 0, screen_w, screen_h)
    return prune_tree_grouped_xml(
        raw_root,
        screen_w=screen_w,
        screen_h=screen_h,
        max_items=max_items,
        max_label_len=max_label_len,
        excluded_NormKeys=excluded_NormKeys,
        runtime_slim=runtime_slim,
    )
