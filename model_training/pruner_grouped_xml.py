#!/usr/bin/env python3
"""
PrunerV5 / Grouped XML vNext (`SCHEMA_VERSION = "gxml_v2"`):
Card-Grouped, Modal-Aware & Token-Budgeted Compact UI Structure Optimizer for On-Device Commander.

Key Properties:
1. Preserves parent-child card ownership (`<c>[15]Title|[16]Add</c>`) and 2D body row packing
   so sibling buttons never get confused across adjacent items.
2. Isolates foreground dialogs / bottom sheets into `<modal>` at the top of the prompt and culls
   Z-order / IME-occluded background nodes.
3. Encodes widget states concisely via `[id:state]` (`:input`, `:hint`, `:selected`, `:disabled`,
   `:checked`, `:unchecked`, `:on`, `:off`, `:icon`, `:text`, `:excluded`) with BPE-aligned
   tight syntax (`[id]label`, `|`, no 2-space indent, no redundant closing zone tags).
4. Pure-geometry item (`RUNTIME_MAX_ITEMS = 64`) + deterministic integer token budget
   (`RUNTIME_TOKEN_BUDGET = 900`, stepping label caps 512->240->140->80->48->32 with 0 nodes dropped)
   with 1:1 byte-exact parity against Android Kotlin (`GroupedXmlTreePruner.kt` + `PrunerV3.kt`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

SCHEMA_VERSION = "gxml_v2"
RUNTIME_MAX_ITEMS = 64
RUNTIME_TOKEN_BUDGET = 900
BUDGET_LABEL_CAPS: Tuple[int, ...] = (512, 240, 140, 80, 48, 32)


def get_pruner_hash() -> str:
    """Short deterministic SHA-256 hash of this pruner implementation for dataset metadata."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


BOUNDS_RE = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")
PURE_SYM_RE = re.compile(r"^[\s|·•,，.。:：;；\\—_~《》【】()（）]+$")
ANALYTICS_EXPOSURE_RE = re.compile(
    r"^[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*(?:_exposure|_impression|_click_track|_pv_track|_spm_id)$",
    re.IGNORECASE,
)
FILE_EXT_RE = re.compile(r"\.[A-Za-z0-9]{1,8}$")
DEV_ID_ASSET_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_\-]*@[1-4]x$", re.IGNORECASE)
DEV_ID_HASH_TAG_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_\-]*_[A-Za-z0-9_\-]*#[A-Za-z0-9_#.\-]+$")
DEV_ID_SNAKE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+$")
LOWER_SNAKE_KEY_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)+$")
# Minimal universal Android/UI framework code tokens (zero app/domain wordlists).
UI_DEV_ID_TOKENS: Set[str] = {
    "id", "iv", "tv", "ll", "rl", "fl", "rv",
    "btn", "button", "img", "image", "ic", "icon",
    "view", "layout", "container", "wrapper", "holder",
    "item", "dialog", "modal", "popup", "toolbar",
    "widget", "fragment", "touchable", "clickable",
    "checkbox", "checkbo", "root", "label", "txt",
    "text", "header", "footer", "banner",
}
SELECTED_STRIP_RE = re.compile(r"^(?:已选定[，,\s]*|已选中[，,\s]*)|(?:[,，\s]*(?:已选中|已选定))$")
UNSELECTED_STRIP_RE = re.compile(r"^(?:未选定[，,\s]*|未选中[，,\s]*)|(?:[,，\s]*(?:未选中|未选定))$")
CURRENCY_SEP_DIGIT_RE = re.compile(r"([¥￥$€£])[,\s]+(\d)")
CURRENCY_GROUPED_RE = re.compile(
    r"([¥￥$€£])(\d(?: \d)+(?:\.\s*\d{1,2})?|\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?)"
)
BARE_PRICE_NUM_RE = re.compile(r"^\d+(?:\.\d{1,2})?$")
SINGLE_CHAR_KEEP_RE = re.compile(r"[\u4e00-\u9fa5A-Za-z0-9]")


def is_developer_id_label(s: str) -> bool:
    if not s or FILE_EXT_RE.search(s):
        return False
    if DEV_ID_ASSET_RE.fullmatch(s):
        return True
    if DEV_ID_HASH_TAG_RE.fullmatch(s):
        return True
    if DEV_ID_SNAKE_RE.fullmatch(s):
        return any(tok in UI_DEV_ID_TOKENS for tok in s.lower().split("_"))
    return False


def _has_non_ascii(s: str) -> bool:
    return any(ord(ch) > 127 for ch in s)


def _strip_leading_dev_id(s: str) -> str:
    if not s:
        return ""
    parts = s.split(" ")
    while len(parts) > 1:
        head = parts[0]
        if is_developer_id_label(head) or (
            _has_non_ascii(" ".join(parts[1:])) and LOWER_SNAKE_KEY_RE.fullmatch(head)
        ):
            parts.pop(0)
        else:
            break
    return " ".join(parts).strip()


def _has_cjk(s: Optional[str]) -> bool:
    if not s:
        return False
    return any("\u4e00" <= ch <= "\u9fff" for ch in s)


# Minimal universal cross-app Android resource-ID UI primitives (zero domain/app wordlists).
RID_ICON_RULES: List[Tuple[re.Pattern, Tuple[str, str]]] = [
    (re.compile(r"(?:^|_)(?:close|dismiss|cancel|exit|cross|iv_del|clear|clean)(?:_|$)", re.I), ("关闭", "Close")),
    (re.compile(r"(?:^|_)(?:back|nav_back|return|left_btn|iv_left|navigate_up|nav_up)(?:_|$)|^up$", re.I), ("返回", "Back")),
    (re.compile(r"(?:^|_)(?:search|query|find)(?:_|$)", re.I), ("搜索", "Search")),
    (re.compile(r"(?:^|_)(?:cart|shopping_cart|shopcart)(?:_|$)", re.I), ("购物车", "Cart")),
    (re.compile(r"(?:^|_)(?:delete|trash|remove|del_btn)(?:_|$)", re.I), ("删除", "Delete")),
    (re.compile(r"(?:^|_)(?:add|plus|increase|inc|fab)(?:_|$)", re.I), ("添加", "Add")),
    (re.compile(r"(?:^|_)(?:minus|sub|decrease|dec|reduce)(?:_|$)", re.I), ("减少", "Decrease")),
    (re.compile(r"(?:^|_)(?:more|overflow|menu|option)(?:_|$)", re.I), ("更多", "More")),
    (re.compile(r"(?:^|_)(?:filter|sift)(?:_|$)", re.I), ("筛选", "Filter")),
    (re.compile(r"(?:^|_)(?:share)(?:_|$)", re.I), ("分享", "Share")),
    (re.compile(r"(?:^|_)(?:setting|settings|config)(?:_|$)", re.I), ("设置", "Settings")),
]

RID_GENERIC_AFFIXES: Set[str] = {
    "id", "iv", "imv", "tv", "ll", "rl", "fl", "rv",
    "btn", "button", "ic", "icon", "img", "image", "imageview",
    "action", "menu", "view", "layout", "container", "wrapper",
    "holder", "item", "root", "txt", "text", "textview", "widget",
}
CAMEL_BOUNDARY_1_RE = re.compile(r"([a-z0-9])([A-Z])")
CAMEL_BOUNDARY_2_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
RID_SPLIT_RE = re.compile(r"[^A-Za-z0-9]+")

GENERIC_SWITCH_LABELS: Set[str] = {"开启", "关闭", "开关", "on", "off", "switch"}
GENERIC_DEDUP_LABELS: Set[str] = {
    "", "on", "off", "switch", "input", "check", "开关", "输入框", "勾选", "开启", "关闭",
}


def est_tok(s: str) -> int:
    """Pure deterministic integer token estimator (1:1 Kotlin/Python parity, counting Unicode codepoints)."""
    non_ascii = 0
    ascii_alpha = 0
    for ch in s:
        o = ord(ch)
        if o > 127:
            non_ascii += 1
        elif (65 <= o <= 90) or (97 <= o <= 122):
            ascii_alpha += 1
    other = len(s) - non_ascii - ascii_alpha
    return (72 * non_ascii + 28 * ascii_alpha + 78 * other + 50) // 100


def truncate_label(s: str, cap: int) -> str:
    """Pure structural codepoint truncation: preserves trailing digits if truncated suffix contains ASCII '0'..'9'."""
    if len(s) <= cap:
        return s
    if cap <= 1:
        return s[: max(0, cap)]
    suffix = s[cap:]
    if any("0" <= c <= "9" for c in suffix):
        t = min(8, cap // 3)
        if cap - t - 1 >= 1 and t >= 1:
            return s[: cap - t - 1] + "…" + s[-t:]
    return s[: cap - 1] + "…"


def _normalize_cand_key(s: str) -> str:
    return re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9]", "", s).strip()


def matches_excluded_candidate(label: str, excluded_candidates: Optional[Sequence[str] | Set[str]]) -> bool:
    """1:1 parity with `AgentMemoryAndPlanner.matchesExcludedCandidate` (min 3 codepoints)."""
    if not excluded_candidates:
        return False
    norm_l = _normalize_cand_key(label)
    if len(norm_l) < 3:
        return False
    for raw_c in excluded_candidates:
        c = _normalize_cand_key(raw_c)
        if len(c) < 3:
            continue
        if norm_l == c:
            return True
        plen = min(10, len(c), len(norm_l))
        if plen >= 6 and norm_l[:plen] == c[:plen]:
            return True
    return False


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
    seq_id: int = 0
    forced_modal: bool = False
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
        return f"{id_part}{self.label}".rstrip()


@dataclasses.dataclass
class OcrBox:
    label: str
    bounds: Tuple[int, int, int, int]  # (x1, y1, x2, y2)


def parse_ocr_boxes(raw_boxes: Sequence[str]) -> List[OcrBox]:
    """Parses `PrunerV3.formatOcrBoxes` tab-delimited `label\\tl,t,r,b` strings."""
    out: List[OcrBox] = []
    for entry in raw_boxes:
        if not entry or "\t" not in entry:
            continue
        lbl, coords = entry.rsplit("\t", 1)
        parts = coords.strip().split(",")
        if len(parts) != 4:
            continue
        try:
            x1, y1, x2, y2 = (int(p.strip()) for p in parts)
        except ValueError:
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        out.append(OcrBox(label=lbl, bounds=(x1, y1, x2, y2)))
    return out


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
    default_max: int = 64,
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


def _clean_single_line_fragment(s: str) -> str:
    s = (
        s.replace("\u200b", "")
        .replace("\ufeff", "")
        .replace("\u200c", "")
        .replace("\u200d", "")
        .replace("\xa0", " ")
        .replace("|", " ")
        .replace("\r", " ")
        .replace("\n", " ")
        .replace("\t", " ")
    )
    s = re.sub(r"[\x00-\x1f\x7f\ue000-\uf8ff\U000f0000-\U0010ffff]", "", s)
    # Collapse currency-comma/space-digit ("¥, 67" -> "¥67", "$ 12" -> "$12")
    s = CURRENCY_SEP_DIGIT_RE.sub(r"\1\2", s)
    # Collapse kerning-spaced / comma-grouped prices ("¥1 0 5" -> "¥105", "$1,299.00" -> "$1299.00")
    s = CURRENCY_GROUPED_RE.sub(
        lambda m: m.group(1) + re.sub(r"[\s,]", "", m.group(2)),
        s,
    )
    s = re.sub(r",,+", ",", s)
    return re.sub(r"\s+", " ", s)


def clean_str(s: Optional[str], preserve_newlines: bool = False) -> str:
    if not s:
        return ""
    if preserve_newlines and ("\n" in s or "\r" in s):
        norm = s.replace("\r\n", "\n").replace("\r", "\n")
        segs = [_clean_single_line_fragment(seg).strip() for seg in norm.split("\n")]
        if not any(segs):
            return ""
        out = "\\n".join(segs).strip(" ,")
        if not out or PURE_SYM_RE.match(out) or ANALYTICS_EXPOSURE_RE.match(out):
            return ""
        return out
    out = _clean_single_line_fragment(s).strip(" ,")
    if not out or PURE_SYM_RE.match(out) or ANALYTICS_EXPOSURE_RE.match(out):
        return ""
    return out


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
    preserve_nl = _is_editable(n)
    t = clean_str(n.text, preserve_newlines=preserve_nl)
    d = clean_str(n.content_desc, preserve_newlines=preserve_nl)
    if d and is_developer_id_label(d) and t and not is_developer_id_label(t):
        return _strip_leading_dev_id(t)
    if t and is_developer_id_label(t) and d and not is_developer_id_label(d):
        return _strip_leading_dev_id(d)
    if d and t and d != t:
        if t in d:
            return _strip_leading_dev_id(d)
        if d in t:
            return _strip_leading_dev_id(t)
        if len(d) + len(t) <= 42:
            return _strip_leading_dev_id(f"{d} {t}")
        return _strip_leading_dev_id(d if len(d) >= len(t) else t)
    return _strip_leading_dev_id(d or t)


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
    if not n.enabled and "Button" in (n.cls or ""):
        return True
    return False


def compact_rich_label(parts: Sequence[str], max_len: int = 512) -> str:
    """Pure-structural fragment merge, label hygiene, and codepoint truncation (zero domain regexes)."""
    uniq: List[str] = []
    for raw_p in parts:
        p = clean_str(raw_p)
        if not p or is_developer_id_label(p):
            continue
        p = _strip_leading_dev_id(p)
        if not p:
            continue
        if p in ("¥", "￥", "$", "€", "£"):
            if not uniq or uniq[-1] != p:
                uniq.append(p)
            continue
        if uniq and uniq[-1] in ("¥", "￥", "$", "€", "£") and BARE_PRICE_NUM_RE.match(p):
            sym = "¥" if uniq[-1] in ("¥", "￥") else uniq[-1]
            uniq[-1] = f"{sym}{p}"
            continue
        if any(
            p == ex
            or (len(p) >= 2 and p in ex)
            or (len(p) == 1 and ex.endswith(p))
            for ex in uniq
        ):
            continue
        uniq.append(p)

    full = " ".join(uniq).strip()
    full = CURRENCY_SEP_DIGIT_RE.sub(r"\1\2", full)
    full = _strip_leading_dev_id(full)
    return truncate_label(full, max_len)


def _match_rid_icon_rule(token: str, has_cjk: bool) -> Optional[str]:
    for pat, (zh_lbl, en_lbl) in RID_ICON_RULES:
        if pat.search(token):
            return zh_lbl if has_cjk else en_lbl
    return None


def _semantic_rid_icon_label(rid_tail: str, has_cjk: bool) -> Optional[str]:
    if not rid_tail:
        return None
    norm = CAMEL_BOUNDARY_1_RE.sub(r"\1_\2", rid_tail)
    norm = CAMEL_BOUNDARY_2_RE.sub(r"\1_\2", norm)
    raw_tokens = [t.lower() for t in RID_SPLIT_RE.split(norm) if t]
    words = [
        t
        for t in raw_tokens
        if t not in RID_GENERIC_AFFIXES
        and len(t) >= 2
        and any("a" <= ch <= "z" for ch in t)
    ]
    if not (1 <= len(words) <= 3):
        return None
    if len(words) == 1:
        mapped = _match_rid_icon_rule(words[0], has_cjk)
        if mapped is not None:
            return mapped
    return " ".join(words)


def infer_icon_label(n: RawXmlNode, norm_x: int, norm_y: int, has_cjk: bool = False) -> Tuple[str, bool]:
    rid_tail = (n.resource_id or "").split("/")[-1]
    if rid_tail:
        mapped = _match_rid_icon_rule(rid_tail, has_cjk)
        if mapped is not None:
            return mapped, False
        sem = _semantic_rid_icon_label(rid_tail, has_cjk)
        if sem is not None:
            return sem, False

    cls_short = (n.cls or "").split(".")[-1]
    if "SeekBar" in cls_short or "Slider" in cls_short:
        return ("滑块" if has_cjk else "Slider"), False

    if norm_y <= 18:
        pos = "TL" if norm_x <= 28 else ("TR" if norm_x >= 72 else "TC")
    elif norm_y >= 86:
        pos = "BL" if norm_x <= 28 else ("BR" if norm_x >= 72 else "BC")
    else:
        pos = "MR" if norm_x >= 75 else ("ML" if norm_x <= 25 else "C")
    return f"@{pos}", True


def _ensure_seq_ids(root: RawXmlNode) -> None:
    """Guarantees deterministic pre-order DFS seq_id (1, 2, ...) when callers build RawXmlNode trees directly."""
    if root.seq_id > 0:
        return
    seq = 1

    def _assign(n: RawXmlNode) -> None:
        nonlocal seq
        n.seq_id = seq
        seq += 1
        for c in n.children:
            _assign(c)

    _assign(root)


def _is_centered_modal_window(vb: Tuple[int, int, int, int], screen_w: int, screen_h: int) -> bool:
    """True only for genuine centered modal dialogs, excluding thin floating toolbars, corner PiP, and edge menus."""
    sw = max(1, screen_w)
    sh = max(1, screen_h)
    screen_area = sw * sh
    vw = vb[2] - vb[0]
    vh = vb[3] - vb[1]
    v_area = vw * vh
    if vw * 100 < sw * 55 or vh * 100 < sh * 15:
        return False
    if v_area * 100 < screen_area * 10 or v_area * 100 > screen_area * 84:
        return False
    cx = (vb[0] + vb[2]) // 2
    cy = (vb[1] + vb[3]) // 2
    nx = cx * 100 // sw
    ny = cy * 100 // sh
    return 35 <= nx <= 65 and 32 <= ny <= 72


def _detect_modal_subtree_ids(root: RawXmlNode, screen_w: int, screen_h: int) -> Set[int]:
    """Detects foreground dialog / bottom-sheet subtrees sitting above main content (by deterministic seq_id)."""
    modal_ids: Set[int] = set()
    screen_area = max(1, screen_w * screen_h)
    top_children = root.children
    if len(top_children) >= 2:
        has_bg_full = False
        for ch in top_children:
            low_pkg = (ch.pkg or "").lower()
            if "systemui" in low_pkg or "inputmethod" in low_pkg or ".ime" in low_pkg:
                continue
            if ch.forced_modal:
                modal_ids.add(ch.seq_id)
                continue
            vb = clip_to_screen(ch.bounds, screen_w, screen_h)
            if not vb:
                continue
            ratio = box_area(vb) / screen_area
            if ratio >= 0.75 and not has_bg_full:
                has_bg_full = True
            elif has_bg_full and _is_centered_modal_window(vb, screen_w, screen_h):
                modal_ids.add(ch.seq_id)

    def scan_dialog(n: RawXmlNode, d: int = 0) -> None:
        if d > 8:
            return
        if n.forced_modal:
            modal_ids.add(n.seq_id)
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
                modal_ids.add(n.seq_id)
                return
        for c in n.children:
            scan_dialog(c, d + 1)

    scan_dialog(root, 0)
    return modal_ids


def _render_grouped_xml_v2(
    items: Sequence[GroupedUiElement],
    raw_text: str,
    has_active_input: bool,
    has_scrollable: bool,
    unlabeled_icon_count: int,
    screen_w: int,
    screen_h: int,
    max_items: int = 64,
    max_label_len: int = 512,
    excluded_NormKeys: Optional[Set[str] | Sequence[str]] = None,
    runtime_slim: bool = True,
) -> GroupedPrunedScreen:
    """Shared Tier 1d + Tier 2a renderer used by both native tree pruning and OCR fusion."""
    if not items:
        return GroupedPrunedScreen(
            "<empty/>", raw_text, {}, has_active_input, has_scrollable, False, 0, screen_w, screen_h
        )

    deduped = list(items)
    if runtime_slim:
        deduped, max_items = slim_runtime_items(
            deduped,
            default_max=max_items,
            screen_w=screen_w,
            screen_h=screen_h,
        )

    deduped = _canonical_sort(deduped)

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
            indexed_mid = list(enumerate(mid_z))
            mid_wide = [p for p in indexed_mid if is_wide_primary_control(p[1], screen_w, screen_h)]
            mid_inter = [
                p for p in indexed_mid if p[1].state != "text" and not is_wide_primary_control(p[1], screen_w, screen_h)
            ]
            mid_txt = [p for p in indexed_mid if p[1].state == "text"]
            chosen_idx = {idx for idx, _ in (mid_wide + mid_inter + mid_txt)[:mid_budget]}
            mid_keep = [x for idx, x in indexed_mid if idx in chosen_idx]
        else:
            mid_keep = mid_z
        deduped = _canonical_sort(modals + top_z + mid_keep + bot_z)

    modal_items = [x for x in deduped if x.in_modal]
    header_items = [x for x in deduped if not x.in_modal and x.norm_y <= 22]
    body_items = [x for x in deduped if not x.in_modal and 22 < x.norm_y < 86]
    footer_items = [x for x in deduped if not x.in_modal and x.norm_y >= 86]

    ordered_emit = modal_items + header_items + body_items + footer_items
    elem_map: Dict[int, GroupedUiElement] = {}
    orig_labels: List[str] = []
    excluded_by_id: Dict[int, bool] = {}
    for idx, el in enumerate(ordered_emit, start=1):
        el.id = idx
        elem_map[idx] = el
        orig_labels.append(el.label)
        excluded_by_id[idx] = matches_excluded_candidate(el.label, excluded_NormKeys)

    def _emit_compact_bar(zone_items: Sequence[GroupedUiElement]) -> List[str]:
        if not zone_items:
            return []
        rows: List[List[str]] = []
        cur_band: Optional[int] = None
        for it in zone_items:
            band = it.norm_y // 4
            tok = it.format_token(excluded_by_id[it.id])
            if cur_band is None or band != cur_band or len("|".join(rows[-1])) + len(tok) > 86:
                rows.append([tok])
                cur_band = band
            else:
                rows[-1].append(tok)
        return ["|".join(r) for r in rows]

    def _emit_card_grouped_body(zone_items: Sequence[GroupedUiElement]) -> List[str]:
        out_lines: List[str] = []
        ungrouped: List[GroupedUiElement] = []

        def _flush_ungrouped() -> None:
            if ungrouped:
                out_lines.extend(_emit_compact_bar(ungrouped))
                ungrouped.clear()

        i = 0
        n = len(zone_items)
        while i < n:
            cg = zone_items[i].card_group
            if cg != 0:
                j = i + 1
                while j < n and zone_items[j].card_group == cg:
                    j += 1
                grp = zone_items[i:j]
                if len(grp) >= 2:
                    _flush_ungrouped()
                    joined = "|".join(x.format_token(excluded_by_id[x.id]) for x in grp)
                    out_lines.append(f"<c>{joined}</c>")
                    i = j
                    continue
            ungrouped.append(zone_items[i])
            i += 1
        _flush_ungrouped()
        return out_lines

    effective_unlabeled = 0 if runtime_slim else unlabeled_icon_count

    def _render_once() -> str:
        xml_lines: List[str] = []
        if modal_items:
            xml_lines.append("<modal>")
            xml_lines.extend(_emit_compact_bar(modal_items))
        if header_items:
            xml_lines.append("<header>")
            xml_lines.extend(_emit_compact_bar(header_items))
        if body_items:
            xml_lines.append("<list scroll>" if has_scrollable else "<list>")
            xml_lines.extend(_emit_card_grouped_body(body_items))
        if footer_items:
            xml_lines.append("<footer>")
            xml_lines.extend(_emit_compact_bar(footer_items))
        if effective_unlabeled > 4:
            xml_lines.append(f"<!-- 另有{effective_unlabeled - 4}个未标名纯图标，若目标不在树中请调visual_click -->")
        return "\n".join(xml_lines)

    caps: List[int] = [max_label_len]
    if runtime_slim:
        caps.extend(c for c in BUDGET_LABEL_CAPS if c < max_label_len)

    xml_text = ""
    for cap in caps:
        for el, orig_lbl in zip(ordered_emit, orig_labels):
            el.label = truncate_label(orig_lbl, cap)
        xml_text = _render_once()
        if not runtime_slim or est_tok(xml_text) <= RUNTIME_TOKEN_BUDGET:
            break

    return GroupedPrunedScreen(
        xml_text=xml_text,
        raw_text=raw_text,
        elements=elem_map,
        has_active_input=has_active_input,
        has_scrollable=has_scrollable,
        has_modal=bool(modal_items),
        unlabeled_icon_count=effective_unlabeled,
        screen_w=screen_w,
        screen_h=screen_h,
    )


def prune_tree_grouped_xml(
    root: Optional[RawXmlNode],
    screen_w: int = 960,
    screen_h: int = 2142,
    max_items: int = 64,
    max_label_len: int = 512,
    excluded_NormKeys: Optional[Set[str] | Sequence[str]] = None,
    runtime_slim: bool = True,
    ime_top_px: Optional[int] = 0,
) -> GroupedPrunedScreen:
    if root is None:
        return GroupedPrunedScreen("<empty/>", "", {}, False, False, False, 0, screen_w, screen_h)

    _ensure_seq_ids(root)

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

    def _tree_has_cjk(n: RawXmlNode, d: int = 0) -> bool:
        if d > 30 or _skip_pkg(n.pkg):
            return False
        if _has_cjk(n.text) or _has_cjk(n.content_desc):
            return True
        return any(_tree_has_cjk(c, d + 1) for c in n.children)

    screen_has_cjk = _tree_has_cjk(root)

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

    def _collect_static_frags(n: RawXmlNode, out: List[str], depth: int = 0) -> None:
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

    def _has_dropdown_chevron(n: RawXmlNode, vb: Tuple[int, int, int, int], ny: int, inter_desc: int) -> bool:
        vw, vh = vb[2] - vb[0], vb[3] - vb[1]
        if ny > 28 or inter_desc > 0 or vw > int(screen_w * 0.42) or vh > int(screen_h * 0.075):
            return False
        if "Spinner" in (n.cls or ""):
            return True
        txt_boxes: List[Tuple[str, Tuple[int, int, int, int]]] = []
        icon_boxes: List[Tuple[int, int, int, int]] = []

        def _scan(sub: RawXmlNode, d: int = 0) -> None:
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
        if len(t_lbl) > 12:
            return False
        ib = icon_boxes[0]
        icy = (ib[1] + ib[3]) // 2
        return ib[0] >= tb[2] - 8 and ib[2] <= vb[2] + 4 and (tb[1] - 12) <= icy <= (tb[3] + 12)

    candidates: List[GroupedUiElement] = []
    OVERLAY_HINTS = (
        "dialog", "popup", "dropdown", "suggest", "auto_complete",
        "bottom_sheet", "modal", "sku_panel", "alert", "filter",
    )

    def _count_interactive_self_or_desc(n: RawXmlNode, cap: int = 4) -> int:
        total = (
            1
            if (
                not _skip_pkg(n.pkg)
                and clip_to_screen(n.bounds, screen_w, screen_h) is not None
                and _is_interactive_or_disabled_btn(n)
            )
            else 0
        )
        if total >= cap:
            return total

        def _rec(cur: RawXmlNode, d: int = 0) -> None:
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
            if box_area(cvb) * 100 >= v_area * 70 and (_scroll_cls(ch) or any(_scroll_cls(sub) for sub in ch.children)):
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
            if later.forced_modal or (later.seq_id in modal_roots and _is_centered_modal_window(vb, screen_w, screen_h)):
                return (0, 0, screen_w, screen_h)
            return vb
        vw, vh = vb[2] - vb[0], vb[3] - vb[1]
        v_area = box_area(vb)
        if vw * 100 < screen_w * 48 or vh * 100 < screen_h * 8 or v_area * 100 < screen_area * 6:
            return None
        if later.seq_id in modal_roots or later.forced_modal:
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
        occluders: Sequence[Tuple[int, int, int, int]] = (),
    ) -> None:
        nonlocal has_active_input, has_scrollable
        if depth > 30 or _skip_pkg(n.pkg):
            return

        now_modal = in_modal or (n.seq_id in modal_roots) or n.forced_modal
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
            if vw >= int(screen_w * 0.36) and int(screen_h * 0.035) <= vh <= int(screen_h * 0.36) and 18 <= ny_top <= 86:
                if _count_interactive_desc(n) >= 2:
                    next_card_group = n.seq_id

        editable = _is_editable(n)
        checkable = _is_checkable(n)
        is_sw = _is_switch(n)
        interactive = _is_interactive_or_disabled_btn(n)
        next_parent_label = parent_row_label

        if vb is not None:
            cx = (vb[0] + vb[2]) // 2
            cy = (vb[1] + vb[3]) // 2
            nx = min(99, max(0, round(cx * 100 / max(1, screen_w))))
            ny = min(99, max(0, round(cy * 100 / max(1, screen_h))))
            vw = vb[2] - vb[0]
            vh = vb[3] - vb[1]
            is_narrow_counter = bool(re.match(r"^\d+$", own_lbl)) and vw < screen_w // 3
            if editable and n.enabled and not is_narrow_counter and n.focused:
                has_active_input = True

            if (
                not interactive
                and not parent_row_label
                and 2 <= len(n.children) <= 6
                and vh <= int(screen_h * 0.20)
            ):
                row_frags = [
                    cl
                    for ch in n.children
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
                        first_frag = ""
                        for raw_f in frags:
                            cf = compact_rich_label([raw_f], max_len=max_label_len)
                            if cf:
                                first_frag = cf
                                break
                        base_parent = first_frag if (len(frags) >= 2 and first_frag) else merged_lbl
                        next_parent_label = base_parent[:24].strip()

                    if not merged_lbl and inter_desc >= 1 and not editable and not checkable:
                        pass
                    else:
                        is_unlabeled_icon = False
                        is_icon_state = False
                        if not merged_lbl:
                            if editable:
                                merged_lbl = "输入框" if screen_has_cjk else "Input"
                            elif is_sw:
                                if screen_has_cjk:
                                    merged_lbl = f"{parent_row_label}开关".strip() if parent_row_label else "开关"
                                else:
                                    merged_lbl = f"{parent_row_label} Switch".strip() if parent_row_label else "Switch"
                            elif checkable:
                                merged_lbl = "勾选" if screen_has_cjk else "Check"
                            else:
                                if vw <= int(screen_w * 0.32) and vh <= int(screen_h * 0.14):
                                    merged_lbl, is_unlabeled_icon = infer_icon_label(n, nx, ny, has_cjk=screen_has_cjk)
                                    is_icon_state = True

                        if is_sw and parent_row_label and merged_lbl.lower() in GENERIC_SWITCH_LABELS:
                            merged_lbl = compact_rich_label([parent_row_label, merged_lbl], max_len=max_label_len)
                        if merged_lbl:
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
                                merged_lbl = SELECTED_STRIP_RE.sub("", merged_lbl).strip() or merged_lbl
                            elif is_icon_state:
                                state = "icon"

                            merged_lbl = UNSELECTED_STRIP_RE.sub("", merged_lbl).strip() or merged_lbl

                            if (
                                not editable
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
                if (
                    own_lbl not in ("¥", "￥", "$", "€", "£")
                    and not _is_occluded(cx, cy, occluders)
                ):
                    static_lbl = compact_rich_label([own_lbl], max_len=max_label_len)
                    static_lbl = UNSELECTED_STRIP_RE.sub("", static_lbl).strip() or static_lbl
                    if static_lbl:
                        candidates.append(
                            GroupedUiElement(
                                id=0,
                                label=static_lbl,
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
            parent_is_hier = n.cls == "hierarchy"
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
                walk(c, depth + 1, next_parent_label, next_card_group, now_modal, child_occluders)
        else:
            for c in n.children:
                walk(c, depth + 1, next_parent_label, next_card_group, now_modal, occluders)

    initial_occluders: Tuple[Tuple[int, int, int, int], ...] = (
        ((0, ime_top_px, screen_w, screen_h),)
        if (ime_top_px is not None and ime_top_px > 0 and (screen_h // 4) <= ime_top_px < screen_h)
        else ()
    )
    walk(root, 0, occluders=initial_occluders)

    raw_text = " ".join(raw_text_parts)
    if not candidates:
        return GroupedPrunedScreen("<empty/>", raw_text, {}, has_active_input, has_scrollable, False, 0, screen_w, screen_h)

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
                    if (
                        (cand.editable or cand.checkable)
                        and cand.label.lower() in GENERIC_DEDUP_LABELS
                        and ex.label
                        and ex.label.lower() not in GENERIC_DEDUP_LABELS
                        and not ex.is_unlabeled_icon
                    ):
                        cand.label = ex.label
                    if cand.card_group == 0 and ex.card_group != 0:
                        cand.card_group = ex.card_group
                    deduped[idx_ex] = cand
                else:
                    if (
                        (ex.editable or ex.checkable)
                        and ex.label.lower() in GENERIC_DEDUP_LABELS
                        and cand.label
                        and cand.label.lower() not in GENERIC_DEDUP_LABELS
                        and not cand.is_unlabeled_icon
                    ):
                        ex.label = cand.label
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

    indexed_unlabeled = [(i, x) for i, x in enumerate(deduped) if x.is_unlabeled_icon]
    total_unlabeled = len(indexed_unlabeled)
    if total_unlabeled > 4:
        unlabeled_sorted = sorted(
            indexed_unlabeled,
            key=lambda p: (
                0 if (p[1].in_modal or p[1].norm_y <= 22 or p[1].norm_y >= 86 or p[1].norm_x >= 75) else 1,
                p[1].norm_y,
                p[0],
            ),
        )
        keep_indices = {idx for idx, _ in unlabeled_sorted[:4]}
        deduped = [x for idx, x in enumerate(deduped) if (not x.is_unlabeled_icon) or (idx in keep_indices)]

    return _render_grouped_xml_v2(
        items=deduped,
        raw_text=raw_text,
        has_active_input=has_active_input,
        has_scrollable=has_scrollable,
        unlabeled_icon_count=total_unlabeled,
        screen_w=screen_w,
        screen_h=screen_h,
        max_items=max_items,
        max_label_len=max_label_len,
        excluded_NormKeys=excluded_NormKeys,
        runtime_slim=runtime_slim,
    )


def fuse_ocr_into_grouped_xml(
    real_l1_elements: Sequence[GroupedUiElement],
    ocr_boxes: Sequence[OcrBox],
    existing_raw_text: str = "",
    screen_w: int = 960,
    screen_h: int = 2142,
    excluded_NormKeys: Optional[Set[str] | Sequence[str]] = None,
    scrim_norm_y_range: Optional[Tuple[int, int]] = None,
    max_items: int = RUNTIME_MAX_ITEMS,
    max_label_len: int = 512,
) -> GroupedPrunedScreen:
    """
    Pure-geometric OCR + L1 fusion into Grouped XML vNext (1:1 parity with `PrunerV3.fuseOcrIntoGroupedXml`).
    Zero Activity regexes, zero business CTA regexes; uses `round()` for norm coords and shared vNext renderer.
    """
    safe_w = max(1, screen_w)
    safe_h = max(1, screen_h)
    has_scrim_modal = scrim_norm_y_range is not None
    has_cjk = (
        _has_cjk(existing_raw_text)
        or any(_has_cjk(n.label) for n in real_l1_elements)
        or any(_has_cjk(o.label) for o in ocr_boxes)
    )
    close_lbl = "关闭" if has_cjk else "Close"
    raw_items: List[GroupedUiElement] = []
    l1_centers: List[Tuple[int, int]] = []
    ocr_text_parts: List[str] = []

    for n in real_l1_elements:
        lbl = truncate_label(clean_str(n.label), max_label_len)
        if not lbl:
            continue
        b = n.bounds
        cx = (b[0] + b[2]) // 2
        cy = (b[1] + b[3]) // 2
        nx = min(99, max(0, round(cx * 100 / safe_w)))
        ny = min(99, max(0, round(cy * 100 / safe_h)))
        l1_centers.append((cx, cy))
        st = "disabled" if not n.enabled else ("text" if not n.clickable else (n.state or ("icon" if lbl in ("关闭", "Close") else "")))
        raw_items.append(
            GroupedUiElement(
                id=0,
                label=lbl,
                state=st,
                bounds=b,
                vis_bounds=b,
                center=(cx, cy),
                norm_x=nx,
                norm_y=ny,
                clickable=n.clickable,
                editable=n.editable,
                enabled=n.enabled,
                is_hint=n.is_hint,
                is_unlabeled_icon=n.is_unlabeled_icon,
                in_modal=has_scrim_modal or n.in_modal,
                card_group=0,
            )
        )

    for o in ocr_boxes:
        raw_lbl = clean_str(o.label)
        if not raw_lbl:
            continue
        ocr_text_parts.append(raw_lbl)
        b = o.bounds
        cx = (b[0] + b[2]) // 2
        cy = (b[1] + b[3]) // 2
        nx = min(99, max(0, round(cx * 100 / safe_w)))
        ny = min(99, max(0, round(cy * 100 / safe_h)))

        is_cross = raw_lbl in ("×", "✕", "X", "x", "⊗")
        at_close_pos = (nx >= 75 and ny <= 36) or (38 <= nx <= 62 and ny >= 56)
        norm_lbl = close_lbl if (is_cross and at_close_pos) else raw_lbl
        is_cross_close = is_cross and at_close_pos

        if len(norm_lbl) == 1 and not SINGLE_CHAR_KEEP_RE.match(norm_lbl):
            continue
        if has_scrim_modal and not is_cross_close:
            if ny < scrim_norm_y_range[0] or ny > scrim_norm_y_range[1]:
                continue
        if any(abs(lcx - cx) <= 32 and abs(lcy - cy) <= 28 for lcx, lcy in l1_centers):
            continue

        raw_items.append(
            GroupedUiElement(
                id=0,
                label=truncate_label(norm_lbl, max_label_len),
                state="icon" if is_cross_close else "",
                bounds=b,
                vis_bounds=b,
                center=(cx, cy),
                norm_x=nx,
                norm_y=ny,
                clickable=True,
                editable=False,
                enabled=True,
                is_hint=False,
                is_unlabeled_icon=False,
                in_modal=has_scrim_modal,
                card_group=0,
            )
        )

    merged_raw = " ".join(p for p in (existing_raw_text.strip(), " ".join(ocr_text_parts).strip()) if p)
    return _render_grouped_xml_v2(
        items=raw_items,
        raw_text=merged_raw,
        has_active_input=any(n.editable for n in real_l1_elements),
        has_scrollable=True,
        unlabeled_icon_count=0,
        screen_w=safe_w,
        screen_h=safe_h,
        max_items=max_items,
        max_label_len=max_label_len,
        excluded_NormKeys=excluded_NormKeys,
        runtime_slim=True,
    )


def xml_str_to_raw_tree(xml_text: str) -> Optional[RawXmlNode]:
    try:
        root_el = ET.fromstring(xml_text)
    except ET.ParseError:
        return None

    seq = 1

    def _conv(el: ET.Element, win_idx: int = 0) -> Optional[RawXmlNode]:
        nonlocal seq
        my_id = seq
        seq += 1
        if el.tag == "hierarchy":
            ch_nodes = [c for i, sub in enumerate(el) if (c := _conv(sub, i)) is not None]
            return RawXmlNode(cls="hierarchy", seq_id=my_id, children=ch_nodes)
        if el.tag != "node":
            return None
        a = el.attrib
        disp_id = a.get("display-id", "")
        if disp_id and disp_id != "0":
            return None
        cls = a.get("class") or ""
        txt = a.get("text") or ""
        hint = a.get("hint") or ""
        is_hint = (not txt and bool(hint)) or (bool(txt) and txt == hint)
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
            seq_id=my_id,
            forced_modal=a.get("forced-modal") == "true",
            children=[c for sub in el if (c := _conv(sub, win_idx)) is not None],
        )

    return _conv(root_el)


def prune_xml_grouped(
    xml_text: str,
    screen_w: int = 960,
    screen_h: int = 2142,
    max_items: int = 64,
    max_label_len: int = 512,
    excluded_NormKeys: Optional[Set[str] | Sequence[str]] = None,
    runtime_slim: bool = True,
    ime_top_px: Optional[int] = 0,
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
        ime_top_px=ime_top_px,
    )
