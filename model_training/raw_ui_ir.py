#!/usr/bin/env python3
"""
Canonical Raw UI Intermediate Representation (`raw_ui_ir_v1`) & Single-Source Grouped-XML Renderer.

Persists compact gzipped JSONL snapshots (`RawUiSnapshot`) carrying raw accessibility trees,
optional OCR boxes, IME / modal / exclusion state, structured history events, and raw ground-truth
actions so ANY open corpus (AndroidControl, RealMobile, MobileBench-v2, on-device D0.1 runs) can
be deterministically re-rendered through `pruner_grouped_xml.py` + `commander_protocol.py`
without re-downloading 50 GB+ of upstream TFRecords/XMLs whenever compression evolves.
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import inspect
import json
import os
import re
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import commander_protocol as cp  # noqa: E402
import protocol_v2 as pv2  # noqa: E402
import pruner_grouped_xml as pgx  # noqa: E402
import t3a_formatter as t3a  # noqa: E402
from pruner_grouped_xml import (  # noqa: E402
    GroupedPrunedScreen,
    GroupedUiElement,
    RawXmlNode,
    box_area,
    box_iou,
    parse_bounds,
    prune_tree_grouped_xml,
)

RAW_UI_IR_SCHEMA = "raw_ui_ir_v1"

_PRIVATE_USE_RE = re.compile(r"[\ue000-\uf8ff\U000f0000-\U0010ffff]")
_ROOT_BOUNDS_RE = re.compile(r'bounds="\[0,0\]\[(\d+),(\d+)\]"')
_PKG_ATTR_RE = re.compile(r'package="([^"]+)"')
_NORM_CAND_RE = re.compile(r"[^\u4e00-\u9fa5A-Za-z0-9]")

FORBIDDEN_COMMIT_KWS: Tuple[str, ...] = (
    "提交订单", "立即支付", "确认支付", "免密支付", "打白条", "确认付款", "立即付款",
    "去付款", "立即购买并支付", "一键开通并支付", "先用后付", "极速付款", "指纹支付",
    "立即打车", "确认呼叫", "呼叫快车", "呼叫专车", "立即叫车", "确认叫车", "确认用车",
    "追加车型", "准备出发", "免拼购买", "直接拼成", "立即预订", "确认预订",
    "place order", "pay now", "confirm payment", "submit order", "complete purchase",
    "delete account", "permanently delete", "注销账号", "删除账号",
)


def is_forbidden_commit_text(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    low = s.lower()
    return any(kw in low or kw in s for kw in FORBIDDEN_COMMIT_KWS)


def get_gxml_schema_version() -> str:
    """Returns active Grouped-XML schema version from `pruner_grouped_xml`."""
    return str(getattr(pgx, "SCHEMA_VERSION", "gxml_v2"))


def compute_pruner_hash() -> str:
    """Short deterministic SHA-256 digest delegating to `pruner_grouped_xml.get_pruner_hash()`."""
    fn = getattr(pgx, "get_pruner_hash", None)
    if callable(fn):
        return str(fn())
    p = HERE / "pruner_grouped_xml.py"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.is_file() else "unknown"


def get_prompt_hash(is_purchase: bool = False) -> str:
    """Short deterministic SHA-256 digest of the active Commander XML system prompt."""
    prompt_txt = cp.commander_xml_system_prompt(is_purchase=is_purchase)
    return hashlib.sha256(prompt_txt.encode("utf-8")).hexdigest()[:12]


def est_tok(s: str) -> int:
    """
    Pure integer token estimator matching Grouped XML vNext Kotlin/Python parity spec:
      `est_tok(s) = (72 * non_ascii + 28 * ascii_alpha + 78 * other + 50) // 100`
    """
    fn = getattr(pgx, "est_tok", None)
    if callable(fn):
        return int(fn(s))
    non_ascii = 0
    ascii_alpha = 0
    for ch in s:
        code = ord(ch)
        if code > 127:
            non_ascii += 1
        elif (65 <= code <= 90) or (97 <= code <= 122):
            ascii_alpha += 1
    other = len(s) - non_ascii - ascii_alpha
    return (72 * non_ascii + 28 * ascii_alpha + 78 * other + 50) // 100


# ---------------------------------------------------------------------------
# Compact Serializable `RawXmlNode` <-> Dict Helpers
# ---------------------------------------------------------------------------


def _raw_xml_node_field_names() -> Set[str]:
    return {f.name for f in dataclasses.fields(RawXmlNode)}


def raw_xml_node_to_dict(
    node: Optional[RawXmlNode],
    *,
    _depth: int = 0,
    _max_depth: int = 48,
    _seen: Optional[Set[int]] = None,
) -> Optional[Dict[str, Any]]:
    """Serializes a `RawXmlNode` tree into a minimal dict omitting default values (cycle- & depth-safe)."""
    if node is None or _depth > _max_depth:
        return None
    if _seen is None:
        _seen = set()
    nid = id(node)
    if nid in _seen:
        return None
    _seen.add(nid)
    d: Dict[str, Any] = {}
    if node.pkg:
        d["pkg"] = node.pkg
    if node.cls:
        d["cls"] = node.cls
    if node.resource_id:
        d["resource_id"] = node.resource_id
    if node.text:
        d["text"] = node.text
    if node.content_desc:
        d["content_desc"] = node.content_desc
    if node.bounds is not None:
        d["bounds"] = [int(node.bounds[0]), int(node.bounds[1]), int(node.bounds[2]), int(node.bounds[3])]
    if node.clickable:
        d["clickable"] = True
    if node.long_clickable:
        d["long_clickable"] = True
    if node.checkable:
        d["checkable"] = True
    if node.checked:
        d["checked"] = True
    if node.editable:
        d["editable"] = True
    if node.focused:
        d["focused"] = True
    if node.selected:
        d["selected"] = True
    if node.scrollable:
        d["scrollable"] = True
    if node.is_hint:
        d["is_hint"] = True
    if not node.enabled:
        d["enabled"] = False
    if node.window_layer:
        d["window_layer"] = int(node.window_layer)
    if getattr(node, "forced_modal", False):
        d["forced_modal"] = True
    if node.children and _depth < _max_depth:
        ch_dicts = []
        for ch in node.children:
            cd = raw_xml_node_to_dict(ch, _depth=_depth + 1, _max_depth=_max_depth, _seen=_seen)
            if cd is not None:
                ch_dicts.append(cd)
        if ch_dicts:
            d["children"] = ch_dicts
    return d


def dict_to_raw_xml_node(
    d: Optional[Dict[str, Any]],
    *,
    _depth: int = 0,
    _max_depth: int = 48,
) -> Optional[RawXmlNode]:
    """Reconstructs a `RawXmlNode` tree from `raw_xml_node_to_dict` output (depth-safe)."""
    if not isinstance(d, dict) or _depth > _max_depth:
        return None
    raw_b = d.get("bounds")
    bounds: Optional[Tuple[int, int, int, int]] = None
    if isinstance(raw_b, (list, tuple)) and len(raw_b) == 4:
        bounds = (int(raw_b[0]), int(raw_b[1]), int(raw_b[2]), int(raw_b[3]))

    supported = _raw_xml_node_field_names()
    children_nodes: List[RawXmlNode] = []
    if _depth < _max_depth:
        for raw_ch in (d.get("children") or []):
            ch = dict_to_raw_xml_node(raw_ch, _depth=_depth + 1, _max_depth=_max_depth)
            if ch is not None:
                children_nodes.append(ch)
    kwargs: Dict[str, Any] = {
        "pkg": str(d.get("pkg") or ""),
        "cls": str(d.get("cls") or ""),
        "resource_id": str(d.get("resource_id") or ""),
        "text": str(d.get("text") or ""),
        "content_desc": str(d.get("content_desc") or ""),
        "bounds": bounds,
        "clickable": bool(d.get("clickable", False)),
        "long_clickable": bool(d.get("long_clickable", False)),
        "checkable": bool(d.get("checkable", False)),
        "checked": bool(d.get("checked", False)),
        "editable": bool(d.get("editable", False)),
        "focused": bool(d.get("focused", False)),
        "selected": bool(d.get("selected", False)),
        "scrollable": bool(d.get("scrollable", False)),
        "is_hint": bool(d.get("is_hint", False)),
        "enabled": bool(d.get("enabled", True)),
        "window_layer": int(d.get("window_layer", 0)),
        "children": children_nodes,
    }
    if "forced_modal" in supported:
        kwargs["forced_modal"] = bool(d.get("forced_modal", False))
    node = RawXmlNode(**kwargs)
    if "forced_modal" not in supported and bool(d.get("forced_modal", False)):
        setattr(node, "forced_modal", True)
    return node


def _tree_has_forced_modal(node: Optional[RawXmlNode], *, _depth: int = 0, _max_depth: int = 48) -> bool:
    if node is None or _depth > _max_depth:
        return False
    if getattr(node, "forced_modal", False):
        return True
    return any(_tree_has_forced_modal(ch, _depth=_depth + 1, _max_depth=_max_depth) for ch in node.children)


# ---------------------------------------------------------------------------
# Versioned `RawUiSnapshot` Schema & Gzip JSONL Persistence
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class RawUiSnapshot:
    source: str
    episode_id: str
    step_idx: int
    goal: str
    screen_w: int = 1080
    screen_h: int = 2400
    act_short: str = "AppActivity"
    pkg: str = ""
    ime_top_px: int = 0
    forced_modal: bool = False
    raw_tree: Optional[Dict[str, Any]] = None
    ocr_boxes: List[str] = dataclasses.field(default_factory=list)
    excluded: List[str] = dataclasses.field(default_factory=list)
    gt_action_raw: Dict[str, Any] = dataclasses.field(default_factory=dict)
    history_raw: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)
    schema: str = RAW_UI_IR_SCHEMA

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "source": self.source,
            "episode_id": self.episode_id,
            "step_idx": int(self.step_idx),
            "goal": self.goal,
            "screen_w": int(self.screen_w),
            "screen_h": int(self.screen_h),
            "act_short": self.act_short,
            "pkg": self.pkg,
            "ime_top_px": int(self.ime_top_px or 0),
            "forced_modal": bool(self.forced_modal),
            "raw_tree": self.raw_tree,
            "ocr_boxes": list(self.ocr_boxes),
            "excluded": list(self.excluded),
            "gt_action_raw": dict(self.gt_action_raw),
            "history_raw": list(self.history_raw),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RawUiSnapshot":
        return cls(
            schema=str(d.get("schema") or RAW_UI_IR_SCHEMA),
            source=str(d.get("source") or ""),
            episode_id=str(d.get("episode_id") or ""),
            step_idx=int(d.get("step_idx") or 0),
            goal=str(d.get("goal") or ""),
            screen_w=int(d.get("screen_w") or 1080),
            screen_h=int(d.get("screen_h") or 2400),
            act_short=str(d.get("act_short") or "AppActivity"),
            pkg=str(d.get("pkg") or ""),
            ime_top_px=int(d.get("ime_top_px") or 0),
            forced_modal=bool(d.get("forced_modal", False)),
            raw_tree=d.get("raw_tree"),
            ocr_boxes=[str(x) for x in (d.get("ocr_boxes") or [])],
            excluded=[str(x) for x in (d.get("excluded") or [])],
            gt_action_raw=dict(d.get("gt_action_raw") or {}),
            history_raw=[dict(e) for e in (d.get("history_raw") or []) if isinstance(e, dict)],
            metadata=dict(d.get("metadata") or {}),
        )


def write_snapshots_gz(path: Path | str, snapshots: Iterable[RawUiSnapshot], compresslevel: int = 6) -> int:
    """Atomically writes a stream of `RawUiSnapshot` rows to a gzipped JSONL file."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    count = 0
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=compresslevel) as gz:
        for snap in snapshots:
            gz.write(json.dumps(snap.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    os.replace(tmp, dst)
    return count


def iter_snapshots_gz(path: Path | str) -> Iterator[RawUiSnapshot]:
    """Streams `RawUiSnapshot` instances from a `.jsonl.gz` (or plain `.jsonl`) file."""
    src = Path(path)
    if not src.is_file():
        return
    raw_head = src.read_bytes()[:2]
    opener = gzip.open if raw_head == b"\x1f\x8b" else open
    with opener(src, "rt", encoding="utf-8") as f:  # type: ignore[operator]
        for ln in f:
            s = ln.strip()
            if s:
                yield RawUiSnapshot.from_dict(json.loads(s))


# ---------------------------------------------------------------------------
# Pure-Python AndroidControl Forest Protobuf Decoder
# ---------------------------------------------------------------------------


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
    out: List[int] = []
    pos, n = 0, len(buf)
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
    elif (1 << 31) <= v < (1 << 32):
        v -= 1 << 32
    return int(v)


def ac_forest_to_raw_tree(forest_bytes: bytes) -> Tuple[Optional[RawXmlNode], int, int, str]:
    """Decodes an AndroidControl/AndroidWorld `AndroidAccessibilityForest` proto blob into `(RawXmlNode, w, h, fg_pkg)`.

    Sorts windows ascending by `window.layer` (proto field 4) so later sibling = higher Z-order,
    respects proto3 `false` defaults for `is_visible_to_user` (23) and `is_enabled` (16), and
    preserves each window's real package name (never overwriting systemui windows with `fg_pkg`).
    """
    forest = _parse_proto(forest_bytes)
    win_roots: List[RawXmlNode] = []
    max_w, max_h = 1080, 2400
    fg_pkg = ""

    # Pre-parse windows so we can compute screen dimensions and sort bottom-to-top by window.layer.
    parsed_windows: List[Tuple[int, int, Dict[int, List[Any]], Optional[Tuple[int, int, int, int]], bool]] = []
    for orig_idx, w_bytes in enumerate(forest.get(1, [])):
        w = _parse_proto(w_bytes)
        w_bounds: Optional[Tuple[int, int, int, int]] = None
        if 1 in w:
            wb = _parse_proto(w[1][0])
            wl = _to_signed32(wb.get(1, [0])[0])
            wt = _to_signed32(wb.get(2, [0])[0])
            wr = _to_signed32(wb.get(3, [0])[0])
            wbot = _to_signed32(wb.get(4, [0])[0])
            if wr > wl and wbot > wt:
                w_bounds = (wl, wt, wr, wbot)
            if 320 <= wr <= 3000 and 480 <= wbot <= 4000:
                max_w = max(max_w, wr)
                max_h = max(max_h, wbot)
        w_layer = _to_signed32(w.get(4, [0])[0])
        is_active = bool(w.get(8, [0])[0])
        parsed_windows.append((w_layer, orig_idx, w, w_bounds, is_active))

    # Ascending by window.layer (later sibling = higher Z-order); stable tie-break by orig_idx.
    parsed_windows.sort(key=lambda item: (item[0], item[1]))

    for w_layer, _orig_idx, w, w_bounds, is_active in parsed_windows:
        if 11 not in w:
            continue
        tree = _parse_proto(w[11][0])
        node_blobs = tree.get(1, [])
        if not node_blobs:
            continue

        parsed_nodes: List[Optional[RawXmlNode]] = [None] * len(node_blobs)
        child_id_lists: List[List[int]] = [[] for _ in range(len(node_blobs))]
        visible_flags: List[bool] = [False] * len(node_blobs)
        win_pkg = ""

        for idx, nb in enumerate(node_blobs):
            nd = _parse_proto(nb)
            is_vis = bool(nd.get(23, [0])[0])
            visible_flags[idx] = is_vis
            b_tuple: Optional[Tuple[int, int, int, int]] = None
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
            if pkg and not win_pkg:
                win_pkg = pkg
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
                enabled=bool(nd.get(16, [0])[0]),
                window_layer=w_layer,
            )

        if win_pkg:
            low_wp = win_pkg.lower()
            if "systemui" not in low_wp and "inputmethod" not in low_wp and ".ime" not in low_wp:
                w_is_large = (
                    w_bounds is not None
                    and (w_bounds[2] - w_bounds[0]) * (w_bounds[3] - w_bounds[1]) * 2 >= max_w * max_h
                )
                if not fg_pkg or is_active or w_is_large:
                    fg_pkg = win_pkg

        # Identify candidate roots (nodes never referenced as a visible child) and wire a strictly
        # cycle-free, depth-bounded tree via iterative BFS/DFS so malformed cyclic or ultra-deep
        # WebView/a11y trees can never trigger RecursionError downstream.
        referenced: Set[int] = set()
        for idx, node_obj in enumerate(parsed_nodes):
            if node_obj is None or not visible_flags[idx]:
                continue
            for cid in child_id_lists[idx]:
                if 0 <= cid < len(parsed_nodes) and cid != idx and visible_flags[cid]:
                    referenced.add(cid)

        root_indices = [
            idx
            for idx, node_obj in enumerate(parsed_nodes)
            if idx not in referenced and node_obj is not None and visible_flags[idx]
        ]
        if not root_indices:
            # Pure cycle with no unreferenced root: seed from first visible node
            root_indices = [
                idx for idx, node_obj in enumerate(parsed_nodes) if node_obj is not None and visible_flags[idx]
            ][:1]

        visited_tree: Set[int] = set()
        built_roots: List[RawXmlNode] = []
        max_tree_depth = 36
        for r_idx in root_indices:
            if r_idx in visited_tree:
                continue
            r_node = parsed_nodes[r_idx]
            if r_node is None:
                continue
            visited_tree.add(r_idx)
            built_roots.append(r_node)
            stack: List[Tuple[int, int]] = [(r_idx, 0)]
            while stack:
                cur_idx, cur_d = stack.pop()
                if cur_d >= max_tree_depth:
                    continue
                cur_node = parsed_nodes[cur_idx]
                if cur_node is None:
                    continue
                next_children: List[Tuple[int, int]] = []
                for cid in child_id_lists[cur_idx]:
                    if (
                        0 <= cid < len(parsed_nodes)
                        and cid != cur_idx
                        and visible_flags[cid]
                        and cid not in visited_tree
                    ):
                        ch_obj = parsed_nodes[cid]
                        if ch_obj is not None:
                            visited_tree.add(cid)
                            cur_node.children.append(ch_obj)
                            next_children.append((cid, cur_d + 1))
                for item in reversed(next_children):
                    stack.append(item)

        if len(built_roots) == 1:
            if not built_roots[0].pkg and win_pkg:
                built_roots[0].pkg = win_pkg
            win_roots.append(built_roots[0])
        elif len(built_roots) > 1:
            root_pkg = next((r.pkg for r in built_roots if r.pkg), "") or win_pkg
            win_roots.append(
                RawXmlNode(
                    pkg=root_pkg,
                    cls="android.widget.FrameLayout",
                    bounds=w_bounds or (0, 0, max_w, max_h),
                    window_layer=w_layer,
                    children=built_roots,
                )
            )

    if not win_roots:
        return None, max_w, max_h, fg_pkg
    return RawXmlNode(cls="hierarchy", children=win_roots), max_w, max_h, fg_pkg


def infer_act_short_from_pkg(pkg: str, fallback: str = "AppActivity") -> str:
    """Pure structural fallback activity short name derived solely from package name (zero business heuristics)."""
    p = (pkg or "").strip()
    if not p:
        return fallback
    low = p.lower()
    if "launcher" in low or low.endswith(".home"):
        return "LauncherActivity"
    tail = p.split(".")[-1].strip()
    if not tail:
        return fallback
    clean = re.sub(r"[^A-Za-z0-9]", "", tail)
    if not clean:
        return fallback
    return clean[0].upper() + clean[1:] + "Activity"


# ---------------------------------------------------------------------------
# Converters -> `RawUiSnapshot`
# ---------------------------------------------------------------------------


def ac_forest_to_raw_snapshot(
    forest_bytes: bytes,
    *,
    episode_id: str,
    step_idx: int,
    goal: str,
    gt_action_raw: Optional[Dict[str, Any]] = None,
    history_raw: Sequence[Dict[str, Any]] = (),
    source: str = "android_control",
    act_short: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> RawUiSnapshot:
    """Converts an AndroidControl `AndroidAccessibilityForest` proto blob into a canonical `RawUiSnapshot`."""
    raw_root, sw, sh, fg_pkg = ac_forest_to_raw_tree(forest_bytes)
    act = (act_short or "").strip() or infer_act_short_from_pkg(fg_pkg)
    return RawUiSnapshot(
        source=source,
        episode_id=episode_id,
        step_idx=int(step_idx),
        goal=(goal or "").strip(),
        screen_w=sw,
        screen_h=sh,
        act_short=act,
        pkg=fg_pkg,
        ime_top_px=0,
        forced_modal=_tree_has_forced_modal(raw_root),
        raw_tree=raw_xml_node_to_dict(raw_root),
        ocr_boxes=[],
        excluded=[],
        gt_action_raw=dict(gt_action_raw or {}),
        history_raw=[dict(e) for e in history_raw],
        metadata=dict(metadata or {}),
    )


def _xml_str_to_raw_tree_with_modal(xml_text: str) -> Optional[RawXmlNode]:
    """Parses uiautomator XML into `RawXmlNode`, preserving `forced-modal="true"` even on legacy pruner versions."""
    try:
        root_el = ET.fromstring(xml_text)
    except ET.ParseError:
        return None

    supported = _raw_xml_node_field_names()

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
        forced_modal = a.get("forced-modal") == "true"
        kwargs: Dict[str, Any] = {
            "pkg": a.get("package") or "",
            "cls": cls,
            "resource_id": a.get("resource-id") or "",
            "text": txt or hint,
            "content_desc": a.get("content-desc") or "",
            "bounds": parse_bounds(a.get("bounds", "")),
            "clickable": a.get("clickable") == "true",
            "long_clickable": a.get("long-clickable") == "true",
            "checkable": a.get("checkable") == "true",
            "checked": a.get("checked") == "true",
            "editable": ("EditText" in cls) or (a.get("editable") == "true"),
            "focused": a.get("focused") == "true",
            "selected": a.get("selected") == "true",
            "scrollable": a.get("scrollable") == "true",
            "is_hint": is_hint,
            "enabled": a.get("enabled", "true") != "false",
            "window_layer": win_idx,
            "children": [c for sub in el if (c := _conv(sub, win_idx)) is not None],
        }
        if "forced_modal" in supported:
            kwargs["forced_modal"] = forced_modal
        node = RawXmlNode(**kwargs)
        if "forced_modal" not in supported and forced_modal:
            setattr(node, "forced_modal", True)
        return node

    return _conv(root_el)


def xml_str_to_raw_snapshot(
    xml_input: str | bytes | Path,
    *,
    episode_id: str,
    step_idx: int,
    goal: str,
    source: str = "xml",
    obs_raw: Optional[Dict[str, Any]] = None,
    gt_action_raw: Optional[Dict[str, Any]] = None,
    history_raw: Sequence[Dict[str, Any]] = (),
    screen_w: int = 0,
    screen_h: int = 0,
    act_short: str = "",
    pkg: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> RawUiSnapshot:
    """Converts a uiautomator `.xml` / `.xml.gz` (string, bytes, or Path) + optional D0.1 `obs.raw` to `RawUiSnapshot`."""
    if isinstance(xml_input, Path):
        raw_bytes = xml_input.read_bytes()
        xml_str = gzip.decompress(raw_bytes).decode("utf-8", errors="ignore") if raw_bytes[:2] == b"\x1f\x8b" else raw_bytes.decode("utf-8", errors="ignore")
    elif isinstance(xml_input, bytes):
        xml_str = gzip.decompress(xml_input).decode("utf-8", errors="ignore") if xml_input[:2] == b"\x1f\x8b" else xml_input.decode("utf-8", errors="ignore")
    else:
        xml_str = str(xml_input or "")

    raw_meta = obs_raw if isinstance(obs_raw, dict) else {}
    sw = int(screen_w or raw_meta.get("screen_w") or 0)
    sh = int(screen_h or raw_meta.get("screen_h") or 0)
    if sw <= 0 or sh <= 0:
        m_b = _ROOT_BOUNDS_RE.search(xml_str[:1500])
        if m_b:
            sw = sw or int(m_b.group(1))
            sh = sh or int(m_b.group(2))
    sw = sw or 1080
    sh = sh or 2400

    fg_pkg = (pkg or "").strip()
    if not fg_pkg:
        pkgs = [p for p in _PKG_ATTR_RE.findall(xml_str[:4000]) if p not in ("android", "com.android.systemui")]
        if pkgs:
            fg_pkg = pkgs[0]

    raw_root = _xml_str_to_raw_tree_with_modal(xml_str)
    ime_top_px = int(raw_meta.get("ime_top_px") or 0)
    excluded = [str(x) for x in (raw_meta.get("excluded") or []) if str(x).strip()]
    ocr_boxes: List[Any] = []
    for item in (raw_meta.get("ocr") or raw_meta.get("ocr_boxes") or []):
        if isinstance(item, dict):
            ocr_boxes.append(dict(item))
        elif isinstance(item, str) and item.strip():
            ocr_boxes.append(item)
    forced_modal = _tree_has_forced_modal(raw_root) or (str(raw_meta.get("render_path") or "") == "grouped_overlay")

    act = (act_short or "").strip().split(".")[-1] or infer_act_short_from_pkg(fg_pkg)
    meta_out = dict(metadata or {})
    if raw_meta.get("render_path"):
        meta_out.setdefault("render_path", str(raw_meta["render_path"]))
    if raw_meta.get("scrim_norm_y_top") is not None and raw_meta.get("scrim_norm_y_bottom") is not None:
        meta_out.setdefault("scrim_norm_y_top", int(raw_meta["scrim_norm_y_top"]))
        meta_out.setdefault("scrim_norm_y_bottom", int(raw_meta["scrim_norm_y_bottom"]))

    return RawUiSnapshot(
        source=source,
        episode_id=episode_id,
        step_idx=int(step_idx),
        goal=(goal or "").strip(),
        screen_w=sw,
        screen_h=sh,
        act_short=act,
        pkg=fg_pkg,
        ime_top_px=ime_top_px,
        forced_modal=forced_modal,
        raw_tree=raw_xml_node_to_dict(raw_root),
        ocr_boxes=ocr_boxes,
        excluded=excluded,
        gt_action_raw=dict(gt_action_raw or {}),
        history_raw=[dict(e) for e in history_raw],
        metadata=meta_out,
    )


# ---------------------------------------------------------------------------
# Pruned-Element Grounding & Pure-Geometric Equivalent Alt Mining
# ---------------------------------------------------------------------------


def match_point_to_grouped_element(
    pruned: GroupedPrunedScreen,
    px: int,
    py: int,
    *,
    max_area_ratio: float = 0.32,
    prefer_editable: bool = False,
) -> Optional[int]:
    """Maps raw screen tap `(px, py)` to the tightest valid clickable/editable `GroupedUiElement` ID."""
    if px < 0 or py < 0 or not pruned.elements:
        return None
    screen_area = max(1, pruned.screen_w * pruned.screen_h)
    max_area = int(screen_area * max_area_ratio)

    candidates: List[Tuple[int, int, int]] = []
    for idx, el in pruned.elements.items():
        if el.state in ("disabled", "text", "excluded"):
            continue
        if not (el.clickable or (prefer_editable and (el.editable or el.state in ("input", "hint")))):
            continue
        area = box_area(el.vis_bounds)
        if area <= 0 or area > max_area:
            continue
        x1, y1, x2, y2 = el.vis_bounds
        if (x1 - 8) <= px <= (x2 + 8) and (y1 - 8) <= py <= (y2 + 8):
            if prefer_editable:
                tier = 0 if (el.editable or el.state in ("input", "hint")) else 1
            else:
                tier = 0 if (not el.is_unlabeled_icon and el.label) else 1
            candidates.append((tier, area, idx))
    if candidates:
        candidates.sort(key=lambda t: (t[0], t[1], t[2]))
        return candidates[0][2]

    best_idx: Optional[int] = None
    best_dist = 26 * 26
    for idx, el in pruned.elements.items():
        if el.state in ("disabled", "text", "excluded"):
            continue
        if not (el.clickable or (prefer_editable and (el.editable or el.state in ("input", "hint")))):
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


def find_input_element_id(pruned: GroupedPrunedScreen) -> int:
    """Finds the best editable/input element ID on a pruned screen (prefers focused/active input)."""
    for idx, el in pruned.elements.items():
        if el.state == "input":
            return idx
    for idx, el in pruned.elements.items():
        if el.state == "hint" or el.editable:
            return idx
    for idx, el in pruned.elements.items():
        if el.clickable and any(k in el.label.lower() for k in ("search", "edit", "enter ", "搜索", "输入", "查找")):
            return idx
    return 0


def mine_grouped_geometric_alts(
    pruned: GroupedPrunedScreen,
    gt_id: int,
    action: str = "click_id",
    *,
    max_alts: int = 4,
    max_norm_area: float = 0.45,
) -> List[int]:
    """
    Mines geometrically equivalent `GroupedUiElement` IDs for `click_id` / `long_press`
    (handles wrapper/text/icon overlapping elements without false positives on giant containers
    or distinct sibling buttons).

    An element `other` (`idx != gt_id`) qualifies iff:
      - Both `gt` and `other` have normalized area `< max_norm_area` (default `0.45`),
      - `other` is clickable, not `:disabled`/`:excluded`/`:text`, not unlabeled icon, not forbidden commit,
      - `IoU(gt, other) >= 0.70`, OR tight parent/child containment:
        `(center_gt inside other OR center_other inside gt)`
        AND `inter >= 0.85 * min(area_gt, area_other)`
        AND `max(area_gt / area_other, area_other / area_gt) <= 2.5`.
    """
    act = (action or "").strip().lower()
    if act not in ("click_id", "long_press") or max_alts <= 0:
        return []
    gt_el = pruned.elements.get(int(gt_id))
    if gt_el is None:
        return []
    screen_area = float(max(1, pruned.screen_w * pruned.screen_h))
    gt_b = gt_el.vis_bounds
    area_gt = float(box_area(gt_b))
    if area_gt <= 0.0 or (area_gt / screen_area) >= max_norm_area:
        return []
    gt_cx = (gt_b[0] + gt_b[2]) / 2.0
    gt_cy = (gt_b[1] + gt_b[3]) / 2.0

    cands: List[Tuple[float, float, int]] = []
    for idx, el in pruned.elements.items():
        if idx == int(gt_id):
            continue
        if not el.clickable or el.state in ("disabled", "excluded", "text") or el.is_unlabeled_icon:
            continue
        if is_forbidden_commit_text(el.label):
            continue
        ob = el.vis_bounds
        area_o = float(box_area(ob))
        if area_o <= 0.0 or (area_o / screen_area) >= max_norm_area:
            continue

        ix1 = max(gt_b[0], ob[0])
        iy1 = max(gt_b[1], ob[1])
        ix2 = min(gt_b[2], ob[2])
        iy2 = min(gt_b[3], ob[3])
        if ix2 <= ix1 or iy2 <= iy1:
            continue

        inter = float((ix2 - ix1) * (iy2 - iy1))
        iou = box_iou(gt_b, ob)
        o_cx = (ob[0] + ob[2]) / 2.0
        o_cy = (ob[1] + ob[3]) / 2.0
        gt_in_o = (ob[0] <= gt_cx <= ob[2]) and (ob[1] <= gt_cy <= ob[3])
        o_in_gt = (gt_b[0] <= o_cx <= gt_b[2]) and (gt_b[1] <= o_cy <= gt_b[3])
        min_a = min(area_gt, area_o)
        max_a = max(area_gt, area_o)
        tight_contain = (gt_in_o or o_in_gt) and (inter >= 0.85 * min_a) and ((max_a / min_a) <= 2.5)
        if iou >= 0.70 or tight_contain:
            cands.append((abs(area_o - area_gt), -iou, idx))

    cands.sort(key=lambda t: (t[0], t[1], t[2]))
    return [idx for _, _, idx in cands[:max_alts]]


# ---------------------------------------------------------------------------
# Canonical Pruner Invocation & `v1compat` Renderer
# ---------------------------------------------------------------------------


def _call_prune_tree(
    raw_root: Optional[RawXmlNode],
    *,
    screen_w: int,
    screen_h: int,
    excluded_norm_keys: Optional[Set[str]],
    ime_top_px: int,
    runtime_slim: bool,
) -> GroupedPrunedScreen:
    """Calls `prune_tree_grouped_xml` passing `ime_top_px` when supported by the pruner signature."""
    sig = inspect.signature(prune_tree_grouped_xml)
    kwargs: Dict[str, Any] = {
        "screen_w": screen_w,
        "screen_h": screen_h,
        "excluded_NormKeys": excluded_norm_keys,
        "runtime_slim": runtime_slim,
    }
    if "ime_top_px" in sig.parameters:
        kwargs["ime_top_px"] = int(ime_top_px or 0)
    return prune_tree_grouped_xml(raw_root, **kwargs)


def _to_pgx_ocr_boxes(raw_boxes: Sequence[Any]) -> List[Any]:
    ocr_cls = getattr(pgx, "OcrBox", None)
    parse_fn = getattr(pgx, "parse_ocr_boxes", None)
    if ocr_cls is None:
        return []
    out: List[Any] = []
    str_entries: List[str] = []
    for entry in raw_boxes:
        if isinstance(entry, ocr_cls):
            out.append(entry)
        elif isinstance(entry, str):
            str_entries.append(entry)
        elif isinstance(entry, dict):
            lbl = str(entry.get("label") or entry.get("text") or "").strip()
            b = entry.get("bounds")
            if lbl and isinstance(b, (list, tuple)) and len(b) == 4:
                try:
                    x1, y1, x2, y2 = (int(v) for v in b)
                    if x2 > x1 and y2 > y1:
                        out.append(ocr_cls(label=lbl, bounds=(x1, y1, x2, y2)))
                except (TypeError, ValueError):
                    pass
    if str_entries and callable(parse_fn):
        out.extend(parse_fn(str_entries))
    return out


def _maybe_fuse_ocr(
    pruned: GroupedPrunedScreen,
    snapshot: RawUiSnapshot,
    excluded_norm_keys: Optional[Set[str]],
) -> GroupedPrunedScreen:
    if not snapshot.ocr_boxes:
        return pruned
    fuse_fn = getattr(pgx, "fuse_ocr_into_grouped_xml", None)
    if not callable(fuse_fn):
        return pruned
    ocr_boxes = _to_pgx_ocr_boxes(snapshot.ocr_boxes)
    if not ocr_boxes:
        return pruned
    real_l1 = [el for el in pruned.elements.values() if not el.is_unlabeled_icon]
    smeta = snapshot.metadata or {}
    scrim_range: Optional[Tuple[int, int]] = None
    if smeta.get("scrim_norm_y_top") is not None and smeta.get("scrim_norm_y_bottom") is not None:
        scrim_range = (int(smeta["scrim_norm_y_top"]), int(smeta["scrim_norm_y_bottom"]))
    return fuse_fn(
        real_l1_elements=real_l1,
        ocr_boxes=ocr_boxes,
        existing_raw_text=pruned.raw_text,
        screen_w=snapshot.screen_w,
        screen_h=snapshot.screen_h,
        excluded_NormKeys=excluded_norm_keys,
        scrim_norm_y_range=scrim_range,
    )


def _is_scrollable_screen(pruned: GroupedPrunedScreen) -> bool:
    """Requires visible `<list scroll>` (gxml_v2) or `<list scrollable=\"true\">` (v1) in the rendered prompt."""
    return bool(
        "<list scroll>" in pruned.xml_text
        or '<list scrollable="true">' in pruned.xml_text
    )


def _xml_fp(pruned: GroupedPrunedScreen) -> str:
    norm = re.sub(r"\[\d+(?::[a-z_]+)?\]", "[]", pruned.xml_text)
    return re.sub(r"\s+", " ", norm).strip()


def _map_gt_action_to_commander(
    gt_raw: Dict[str, Any],
    pruned: GroupedPrunedScreen,
    *,
    include_unlabeled_click: bool = False,
) -> Tuple[Optional[str], Optional[Dict[str, Any]], List[int], bool]:
    """
    Maps a raw action dict (`AndroidControl` / `RealMobile` / native Commander) onto a pruned screen.
    Returns `(assistant_json, label_dict, acceptable_alt_ids, has_active_input_override)`.
    """
    has_input_flag = pruned.has_active_input
    if not isinstance(gt_raw, dict) or not gt_raw:
        return None, None, [], has_input_flag

    raw_act = str(gt_raw.get("action") or gt_raw.get("action_type") or gt_raw.get("func") or "").strip().lower()
    if not raw_act or raw_act == "wait":
        return None, None, [], has_input_flag

    if raw_act in ("click", "click_id", "tap", "long_press", "longpress", "longtap"):
        cmd_act = "long_press" if raw_act in ("long_press", "longpress", "longtap") else "click_id"
        hit_id: Optional[int] = None
        if gt_raw.get("id") is not None:
            try:
                cand_id = int(gt_raw["id"])
                if cand_id in pruned.elements:
                    hit_id = cand_id
            except (TypeError, ValueError):
                hit_id = None
        if hit_id is None and gt_raw.get("x") is not None and gt_raw.get("y") is not None:
            hit_id = match_point_to_grouped_element(pruned, int(gt_raw["x"]), int(gt_raw["y"]))
        if hit_id is None or hit_id not in pruned.elements:
            return None, None, [], has_input_flag
        el = pruned.elements[hit_id]
        if (not include_unlabeled_click and el.is_unlabeled_icon) or el.state in ("disabled", "excluded", "text"):
            return None, None, [], has_input_flag
        if is_forbidden_commit_text(el.label) or _PRIVATE_USE_RE.search(el.label):
            return None, None, [], has_input_flag
        if len(el.label.strip()) < 1:
            return None, None, [], has_input_flag
        if el.state in ("input", "hint") or el.editable:
            has_input_flag = False
        js = cp.format_commander_json(cmd_act, id_val=hit_id, label=el.label)
        alt_ids = mine_grouped_geometric_alts(pruned, hit_id, action=cmd_act)
        return js, json.loads(js), alt_ids, has_input_flag

    if raw_act in ("input_text", "type", "search"):
        txt = str(gt_raw.get("text") or "").strip()
        if not txt or _PRIVATE_USE_RE.search(txt):
            return None, None, [], has_input_flag
        in_id = 0
        if gt_raw.get("id") is not None:
            try:
                cand_id = int(gt_raw["id"])
                if cand_id == 0 or cand_id in pruned.elements:
                    in_id = cand_id
            except (TypeError, ValueError):
                in_id = 0
        if in_id == 0 and gt_raw.get("x") is not None and gt_raw.get("y") is not None:
            cand = match_point_to_grouped_element(pruned, int(gt_raw["x"]), int(gt_raw["y"]), prefer_editable=True)
            if cand is not None:
                in_id = cand
        if in_id == 0:
            in_id = find_input_element_id(pruned)
        if in_id > 0:
            el_in = pruned.elements.get(in_id)
            if not el_in or el_in.state in ("disabled", "excluded") or is_forbidden_commit_text(el_in.label):
                return None, None, [], has_input_flag
        elif not pruned.has_active_input:
            return None, None, [], has_input_flag
        sub = False if gt_raw.get("submit") is False else None
        js = cp.format_commander_json("type", id_val=in_id, text=txt, submit=sub)
        return js, json.loads(js), [], has_input_flag

    if raw_act in ("scroll", "swipe"):
        s_dir = str(gt_raw.get("direction") or "down").strip().lower()
        if s_dir not in ("up", "down", "left", "right"):
            return None, None, [], has_input_flag
        if s_dir in ("up", "down") and not _is_scrollable_screen(pruned):
            return None, None, [], has_input_flag
        js = cp.format_commander_json("scroll", direction=s_dir)
        return js, json.loads(js), [], has_input_flag

    if raw_act in ("navigate_back", "back"):
        js = cp.format_commander_json("back")
        return js, json.loads(js), [], has_input_flag

    if raw_act in ("navigate_home", "home"):
        js = cp.format_commander_json("home")
        return js, json.loads(js), [], has_input_flag

    if raw_act in ("open_app", "open"):
        app_name = str(gt_raw.get("app_name") or gt_raw.get("text") or gt_raw.get("app") or "").strip()
        if not app_name or _PRIVATE_USE_RE.search(app_name):
            return None, None, [], has_input_flag
        js = cp.format_commander_json("open", text=app_name)
        return js, json.loads(js), [], has_input_flag

    if raw_act in ("answer", "speak"):
        ans = re.sub(r"\s+", " ", str(gt_raw.get("text") or "").strip())
        if not ans or _PRIVATE_USE_RE.search(ans):
            return None, None, [], has_input_flag
        js = cp.format_commander_json("answer", text=ans)
        return js, json.loads(js), [], has_input_flag

    if raw_act == "note":
        memo = re.sub(r"\s+", " ", str(gt_raw.get("text") or "").strip())
        if not memo or _PRIVATE_USE_RE.search(memo):
            return None, None, [], has_input_flag
        js = cp.format_commander_json("note", text=memo)
        return js, json.loads(js), [], has_input_flag

    if raw_act in ("terminate", "status", "complete", "finish"):
        raw_st = str(gt_raw.get("status") or gt_raw.get("goal_status") or "done").strip().lower()
        status = "fail" if raw_st in ("fail", "infeasible", "impossible", "error") else "done"
        js = cp.format_commander_json("terminate", status=status)
        return js, json.loads(js), [], has_input_flag

    return None, None, [], has_input_flag


def render_snapshot_to_v1compat(
    snapshot: RawUiSnapshot,
    *,
    runtime_slim: bool = True,
    history_window: int = pv2.DEFAULT_HISTORY_WINDOW,
    is_purchase: bool = False,
    home_address: str = "",
    include_unlabeled_click: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Renders any `RawUiSnapshot` through canonical `pruner_grouped_xml` + `commander_protocol` (`v1compat`)
    + `protocol_v2.render_history_v1compat` (exact Kotlin `HistoryRenderer` window=6 + `×N` folding).

    Returns a packaged dict with `system`, `user`, `assistant`, `label`, `acceptable_alt_ids`,
    `acceptable_alts`, `pruned`, `xml_fp`, `history_text`, `schema_version`, `pruner_hash`,
    `est_tokens`, `prompt_chars`, or `None` if `gt_action_raw` cannot be cleanly grounded.
    """
    raw_root = dict_to_raw_xml_node(snapshot.raw_tree)
    excl_keys: Optional[Set[str]] = {str(s) for s in snapshot.excluded if str(s).strip()} or None

    pruned = _call_prune_tree(
        raw_root,
        screen_w=snapshot.screen_w,
        screen_h=snapshot.screen_h,
        excluded_norm_keys=excl_keys,
        ime_top_px=snapshot.ime_top_px,
        runtime_slim=runtime_slim,
    )
    pruned = _maybe_fuse_ocr(pruned, snapshot, excluded_norm_keys=excl_keys)

    assistant_json, label_obj, alt_ids, has_input_flag = _map_gt_action_to_commander(
        snapshot.gt_action_raw,
        pruned,
        include_unlabeled_click=include_unlabeled_click,
    )
    if assistant_json is None or label_obj is None:
        return None

    history_text = pv2.render_history_v1compat(
        snapshot.history_raw,
        current_subgoal_idx=0,
        window=history_window,
    )
    user_prompt = cp.build_commander_xml_user_prompt(
        goal=snapshot.goal,
        xml_tree_text=pruned.xml_text,
        elem_count=len(pruned.elements),
        history_text=history_text,
        activity=snapshot.act_short or infer_act_short_from_pkg(snapshot.pkg),
        home_address=home_address,
        excluded_candidates=snapshot.excluded or None,
        has_active_input=has_input_flag,
        raw_text=pruned.raw_text,
    )
    system_prompt = cp.commander_xml_system_prompt(is_purchase=is_purchase)

    act_name = str(label_obj.get("action") or "")
    acceptable_alts: List[Dict[str, Any]] = []
    if act_name in ("click_id", "long_press"):
        for aid in alt_ids:
            el_a = pruned.elements.get(aid)
            if el_a is not None:
                acceptable_alts.append({"action": act_name, "id": int(aid), "label": el_a.label[:16].strip()})

    return {
        "system": system_prompt,
        "user": user_prompt,
        "assistant": assistant_json,
        "label": label_obj,
        "acceptable_alt_ids": alt_ids,
        "acceptable_alts": acceptable_alts,
        "pruned": pruned,
        "xml_fp": _xml_fp(pruned),
        "history_text": history_text,
        "schema_version": get_gxml_schema_version(),
        "pruner_hash": compute_pruner_hash(),
        "prompt_hash": get_prompt_hash(is_purchase=is_purchase),
        "est_tokens": est_tok(pruned.xml_text),
        "prompt_chars": len(user_prompt),
    }


# ---------------------------------------------------------------------------
# Controlled Single-Variable T3A Shell + 0-Based `gxml_v2` UI Renderer (`t3a_gxml_v2`)
# ---------------------------------------------------------------------------

T3A_GXML_UI_FORMAT = "t3a_gxml_v2"

_LEGACY_ZH_HIST_PATTERNS: Tuple[Tuple[re.Pattern[str], Any], ...] = (
    (re.compile(r"^打开应用「(.*)」$"), lambda m: f'Opened the "{m.group(1)}" app.'),
    (re.compile(r"^点击「(.*)」$"), lambda m: f'Tapped "{m.group(1)}".'),
    (re.compile(r"^长按「(.*)」$"), lambda m: f'Long-pressed "{m.group(1)}".'),
    (re.compile(r"^输入「(.*)」$"), lambda m: f'Typed "{m.group(1)}".'),
    (re.compile(r"^视觉点击「(.*)」$"), lambda m: f'Tapped "{m.group(1)}".'),
    (re.compile(r"^记录「(.*)」$"), lambda m: f'Noted "{m.group(1)}".'),
    (re.compile(r"^回答「(.*)」$"), lambda m: f'Answered "{m.group(1)}".'),
)
_LEGACY_ZH_HIST_EXACT: Dict[str, str] = {
    "向下滑动页面": "Scrolled down to view more content.",
    "向上滑动页面": "Scrolled up to view previous content.",
    "向左滑动页面": "Scrolled left.",
    "向右滑动页面": "Scrolled right.",
    "返回上一页": "Navigated back to the previous screen.",
    "返回桌面": "Navigated back to the home screen.",
    "等待": "Waited for the screen to update.",
    "操作页面": "Interacted with the screen.",
}


def _clean_t3a_step_instruction(raw_instr: str) -> str:
    s = re.sub(r"\s+", " ", (raw_instr or "").strip())
    if len(s) < 6 or len(s) > 220:
        return ""
    if _PRIVATE_USE_RE.search(s):
        return ""
    return s[0].upper() + s[1:]


def _trim_reason_snippet(raw: str, max_len: int) -> str:
    """Word-boundary trim and quote sanitization for synthetic T3A Reason/Summary snippets."""
    s = re.sub(r"\s+", " ", (raw or "").strip())
    if not s:
        return ""
    s = s.replace('"', "'")
    if len(s) > max_len:
        cut = s[:max_len].rstrip()
        sp = cut.rfind(" ")
        if sp >= int(max_len * 0.6):
            cut = cut[:sp].rstrip(" ,;:-")
        else:
            cut = cut.rstrip(" ,;:-")
        s = cut
    standalone_q = [m.start() for m in re.finditer(r"(?<!\w)'|'(?!\w)", s)]
    if len(standalone_q) % 2 == 1:
        idx = standalone_q[-1]
        s = (s[:idx] + s[idx + 1 :]).strip()
    return s


def build_t3a_reason_and_summary(
    action_dict: Dict[str, Any],
    goal: str,
    step_instr: str = "",
    target_label: str = "",
) -> Tuple[str, str]:
    """Produces concise, grounded English `(reason, one_line_summary)` matching official T3A style."""
    atype = str(action_dict.get("action_type") or "").strip().lower()
    instr = _clean_t3a_step_instruction(step_instr)
    goal_snip = _trim_reason_snippet(goal, 180)
    lbl_snip = _trim_reason_snippet(target_label, 120)

    if atype == "click":
        idx = action_dict["index"]
        lbl = lbl_snip or f"UI element {idx}"
        reason = (
            f'To make progress toward "{goal_snip}", I should tap "{lbl}" (UI element {idx}).'
            if not instr
            else f'{instr.rstrip(".")}, so I will tap "{lbl}" (UI element {idx}).'
        )
        summary = f'Tapped "{lbl}" (element {idx}) and the screen updated.'
        return reason, summary

    if atype == "long_press":
        idx = action_dict["index"]
        lbl = lbl_snip or f"UI element {idx}"
        reason = (
            f'Long-pressing "{lbl}" (UI element {idx}) opens the required context options.'
            if not instr
            else f'{instr.rstrip(".")}, so I will long-press "{lbl}" (UI element {idx}).'
        )
        summary = f'Long-pressed "{lbl}" (element {idx}) to reveal options.'
        return reason, summary

    if atype == "input_text":
        idx = action_dict["index"]
        txt_raw = str(action_dict.get("text") or "")
        txt_snip = _trim_reason_snippet(txt_raw, 120)
        txt_sum = _trim_reason_snippet(txt_raw, 80)
        lbl = lbl_snip or f"input field {idx}"
        reason = (
            f'I need to enter "{txt_snip}" into "{lbl}" (UI element {idx}) to continue the task.'
            if not instr
            else f'{instr.rstrip(".")}, so I will type "{txt_snip}" into element {idx}.'
        )
        summary = f'Typed "{txt_sum}" into "{lbl}" (element {idx}).'
        return reason, summary

    if atype == "scroll":
        direction = str(action_dict.get("direction") or "down")
        reason = (
            f"The target content is not visible yet, so I should scroll {direction} to reveal more items."
            if not instr
            else f'{instr.rstrip(".")}, so I will scroll {direction}.'
        )
        summary = f"Scrolled {direction} to view additional content on the screen."
        return reason, summary

    if atype == "open_app":
        app = _trim_reason_snippet(str(action_dict.get("app_name") or ""), 80)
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

    if atype == "wait":
        reason = "The screen needs a moment to finish updating, so I should wait."
        summary = "Waited for the screen to update."
        return reason, summary

    if atype == "keyboard_enter":
        reason = "I should press Enter to submit the current input."
        summary = "Pressed the Enter key."
        return reason, summary

    if atype == "answer":
        ans_raw = str(action_dict.get("text") or "")
        ans_snip = _trim_reason_snippet(ans_raw, 120)
        ans_sum = _trim_reason_snippet(ans_raw, 80)
        reason = f'I have the information requested by the user, so I will answer "{ans_snip}".'
        summary = f'Answered the user: "{ans_sum}".'
        return reason, summary

    if atype == "status":
        st = str(action_dict.get("goal_status") or "complete").strip().lower()
        if st == "complete":
            reason = f'All required steps for "{goal_snip}" have been carried out and the current screen reflects the desired result.'
            summary = "Confirmed the goal is complete."
        else:
            reason = "The requested goal cannot be completed given the current device state and available information."
            summary = "Marked the task as infeasible."
        return reason, summary

    return "Performing the next step toward the user goal.", "Completed the step."


def _history_raw_to_t3a_lines(history_raw: Sequence[Dict[str, Any]]) -> List[str]:
    """Converts structured `RawUiSnapshot.history_raw` events into clean English T3A history lines."""
    lines: List[str] = []
    for ev in history_raw:
        if not isinstance(ev, dict):
            continue
        raw_desc = str(ev.get("desc") or "").strip()
        if not raw_desc:
            continue
        desc = _LEGACY_ZH_HIST_EXACT.get(raw_desc)
        if desc is None:
            desc = raw_desc
            for rx, builder in _LEGACY_ZH_HIST_PATTERNS:
                m = rx.match(raw_desc)
                if m:
                    desc = builder(m)
                    break
        outcome = str(ev.get("outcome") or "").strip().upper()
        suffix = ""
        if outcome == "UNCHANGED":
            suffix = " (no change on screen)"
        elif outcome == "FAILED":
            suffix = " (action failed)"
        lines.append(f"Step {len(lines) + 1}: {desc}{suffix}")
    return lines


def mine_t3a_gxml_geometric_alts(
    pruned: GroupedPrunedScreen,
    gt_idx_0based: int,
    action_type: str = "click",
    *,
    max_alts: int = 4,
    max_norm_area: float = 0.45,
) -> List[Dict[str, Any]]:
    """
    Mines geometrically equivalent 0-based `gxml_v2` alternatives for T3A `click` / `long_press`
    using the `max_norm_area=0.45` guard (never returns giant containers or `gt_idx_0based`).
    """
    act = str(action_type or "").strip().lower()
    if act not in ("click", "long_press") or max_alts <= 0:
        return []
    n_elems = len(pruned.elements)
    if not (0 <= int(gt_idx_0based) < n_elems):
        return []
    cmd_act = "long_press" if act == "long_press" else "click_id"
    alt_ids_1based = mine_grouped_geometric_alts(
        pruned,
        int(gt_idx_0based) + 1,
        action=cmd_act,
        max_alts=max_alts,
        max_norm_area=max_norm_area,
    )
    alts: List[Dict[str, Any]] = []
    for aid_1 in alt_ids_1based:
        aid_0 = int(aid_1) - 1
        if 0 <= aid_0 < n_elems and aid_0 != int(gt_idx_0based):
            alts.append({"action_type": act, "index": aid_0})
    return alts


def _map_gt_action_to_t3a_gxml(
    gt_raw: Dict[str, Any],
    pruned: GroupedPrunedScreen,
    gxml_elements: Sequence[GroupedUiElement],
    *,
    include_unlabeled_click: bool = False,
) -> Tuple[Optional[Dict[str, Any]], str, List[Dict[str, Any]]]:
    """
    Maps a raw action dict (`AndroidControl` / `RealMobile` / T3A / Commander) onto a 0-based
    `gxml_v2` element list (`0 <= index < len(gxml_elements)`).
    Returns `(t3a_action_dict, target_label, acceptable_alts_0based)`.
    """
    if not isinstance(gt_raw, dict) or not gt_raw:
        return None, "", []

    n_elems = len(gxml_elements)
    raw_act = str(gt_raw.get("action_type") or gt_raw.get("action") or gt_raw.get("func") or "").strip().lower()
    if not raw_act:
        return None, "", []

    if raw_act in ("click", "click_id", "tap", "long_press", "longpress", "longtap"):
        t3a_act = "long_press" if raw_act in ("long_press", "longpress", "longtap") else "click"
        hit_id_1based: Optional[int] = None
        if gt_raw.get("index") is not None and not isinstance(gt_raw.get("index"), bool):
            try:
                cand_0 = int(gt_raw["index"])
                if 0 <= cand_0 < n_elems:
                    hit_id_1based = cand_0 + 1
            except (TypeError, ValueError):
                hit_id_1based = None
        if hit_id_1based is None and gt_raw.get("id") is not None and not isinstance(gt_raw.get("id"), bool):
            try:
                cand_1 = int(gt_raw["id"])
                if cand_1 in pruned.elements:
                    hit_id_1based = cand_1
            except (TypeError, ValueError):
                hit_id_1based = None
        if hit_id_1based is None and gt_raw.get("x") is not None and gt_raw.get("y") is not None:
            hit_id_1based = match_point_to_grouped_element(pruned, int(gt_raw["x"]), int(gt_raw["y"]))
        if hit_id_1based is None or hit_id_1based not in pruned.elements:
            return None, "", []
        idx_0based = hit_id_1based - 1
        if not (0 <= idx_0based < n_elems):
            return None, "", []
        el = gxml_elements[idx_0based]
        if (not include_unlabeled_click and el.is_unlabeled_icon) or el.state in ("disabled", "excluded", "text"):
            return None, "", []
        if is_forbidden_commit_text(el.label) or _PRIVATE_USE_RE.search(el.label) or len(el.label.strip()) < 1:
            return None, "", []
        alts = mine_t3a_gxml_geometric_alts(pruned, idx_0based, action_type=t3a_act, max_norm_area=0.45)
        return {"action_type": t3a_act, "index": int(idx_0based)}, el.label, alts

    if raw_act in ("input_text", "type", "search"):
        txt = str(gt_raw.get("text") or "").strip()
        if not txt or _PRIVATE_USE_RE.search(txt):
            return None, "", []
        in_id_1based: Optional[int] = None
        if gt_raw.get("index") is not None and not isinstance(gt_raw.get("index"), bool):
            try:
                cand_0 = int(gt_raw["index"])
                if 0 <= cand_0 < n_elems:
                    in_id_1based = cand_0 + 1
            except (TypeError, ValueError):
                in_id_1based = None
        if in_id_1based is None and gt_raw.get("id") is not None and not isinstance(gt_raw.get("id"), bool):
            try:
                cand_1 = int(gt_raw["id"])
                if cand_1 > 0 and cand_1 in pruned.elements:
                    in_id_1based = cand_1
            except (TypeError, ValueError):
                in_id_1based = None
        if in_id_1based is None and gt_raw.get("x") is not None and gt_raw.get("y") is not None:
            cand = match_point_to_grouped_element(pruned, int(gt_raw["x"]), int(gt_raw["y"]), prefer_editable=True)
            if cand is not None:
                in_id_1based = cand
        if in_id_1based is None:
            cand_in = find_input_element_id(pruned)
            if cand_in > 0:
                in_id_1based = cand_in
        if in_id_1based is None or in_id_1based not in pruned.elements:
            return None, "", []
        idx_0based = in_id_1based - 1
        if not (0 <= idx_0based < n_elems):
            return None, "", []
        el_in = gxml_elements[idx_0based]
        if el_in.state in ("disabled", "excluded") or is_forbidden_commit_text(el_in.label):
            return None, "", []
        return {"action_type": "input_text", "text": txt, "index": int(idx_0based)}, el_in.label, []

    if raw_act in ("scroll", "swipe"):
        s_dir = str(gt_raw.get("direction") or "down").strip().lower()
        if s_dir not in ("up", "down", "left", "right"):
            return None, "", []
        if s_dir in ("up", "down") and not _is_scrollable_screen(pruned):
            return None, "", []
        return {"action_type": "scroll", "direction": s_dir}, "", []

    if raw_act in ("navigate_back", "back"):
        return {"action_type": "navigate_back"}, "", []

    if raw_act in ("navigate_home", "home"):
        return {"action_type": "navigate_home"}, "", []

    if raw_act in ("open_app", "open"):
        app_name = str(gt_raw.get("app_name") or gt_raw.get("text") or gt_raw.get("app") or "").strip()
        if not app_name or _PRIVATE_USE_RE.search(app_name):
            return None, "", []
        return {"action_type": "open_app", "app_name": app_name}, "", []

    if raw_act == "wait":
        return {"action_type": "wait"}, "", []

    if raw_act == "keyboard_enter":
        return {"action_type": "keyboard_enter"}, "", []

    if raw_act in ("answer", "speak"):
        ans = re.sub(r"\s+", " ", str(gt_raw.get("text") or "").strip())
        if not ans or _PRIVATE_USE_RE.search(ans):
            return None, "", []
        return {"action_type": "answer", "text": ans}, "", []

    if raw_act in ("terminate", "status", "complete", "finish"):
        raw_st = str(gt_raw.get("goal_status") or gt_raw.get("status") or "complete").strip().lower()
        goal_status = "infeasible" if raw_st in ("fail", "failed", "infeasible", "impossible", "error") else "complete"
        return {"action_type": "status", "goal_status": goal_status}, "", []

    return None, "", []


def render_snapshot_to_t3a_gxml(
    snapshot: RawUiSnapshot,
    *,
    history_lines: Optional[Sequence[str]] = None,
    runtime_slim: bool = True,
    include_unlabeled_click: bool = False,
    pruned_override: Optional[GroupedPrunedScreen] = None,
) -> Optional[Dict[str, Any]]:
    """
    Renders a `RawUiSnapshot` into the controlled single-variable `t3a_gxml_v2` format:
      - Verbatim official AndroidWorld `t3a.T3A` outer shell (`build_t3a_action_prompt`, no system prompt)
      - 0-based `gxml_v2` compressed UI (`format_gxml_v2_for_t3a`, strictly `[0]..[N-1]`, ZERO off-by-one)
      - Official T3A assistant target `Reason: ...\nAction: {"action_type": ...}` with 0-based indices
      - Geometric `acceptable_alts` (0-based, `max_norm_area=0.45`) stored in BOTH `label` & return dict.

    100% byte-identical to `T3AGroupedXmlAgent` in AndroidWorld evaluation.
    """
    if pruned_override is not None:
        pruned = pruned_override
    else:
        raw_root = dict_to_raw_xml_node(snapshot.raw_tree)
        excl_keys: Optional[Set[str]] = {str(s) for s in snapshot.excluded if str(s).strip()} or None
        pruned = _call_prune_tree(
            raw_root,
            screen_w=snapshot.screen_w,
            screen_h=snapshot.screen_h,
            excluded_norm_keys=excl_keys,
            ime_top_px=snapshot.ime_top_px,
            runtime_slim=runtime_slim,
        )
        pruned = _maybe_fuse_ocr(pruned, snapshot, excluded_norm_keys=excl_keys)

    gxml_0based_text, gxml_elements = t3a.format_gxml_v2_for_t3a(pruned)
    action_dict, target_label, acceptable_alts = _map_gt_action_to_t3a_gxml(
        snapshot.gt_action_raw,
        pruned,
        gxml_elements,
        include_unlabeled_click=include_unlabeled_click,
    )
    if action_dict is None:
        return None

    step_instr = str((snapshot.gt_action_raw or {}).get("step_instruction") or "")
    reason, one_line_summary = build_t3a_reason_and_summary(
        action_dict,
        snapshot.goal,
        step_instr=step_instr,
        target_label=target_label,
    )
    eff_history = list(history_lines) if history_lines is not None else _history_raw_to_t3a_lines(snapshot.history_raw)
    user_prompt = t3a.build_t3a_action_prompt(
        goal=snapshot.goal,
        history=eff_history,
        ui_elements_description=gxml_0based_text,
    )
    action_json_str = json.dumps(action_dict, ensure_ascii=False)
    assistant_text = f"Reason: {reason}\nAction: {action_json_str}"

    label_obj: Dict[str, Any] = dict(action_dict)
    if action_dict["action_type"] in ("click", "long_press"):
        label_obj["acceptable_alts"] = list(acceptable_alts)

    valid_indices = list(range(len(gxml_elements)))
    index_labels = {str(i): el.label for i, el in enumerate(gxml_elements)}

    return {
        "user": user_prompt,
        "assistant": assistant_text,
        "action_dict": action_dict,
        "action_json": action_json_str,
        "reason": reason,
        "summary": one_line_summary,
        "label": label_obj,
        "acceptable_alts": acceptable_alts,
        "valid_indices": valid_indices,
        "index_labels": index_labels,
        "gxml_0based_text": gxml_0based_text,
        "gxml_elements": gxml_elements,
        "pruned": pruned,
        "xml_fp": _xml_fp(pruned),
        "history_lines": eff_history,
        "ui_format": T3A_GXML_UI_FORMAT,
        "schema_version": get_gxml_schema_version(),
        "pruner_hash": compute_pruner_hash(),
        "prompt_hash": t3a.get_t3a_prompt_hash(),
        "est_tokens": est_tok(gxml_0based_text),
        "prompt_chars": len(user_prompt),
    }
