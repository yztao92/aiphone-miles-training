#!/usr/bin/env python3
"""
1:1 Byte-Parity AndroidWorld Official T3A Formatter & AndroidControl Forest Decoder.

Reproduces `bench/global_eval/vendor/android_world/android_world/agents/t3a.py`,
`representation_utils.py`, and `m3a_utils.py` in pure Python with ZERO external dependencies
(so it works identically across local Mac, Colab, GCP, and Miles Docker containers).

Strict parity guarantees (verified by `test_miles_global_dataset.py` against vendor files):
  - `PROMPT_PREFIX`, `GUIDANCE`, `ACTION_SELECTION_PROMPT_TEMPLATE`, `SUMMARIZATION_PROMPT_TEMPLATE`
    match official `android_world/agents/t3a.py` verbatim.
  - `UIElement.__str__()` and `BoundingBox.__str__()` match `representation_utils.py` verbatim.
  - `validate_ui_element()` and `parse_reason_action_output()` match `m3a_utils.py` verbatim.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from pruner_grouped_xml import GroupedPrunedScreen, GroupedUiElement  # noqa: E402


# ---------------------------------------------------------------------------
# Verbatim Official T3A Prompt Templates (`android_world/agents/t3a.py`)
# ---------------------------------------------------------------------------

PROMPT_PREFIX = (
    'You are an agent who can operate an Android phone on behalf of a user.'
    " Based on user's goal/request, you may\n"
    '- Answer back if the request/goal is a question (or a chat message), like'
    ' user asks "What is my schedule for today?".\n'
    '- Complete some tasks described in the requests/goals by performing'
    ' actions (step by step) on the phone.\n\n'
    'When given a user request, you will try to complete it step by step. At'
    ' each step, a list of descriptions for most UI elements on the'
    ' current screen will be given to you (each element can be specified by an'
    ' index), together with a history of what you have done in previous steps.'
    ' Based on these pieces of information and the goal, you must choose to'
    ' perform one of the action in the following list (action description'
    ' followed by the JSON format) by outputing the action in the correct JSON'
    ' format.\n'
    '- If you think the task has been completed, finish the task by using the'
    ' status action with complete as goal_status:'
    ' `{{"action_type": "status", "goal_status": "complete"}}`\n'
    '- If you think the task is not'
    " feasible (including cases like you don't have enough information or can"
    ' not perform some necessary actions), finish by using the `status` action'
    ' with infeasible as goal_status:'
    ' `{{"action_type": "status", "goal_status": "infeasible"}}`\n'
    "- Answer user's question:"
    ' `{{"action_type": "answer", "text": "<answer_text>"}}`\n'
    '- Click/tap on a UI element (specified by its index) on the screen:'
    ' `{{"action_type": "click", "index": <target_index>}}`.\n'
    '- Long press on a UI element (specified by its index) on the screen:'
    ' `{{"action_type": "long_press", "index": <target_index>}}`.\n'
    '- Type text into an editable text field (specified by its index), this'
    ' action contains clicking the text field, typing in the text and pressing'
    ' the enter, so no need to click on the target field to start:'
    ' `{{"action_type": "input_text", "text": <text_input>, "index":'
    ' <target_index>}}`\n'
    '- Press the Enter key: `{{"action_type": "keyboard_enter"}}`\n'
    '- Navigate to the home screen: `{{"action_type": "navigate_home"}}`\n'
    '- Navigate back: `{{"action_type": "navigate_back"}}`\n'
    '- Scroll the screen or a scrollable UI element in one of the four'
    ' directions, use the same numeric index as above if you want to scroll a'
    ' specific UI element, leave it empty when scroll the whole screen:'
    ' `{{"action_type": "scroll", "direction": <up, down, left, right>,'
    ' "index": <optional_target_index>}}`\n'
    '- Open an app (nothing will happen if the app is not installed):'
    ' `{{"action_type": "open_app", "app_name": <name>}}`\n'
    '- Wait for the screen to update: `{{"action_type": "wait"}}`\n'
)

GUIDANCE = (
    'Here are some useful guidelines you need to follow:\n'
    'General\n'
    '- Usually there will be multiple ways to complete a task, pick the'
    ' easiest one. Also when something does not work as expected (due'
    ' to various reasons), sometimes a simple retry can solve the problem,'
    " but if it doesn't (you can see that from the history), try to"
    ' switch to other solutions.\n'
    '- Sometimes you may need to navigate the phone to gather information'
    ' needed to complete the task, for example if user asks'
    ' "what is my schedule tomorrow", then you may want to open the calendar'
    ' app (using the `open_app` action), look up information there, answer'
    " user's question (using the `answer` action) and finish (using"
    ' the `status` action with complete as goal_status).\n'
    '- For requests that are questions (or chat messages), remember to use'
    ' the `answer` action to reply to user explicitly before finish!'
    ' Merely displaying the answer on the screen is NOT sufficient (unless'
    ' the goal is something like "show me ...").\n'
    '- If the desired state is already achieved (e.g., enabling Wi-Fi when'
    " it's already on), you can just complete the task.\n"
    'Action Related\n'
    '- Use the `open_app` action whenever you want to open an app'
    ' (nothing will happen if the app is not installed), do not use the'
    ' app drawer to open an app unless all other ways have failed.\n'
    '- Use the `input_text` action whenever you want to type'
    ' something (including password) instead of clicking characters on the'
    ' keyboard one by one. Sometimes there is some default text in the text'
    ' field you want to type in, remember to delete them before typing.\n'
    '- For `click`, `long_press` and `input_text`, the index parameter you'
    ' pick must be VISIBLE in the screenshot and also in the UI element'
    ' list given to you (some elements in the list may NOT be visible on'
    ' the screen so you can not interact with them).\n'
    '- Consider exploring the screen by using the `scroll`'
    ' action with different directions to reveal additional content.\n'
    '- The direction parameter for the `scroll` action can be confusing'
    " sometimes as it's opposite to swipe, for example, to view content at the"
    ' bottom, the `scroll` direction should be set to "down". It has been'
    ' observed that you have difficulties in choosing the correct direction, so'
    ' if one does not work, try the opposite as well.\n'
    'Text Related Operations\n'
    '- Normally to select some text on the screen: <i> Enter text selection'
    ' mode by long pressing the area where the text is, then some of the words'
    ' near the long press point will be selected (highlighted with two pointers'
    ' indicating the range) and usually a text selection bar will also appear'
    ' with options like `copy`, `paste`, `select all`, etc.'
    ' <ii> Select the exact text you need. Usually the text selected from the'
    ' previous step is NOT the one you want, you need to adjust the'
    ' range by dragging the two pointers. If you want to select all text in'
    ' the text field, simply click the `select all` button in the bar.\n'
    "- At this point, you don't have the ability to drag something around the"
    ' screen, so in general you can not select arbitrary text.\n'
    '- To delete some text: the most traditional way is to place the cursor'
    ' at the right place and use the backspace button in the keyboard to'
    ' delete the characters one by one (can long press the backspace to'
    ' accelerate if there are many to delete). Another approach is to first'
    ' select the text you want to delete, then click the backspace button'
    ' in the keyboard.\n'
    '- To copy some text: first select the exact text you want to copy, which'
    ' usually also brings up the text selection bar, then click the `copy`'
    ' button in bar.\n'
    '- To paste text into a text box, first long press the'
    ' text box, then usually the text selection bar will appear with a'
    ' `paste` button in it.\n'
    '- When typing into a text field, sometimes an auto-complete dropdown'
    ' list will appear. This usually indicating this is a enum field and you'
    ' should try to select the best match by clicking the corresponding one'
    ' in the list.\n'
)

ACTION_SELECTION_PROMPT_TEMPLATE = (
    PROMPT_PREFIX
    + '\nThe current user goal/request is: {goal}'
    + '\n\nHere is a history of what you have done so far:\n{history}'
    + '\n\nHere is a list of descriptions for some UI elements on the current'
    ' screen:\n{ui_elements_description}\n'
    + GUIDANCE
    + '{additional_guidelines}'
    + '\n\nNow output an action from the above list in the correct JSON format,'
    ' following the reason why you do that. Your answer should look like:\n'
    'Reason: ...\nAction: {{"action_type":...}}\n\n'
    'Your Answer:\n'
)

SUMMARIZATION_PROMPT_TEMPLATE = (
    PROMPT_PREFIX
    + '\nThe (overall) user goal/request is:{goal}\n'
    'Now I want you to summerize the latest step based on the action you'
    ' pick with the reason and descriptions for the before and after (the'
    ' action) screenshots.\n'
    'Here is the description for the before'
    ' screenshot:\n{before_elements}\n'
    'Here is the description for the after screenshot:\n{after_elements}\n'
    'This is the action you picked: {action}\n'
    'Based on the reason: {reason}\n\n'
    '\nBy comparing the descriptions for the two screenshots and the action'
    ' performed, give a brief summary of this step.'
    ' This summary will be added to action history and used in future action'
    ' selection, so try to include essential information you think that will'
    ' be most useful for future action selection like'
    ' what you intended to do, why, if it worked as expected, if not'
    ' what might be the reason (be critical, the action/reason might not be'
    ' correct), what should/should not be done next and so on. Some more'
    ' rules/tips you should follow:\n'
    '- Keep it short and in one line.\n'
    "- Some actions (like `answer`, `wait`) don't involve screen change,"
    ' you can just assume they work as expected.\n'
    '- Given this summary will be added into action history, it can be used as'
    ' memory to include information that needs to be remembered, or shared'
    ' between different apps.\n\n'
    'Summary of this step: '
)

VALID_T3A_ACTION_TYPES = frozenset({
    "click",
    "long_press",
    "input_text",
    "keyboard_enter",
    "navigate_home",
    "navigate_back",
    "scroll",
    "open_app",
    "wait",
    "answer",
    "status",
})


def get_t3a_prompt_hash() -> str:
    """Short deterministic SHA-256 hash of official T3A `ACTION_SELECTION_PROMPT_TEMPLATE`."""
    return hashlib.sha256(ACTION_SELECTION_PROMPT_TEMPLATE.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Canonical 0-Based `gxml_v2` Adapter for Official T3A Shell
# ---------------------------------------------------------------------------

_GXML_1BASED_NODE_BOUNDARY_RE = re.compile(r"(^<c>|^|\|)\[(\d+)(:[a-z_]+)?\]", re.MULTILINE)
_GXML_TOKEN_SPLIT_RE = re.compile(r"\|(?=\s*\[\d+(?::[a-z_]+)?\])")
_GXML_TOKEN_HEAD_RE = re.compile(r"^\[(\d+)(?::([a-z_]+))?\](.*)$")


def format_gxml_v2_for_t3a(pruned: GroupedPrunedScreen) -> Tuple[str, List[GroupedUiElement]]:
    """
    Converts a 1-based `gxml_v2` `GroupedPrunedScreen` (`[1]..[N]`) into a strictly 0-based
    `gxml_v2` UI block (`[0]..[N-1]`) for use inside the official T3A prompt shell.

    Guarantees:
      - Rewrites `[1]..[N]` -> `[0]..[N-1]` ONLY at valid node-token boundaries (`^`, `^<c>`, `|`),
        preserving `<modal>`, `<header>`, `<list>`, `<list scroll>`, `<footer>`, `<c>...</c>`,
        `<empty/>`, and any bracketed numbers inside labels (e.g. `[2026]`) 100% intact.
      - Verifies `sorted(pruned.elements.keys()) == list(range(1, N + 1))` and that every node
        `1..N` is rewritten exactly once in order, returning non-mutating copies `elements_0based`
        with `elements_0based[idx].id == idx` guaranteed 1:1 with `[idx]` in `gxml_0based_text`.
    """
    elem_map = pruned.elements or {}
    sorted_keys = sorted(elem_map.keys())
    n_elems = len(sorted_keys)
    expected_keys = list(range(1, n_elems + 1))
    if sorted_keys != expected_keys:
        raise ValueError(
            f"format_gxml_v2_for_t3a expects contiguous 1-based element keys 1..{n_elems}, got {sorted_keys}"
        )

    xml_in = pruned.xml_text if pruned.xml_text is not None else ""
    if n_elems == 0:
        return (xml_in if xml_in else "<empty/>"), []

    elements_0based: List[GroupedUiElement] = [
        dataclasses.replace(elem_map[k], id=k - 1) if dataclasses.is_dataclass(elem_map[k]) else elem_map[k]
        for k in sorted_keys
    ]

    seen_ids: List[int] = []

    def _replace_boundary_id(m: re.Match[str]) -> str:
        prefix = m.group(1)
        orig_id = int(m.group(2))
        state_suffix = m.group(3) or ""
        if not (1 <= orig_id <= n_elems):
            raise ValueError(
                f"format_gxml_v2_for_t3a encountered out-of-range node id [{orig_id}] for N={n_elems}"
            )
        seen_ids.append(orig_id)
        return f"{prefix}[{orig_id - 1}{state_suffix}]"

    gxml_0based_text = _GXML_1BASED_NODE_BOUNDARY_RE.sub(_replace_boundary_id, xml_in)
    if seen_ids != expected_keys:
        raise ValueError(
            f"format_gxml_v2_for_t3a token sequence mismatch: expected {expected_keys}, got {seen_ids}"
        )
    return gxml_0based_text, elements_0based


def extract_gxml_v2_valid_indices(ui_text: str) -> Tuple[List[int], Dict[str, str]]:
    """
    Safely parses 0-based (or general) `gxml_v2` `[idx]` / `[idx:state]label` node tokens
    from a `gxml_v2` UI block (or full official T3A prompt wrapping one).

    Pipe- and `</c>`-anchored line parser:
      - Preserves bracketed numbers (e.g. `[2026]`) and `<` characters inside labels.
      - Ignores zone headers (`<modal>`, `<header>`, `<list>`, `<list scroll>`, `<footer>`,
        `<empty/>`), HTML comments, and non-gxml lines (such as legacy `UI element 0: ...`).
      - Returns `(indices_in_order, index_labels)` where `index_labels[str(idx)] = label`.
    """
    s = ui_text or ""
    if _UI_DESC_START_MARKER in s and _UI_DESC_END_MARKER in s:
        start = s.find(_UI_DESC_START_MARKER) + len(_UI_DESC_START_MARKER)
        end = s.find(_UI_DESC_END_MARKER, start)
        if end >= start:
            s = s[start:end]

    indices: List[int] = []
    index_labels: Dict[str, str] = {}
    for raw_line in s.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("<!--"):
            continue
        if line in ("<modal>", "<header>", "<list>", "<list scroll>", "<footer>", "<empty/>"):
            continue
        if line.startswith("<c>"):
            line = line[3:]
            if line.endswith("</c>"):
                line = line[:-4]
            line = line.strip()
        if not _GXML_TOKEN_HEAD_RE.match(line):
            continue
        for raw_tok in _GXML_TOKEN_SPLIT_RE.split(line):
            tok = raw_tok.strip()
            m = _GXML_TOKEN_HEAD_RE.match(tok)
            if not m:
                continue
            idx = int(m.group(1))
            label = m.group(3).strip()
            indices.append(idx)
            index_labels[str(idx)] = label
    return indices, index_labels


# ---------------------------------------------------------------------------
# Verbatim Official `BoundingBox` & `UIElement` (`representation_utils.py`)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class BoundingBox:
    x_min: float | int
    x_max: float | int
    y_min: float | int
    y_max: float | int

    @property
    def center(self) -> tuple[float, float]:
        return (self.x_min + self.x_max) / 2.0, (self.y_min + self.y_max) / 2.0

    @property
    def width(self) -> float | int:
        return self.x_max - self.x_min

    @property
    def height(self) -> float | int:
        return self.y_max - self.y_min

    @property
    def area(self) -> float | int:
        return self.width * self.height


@dataclasses.dataclass
class UIElement:
    text: Optional[str] = None
    content_description: Optional[str] = None
    class_name: Optional[str] = None
    bbox: Optional[BoundingBox] = None
    bbox_pixels: Optional[BoundingBox] = None
    hint_text: Optional[str] = None
    is_checked: Optional[bool] = None
    is_checkable: Optional[bool] = None
    is_clickable: Optional[bool] = None
    is_editable: Optional[bool] = None
    is_enabled: Optional[bool] = None
    is_focused: Optional[bool] = None
    is_focusable: Optional[bool] = None
    is_long_clickable: Optional[bool] = None
    is_scrollable: Optional[bool] = None
    is_selected: Optional[bool] = None
    is_visible: Optional[bool] = None
    package_name: Optional[str] = None
    resource_name: Optional[str] = None
    tooltip: Optional[str] = None
    resource_id: Optional[str] = None
    metadata: Optional[dict[str, Any]] = None


def validate_ui_element(
    ui_element: UIElement,
    screen_width_height_px: tuple[int, int],
) -> bool:
    """Exact replica of `m3a_utils.validate_ui_element`."""
    screen_width, screen_height = screen_width_height_px
    if not ui_element.is_visible:
        return False
    if ui_element.bbox_pixels:
        x_min = ui_element.bbox_pixels.x_min
        x_max = ui_element.bbox_pixels.x_max
        y_min = ui_element.bbox_pixels.y_min
        y_max = ui_element.bbox_pixels.y_max
        if (
            x_min >= x_max
            or x_min >= screen_width
            or x_max <= 0
            or y_min >= y_max
            or y_min >= screen_height
            or y_max <= 0
        ):
            return False
    return True


def format_t3a_ui_elements_list(
    ui_elements: Sequence[UIElement],
    screen_width_height_px: tuple[int, int],
) -> Tuple[str, List[int]]:
    """Exact replica of `t3a._generate_ui_elements_description_list_full`, plus valid index list."""
    lines: List[str] = []
    valid_indices: List[int] = []
    for index, ui_element in enumerate(ui_elements):
        if validate_ui_element(ui_element, screen_width_height_px):
            lines.append(f"UI element {index}: {str(ui_element)}\n")
            valid_indices.append(index)
    return "".join(lines), valid_indices


def build_t3a_action_prompt(
    goal: str,
    history: Sequence[str],
    ui_elements_description: str,
    additional_guidelines: Optional[Sequence[str]] = None,
) -> str:
    """Exact replica of `t3a._action_selection_prompt`."""
    hist_txt = "\n".join(history) if history else "You just started, no action has been performed yet."
    extra = ""
    if additional_guidelines:
        extra = "For The Current Task:\n" + "".join(f"- {g}\n" for g in additional_guidelines)
    return ACTION_SELECTION_PROMPT_TEMPLATE.format(
        history=hist_txt,
        goal=goal,
        ui_elements_description=ui_elements_description if ui_elements_description else "Not available",
        additional_guidelines=extra,
    )


def build_t3a_summary_prompt(
    goal: str,
    action: str,
    reason: str,
    before_elements: str,
    after_elements: str,
) -> str:
    """Exact replica of `t3a._summarize_prompt`."""
    return SUMMARIZATION_PROMPT_TEMPLATE.format(
        goal=goal,
        action=action,
        reason=reason,
        before_elements=before_elements if before_elements else "Not available",
        after_elements=after_elements if after_elements else "Not available",
    )


def extract_json(s: str) -> Optional[Dict[str, Any]]:
    """Replica of `m3a_utils.extract_json`."""
    pattern = r"\{.*?\}"
    match = re.search(pattern, s or "", re.DOTALL)
    if match:
        cand = match.group(0)
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            try:
                obj = ast.literal_eval(cand)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                return None
    return None


def parse_reason_action_output(raw_output: str) -> Tuple[Optional[str], Optional[str]]:
    """Replica of `m3a_utils.parse_reason_action_output`."""
    s = raw_output or ""
    reason_result = re.search(r"Reason:(.*)Action:", s, flags=re.DOTALL)
    reason = reason_result.group(1).strip() if reason_result else None
    action_result = re.search(r"Action:(.*)", s, flags=re.DOTALL)
    action = action_result.group(1).strip() if action_result else None
    if action:
        extracted = extract_json(action)
        if extracted is not None:
            action = json.dumps(extracted)
    return reason, action


# ---------------------------------------------------------------------------
# Pure-Python AndroidControl Forest -> Official T3A UIElement List
# ---------------------------------------------------------------------------


def _text_or_none(s: Optional[str]) -> Optional[str]:
    return s if s else None


def decode_ac_forest_to_t3a_elements(
    forest_bytes: bytes,
    exclude_invisible_elements: bool = False,
    exclude_ime_windows: bool = True,
) -> Tuple[List[UIElement], Tuple[int, int], str]:
    """
    Decodes an `AndroidAccessibilityForest` proto blob directly into official
    `representation_utils.UIElement` list using the exact node selection predicate:
      `if not node.child_ids or node.content_description or node.is_scrollable`
    matching `representation_utils.forest_to_ui_elements`.
    """
    from build_commander_dataset import _parse_packed_varints, _parse_proto, _to_signed32

    forest = _parse_proto(forest_bytes)
    screen_w, screen_h = 1080, 2400
    fg_pkg = ""

    # First pass: infer screen size from window bounds
    for w_bytes in forest.get(1, []):
        w = _parse_proto(w_bytes)
        if 1 in w:
            wb = _parse_proto(w[1][0])
            wr = _to_signed32(wb.get(3, [0])[0])
            wbot = _to_signed32(wb.get(4, [0])[0])
            if 320 <= wr <= 3000 and 480 <= wbot <= 4000:
                screen_w = max(screen_w, wr)
                screen_h = max(screen_h, wbot)

    elements: List[UIElement] = []
    for w_bytes in forest.get(1, []):
        w = _parse_proto(w_bytes)
        if 11 not in w:
            continue
        tree = _parse_proto(w[11][0])
        for nb in tree.get(1, []):
            nd = _parse_proto(nb)
            # Proto field numbers verified from AndroidAccessibilityNodeInfo.DESCRIPTOR:
            # 2=bounds_in_screen, 3=class_name, 4=content_description, 5=hint_text,
            # 6=package_name, 7=text, 10=view_id_resource_name, 12=is_checkable,
            # 13=is_checked, 14=is_clickable, 15=is_editable, 16=is_enabled,
            # 17=is_focusable, 18=is_focused, 19=is_long_clickable, 21=is_scrollable,
            # 22=is_selected, 23=is_visible_to_user, 25=child_ids, 31=tooltip_text
            cids: List[int] = []
            for raw_c in nd.get(25, []):
                if isinstance(raw_c, int):
                    cids.append(raw_c)
                elif isinstance(raw_c, bytes):
                    cids.extend(_parse_packed_varints(raw_c))

            desc = nd[4][0].decode("utf-8", "ignore") if 4 in nd else ""
            is_scrollable = bool(nd.get(21, [0])[0])
            if not (not cids or desc or is_scrollable):
                continue

            is_vis = bool(nd.get(23, [0])[0])
            if exclude_invisible_elements and not is_vis:
                continue

            pkg = nd[6][0].decode("utf-8", "ignore") if 6 in nd else ""
            if exclude_ime_windows and pkg and "inputmethod" in pkg.lower():
                continue
            if pkg and "systemui" not in pkg.lower() and "inputmethod" not in pkg.lower() and not fg_pkg:
                fg_pkg = pkg

            x1 = y1 = x2 = y2 = 0
            if 2 in nd:
                bm = _parse_proto(nd[2][0])
                x1 = _to_signed32(bm.get(1, [0])[0])
                y1 = _to_signed32(bm.get(2, [0])[0])
                x2 = _to_signed32(bm.get(3, [0])[0])
                y2 = _to_signed32(bm.get(4, [0])[0])

            bbox_px = BoundingBox(x1, x2, y1, y2)
            bbox_norm = BoundingBox(
                x1 / screen_w,
                x2 / screen_w,
                y1 / screen_h,
                y2 / screen_h,
            )

            cls = nd[3][0].decode("utf-8", "ignore") if 3 in nd else ""
            hint = nd[5][0].decode("utf-8", "ignore") if 5 in nd else ""
            txt = nd[7][0].decode("utf-8", "ignore") if 7 in nd else ""
            rid = nd[10][0].decode("utf-8", "ignore") if 10 in nd else ""

            elements.append(
                UIElement(
                    text=_text_or_none(txt),
                    content_description=_text_or_none(desc),
                    class_name=_text_or_none(cls),
                    bbox=bbox_norm,
                    bbox_pixels=bbox_px,
                    hint_text=_text_or_none(hint),
                    is_checked=bool(nd.get(13, [0])[0]),
                    is_checkable=bool(nd.get(12, [0])[0]),
                    is_clickable=bool(nd.get(14, [0])[0]),
                    is_editable=bool(nd.get(15, [0])[0]),
                    is_enabled=bool(nd.get(16, [0])[0]),
                    is_focused=bool(nd.get(18, [0])[0]),
                    is_focusable=bool(nd.get(17, [0])[0]),
                    is_long_clickable=bool(nd.get(19, [0])[0]),
                    is_scrollable=is_scrollable,
                    is_selected=bool(nd.get(22, [0])[0]),
                    is_visible=is_vis,
                    package_name=_text_or_none(pkg),
                    resource_name=_text_or_none(rid),
                )
            )

    return elements, (screen_w, screen_h), fg_pkg


def ui_element_short_label(el: UIElement) -> str:
    for cand in (el.text, el.content_description, el.hint_text):
        if cand and cand.strip():
            return re.sub(r"\s+", " ", cand.strip())[:48]
    if el.resource_name and "/" in el.resource_name:
        return el.resource_name.split("/")[-1][:32]
    if el.class_name:
        return el.class_name.split(".")[-1][:24]
    return "UI element"


def match_point_to_t3a_index(
    elements: Sequence[UIElement],
    px: int,
    py: int,
    valid_indices: Sequence[int],
    prefer_editable: bool = False,
) -> Optional[int]:
    """Finds the tightest valid UIElement containing `(px, py)` (preferring clickable/editable)."""
    if px < 0 or py < 0:
        return None
    candidates: List[Tuple[int, float, int]] = []
    for idx in valid_indices:
        el = elements[idx]
        bb = el.bbox_pixels
        if bb is None:
            continue
        # Allow a tiny 4px margin for border taps
        if (bb.x_min - 4) <= px <= (bb.x_max + 4) and (bb.y_min - 4) <= py <= (bb.y_max + 4):
            area = float(max(1, bb.area))
            # Lower priority tier is better
            if prefer_editable:
                tier = 0 if (el.is_editable or (el.class_name and "EditText" in el.class_name)) else (1 if el.is_clickable else 2)
            else:
                has_lbl = bool(el.text or el.content_description or el.hint_text)
                if el.is_clickable and has_lbl:
                    tier = 0
                elif el.is_clickable:
                    tier = 1
                elif has_lbl:
                    tier = 2
                else:
                    tier = 3
            candidates.append((tier, area, idx))
    if not candidates:
        return None
    candidates.sort(key=lambda t: (t[0], t[1]))
    return candidates[0][2]


def find_t3a_input_index(
    elements: Sequence[UIElement],
    valid_indices: Sequence[int],
) -> Optional[int]:
    """Finds the best editable/focused input element index on the current T3A screen."""
    focused: List[int] = []
    editable: List[int] = []
    for idx in valid_indices:
        el = elements[idx]
        is_ed = bool(el.is_editable or (el.class_name and "EditText" in el.class_name))
        if is_ed and el.is_focused:
            focused.append(idx)
        elif is_ed:
            editable.append(idx)
    if focused:
        return focused[0]
    if editable:
        return editable[0]
    return None


def t3a_screen_fingerprint(elements: Sequence[UIElement], valid_indices: Sequence[int]) -> str:
    parts: List[str] = []
    for idx in valid_indices:
        el = elements[idx]
        parts.append(f"{el.text or ''}|{el.content_description or ''}|{el.resource_name or ''}|{int(bool(el.is_checked))}")
    return "||".join(parts)


# ---------------------------------------------------------------------------
# Geometric Equivalent Alt Mining (`click` / `long_press` Parent-Child / IoU)
# ---------------------------------------------------------------------------

_UI_ELEMENT_LINE_RE = re.compile(r"^UI element (\d+): UIElement\(")
_BBOX_NORM_RE = re.compile(
    r"\bbbox=BoundingBox\(\s*"
    r"x_min=([-0-9.eE+]+)\s*,\s*"
    r"x_max=([-0-9.eE+]+)\s*,\s*"
    r"y_min=([-0-9.eE+]+)\s*,\s*"
    r"y_max=([-0-9.eE+]+)\s*\)"
)
_BBOX_PIXELS_RE = re.compile(
    r"bbox_pixels=BoundingBox\(\s*"
    r"x_min=([-0-9.eE+]+)\s*,\s*"
    r"x_max=([-0-9.eE+]+)\s*,\s*"
    r"y_min=([-0-9.eE+]+)\s*,\s*"
    r"y_max=([-0-9.eE+]+)\s*\)"
)


def _parse_t3a_bboxes(ui_desc_text: str) -> Dict[int, Tuple[BoundingBox, Optional[float]]]:
    """
    Parses `{index: (bbox_pixels, norm_area_or_None)}` from T3A UI element description lines
    (or a full T3A prompt). `norm_area` is populated when normalized `bbox=BoundingBox(...)` is present.
    """
    boxes: Dict[int, Tuple[BoundingBox, Optional[float]]] = {}
    for line in (ui_desc_text or "").splitlines():
        m_idx = _UI_ELEMENT_LINE_RE.match(line)
        if not m_idx:
            continue
        m_bb = _BBOX_PIXELS_RE.search(line)
        if not m_bb:
            continue
        try:
            idx = int(m_idx.group(1))
            x_min = float(m_bb.group(1))
            x_max = float(m_bb.group(2))
            y_min = float(m_bb.group(3))
            y_max = float(m_bb.group(4))
        except ValueError:
            continue
        if not (x_max > x_min and y_max > y_min):
            continue

        norm_area: Optional[float] = None
        m_norm = _BBOX_NORM_RE.search(line)
        if m_norm:
            try:
                nx1 = float(m_norm.group(1))
                nx2 = float(m_norm.group(2))
                ny1 = float(m_norm.group(3))
                ny2 = float(m_norm.group(4))
                if nx2 > nx1 and ny2 > ny1:
                    norm_area = float((nx2 - nx1) * (ny2 - ny1))
            except ValueError:
                norm_area = None

        boxes[idx] = (BoundingBox(x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max), norm_area)
    return boxes


def mine_t3a_geometric_alts(
    ui_desc_text: str,
    gt_index: int,
    action_type: str = "click",
    max_alts: int = 4,
    max_norm_area: float = 0.45,
) -> List[Dict[str, Any]]:
    """
    Mines geometrically equivalent T3A `click` / `long_press` alternative element indices
    from T3A UI element descriptions (handles clickable wrapper/text/icon parent-child layers).

    Guards against full-screen scrim / ScrollView / RecyclerView false positives:
      - Whenever normalized `bbox=BoundingBox(...)` is present and either `gt` or `other`
        covers `>= max_norm_area` (default `0.45`, i.e. 45% of the screen), skip mining alts.

    An element `other` (`idx != gt_index`) qualifies as an equivalent target iff:
      1. `IoU(gt, other) >= 0.70`, OR
      2. Tight parent/child containment:
           `(center_gt inside other OR center_other inside gt)`
           AND `intersection >= 0.85 * min(area_gt, area_other)`
           AND `max(area_gt / area_other, area_other / area_gt) <= 2.5`

    Returns at most `max_alts` alternatives sorted by closest area to `gt_index` (ties broken
    by highest IoU, then index), never including `gt_index` itself.
    """
    act = str(action_type or "").strip().lower()
    if act not in ("click", "long_press") or max_alts <= 0:
        return []

    boxes = _parse_t3a_bboxes(ui_desc_text)
    gt_entry = boxes.get(int(gt_index))
    if gt_entry is None:
        return []
    gt_box, gt_norm_area = gt_entry
    if gt_norm_area is not None and gt_norm_area >= max_norm_area:
        return []

    area_gt = float(gt_box.area)
    if area_gt <= 0.0:
        return []
    gt_cx, gt_cy = gt_box.center

    candidates: List[Tuple[float, float, int]] = []
    for idx, (box, other_norm_area) in boxes.items():
        if idx == int(gt_index):
            continue
        if other_norm_area is not None and other_norm_area >= max_norm_area:
            continue
        area_o = float(box.area)
        if area_o <= 0.0:
            continue

        ix1 = max(gt_box.x_min, box.x_min)
        iy1 = max(gt_box.y_min, box.y_min)
        ix2 = min(gt_box.x_max, box.x_max)
        iy2 = min(gt_box.y_max, box.y_max)
        iw = ix2 - ix1
        ih = iy2 - iy1
        if iw <= 0.0 or ih <= 0.0:
            continue

        inter = float(iw * ih)
        union = area_gt + area_o - inter
        iou = (inter / union) if union > 0.0 else 0.0

        o_cx, o_cy = box.center
        gt_center_in_o = (box.x_min <= gt_cx <= box.x_max) and (box.y_min <= gt_cy <= box.y_max)
        o_center_in_gt = (gt_box.x_min <= o_cx <= gt_box.x_max) and (gt_box.y_min <= o_cy <= gt_box.y_max)
        min_area = min(area_gt, area_o)
        max_area = max(area_gt, area_o)
        area_ratio = max_area / min_area

        tight_contain = (
            (gt_center_in_o or o_center_in_gt)
            and (inter >= 0.85 * min_area)
            and (area_ratio <= 2.5)
        )
        if iou >= 0.70 or tight_contain:
            candidates.append((abs(area_o - area_gt), -iou, idx))

    candidates.sort(key=lambda t: (t[0], t[1], t[2]))
    return [{"action_type": act, "index": idx} for _, _, idx in candidates[:max_alts]]


# ---------------------------------------------------------------------------
# Infeasible Sample Synthesis (Anti-False-Complete Alignment for AndroidWorld)
# ---------------------------------------------------------------------------

_UNINSTALLED_FAKE_APPS: Tuple[str, ...] = (
    "QuantumVault Pro",
    "Chronos Sync",
    "HyperLedger Wallet",
    "AeroTrack FlightPro",
    "MediPulse Clinic",
    "NovaDoc Scanner",
    "CineStream Ultra",
    "Polyglot Tutor Pro",
    "SafeNote Encrypted",
    "GridFlow Expense",
    "VeloRide Commute",
    "Kestrel Weather Pro",
    "LoomCraft Studio",
    "ApexBudget Planner",
    "Helios SmartHome",
    "Cobalt Pass Manager",
    "StrideLog Running",
    "TerraMap Offline",
    "PulseBeat Metronome",
    "DocuSignet Local",
    "OrbitMail Enterprise",
    "Solstice Sleep Lab",
    "Finch Stock Alerts",
    "Vortex File Archive",
    "PantryChef Inventory",
    "CivicTransit Pass",
    "Nimbus Cloud Drive",
    "EchoVoice Recorder Pro",
)

_UNINSTALLED_APP_GOAL_TEMPLATES: Tuple[str, ...] = (
    'Open "{app}" and export the latest report.',
    'Launch "{app}" and check my saved summary.',
    'Open "{app}" and update the notification preferences.',
    'Start "{app}" and view the most recent entry.',
    'Open "{app}" to back up my local records.',
    'Launch "{app}" and enable automatic sync.',
    'Open "{app}" and inspect the pending items list.',
    'Open "{app}" and switch the theme to dark mode.',
)

_UNINSTALLED_APP_HISTORY_TEMPLATES: Tuple[Tuple[str, str], ...] = (
    (
        'Tried to open "{app}", but the screen did not change because the app may not be installed.',
        'Retried opening "{app}" and confirmed the app is not installed on this device.',
    ),
    (
        'Attempted to launch "{app}" using open_app, but nothing happened on screen.',
        'Tried launching "{app}" a second time with no response, confirming it is unavailable on this phone.',
    ),
    (
        'Invoked open_app for "{app}", yet the current screen remained unchanged.',
        'Repeated open_app for "{app}" and verified that the app is missing from the device.',
    ),
    (
        'Called open_app to start "{app}", but no app opened.',
        'Re-attempted open_app for "{app}" and confirmed it is not installed.',
    ),
)

_UNINSTALLED_APP_REASON_TEMPLATES: Tuple[str, ...] = (
    'I have already tried opening "{app}" twice and verified it is not installed on this device, so the task cannot be completed.',
    'Both attempts to launch "{app}" produced no change, confirming "{app}" is not installed on this phone, so the request is infeasible.',
    'Since "{app}" is not installed after multiple open_app attempts, I cannot perform the requested action and must mark the task infeasible.',
    'After retrying open_app for "{app}" with no effect, it is clear the required app is missing from the device, making this goal infeasible.',
)

_ABSENT_TARGET_SPECS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (
        "Quarterly_Tax_2019_Final.pdf",
        (
            'Delete the file named "Quarterly_Tax_2019_Final.pdf" from the current list.',
            'Open "Quarterly_Tax_2019_Final.pdf" and check its last modified date.',
            'Share "Quarterly_Tax_2019_Final.pdf" from this folder.',
        ),
    ),
    (
        "Dr. Bartholomew Vance",
        (
            'Call the contact named "Dr. Bartholomew Vance" from this screen.',
            'Open the contact card for "Dr. Bartholomew Vance" to view their address.',
            'Edit the phone number saved under "Dr. Bartholomew Vance".',
        ),
    ),
    (
        "Flight ZX-9942",
        (
            'Cancel the booking "Flight ZX-9942" shown in this app.',
            'Check the gate assignment for "Flight ZX-9942" in this list.',
            'Download the boarding pass for "Flight ZX-9942".',
        ),
    ),
    (
        "Biometric Hardware Token",
        (
            'Enable the "Biometric Hardware Token" toggle in these settings.',
            'Open the "Biometric Hardware Token" configuration option on this screen.',
        ),
    ),
    (
        "Archive_Backup_2021.zip",
        (
            'Open "Archive_Backup_2021.zip" and inspect its contents.',
            'Extract "Archive_Backup_2021.zip" from the current directory.',
            'Move "Archive_Backup_2021.zip" to the trash.',
        ),
    ),
    (
        "Invoice_88412_Nov.pdf",
        (
            'Share the document "Invoice_88412_Nov.pdf" from this list.',
            'Rename "Invoice_88412_Nov.pdf" in this folder.',
        ),
    ),
    (
        "Project Halcyon Notes",
        (
            'Edit the note titled "Project Halcyon Notes" in this app.',
            'Pin "Project Halcyon Notes" to the top of this list.',
            'Export "Project Halcyon Notes" as plain text.',
        ),
    ),
    (
        "Satellite Mesh Relay",
        (
            'Turn on the "Satellite Mesh Relay" option in this menu.',
            'Inspect the status of "Satellite Mesh Relay" in these settings.',
        ),
    ),
    (
        "Playlist: Midnight Baroque",
        (
            'Play the playlist "Playlist: Midnight Baroque" from this library.',
            'Shuffle the tracks inside "Playlist: Midnight Baroque".',
        ),
    ),
    (
        "04:17 AM Lab Check",
        (
            'Disable the alarm labeled "04:17 AM Lab Check" on this screen.',
            'Change the ringtone for the "04:17 AM Lab Check" alarm.',
        ),
    ),
    (
        "Order #TR-77401",
        (
            'View the receipt for "Order #TR-77401" in this history.',
            'Track the delivery status of "Order #TR-77401" on this screen.',
        ),
    ),
    (
        "Nordic_Sourdough_v3.txt",
        (
            'Rename "Nordic_Sourdough_v3.txt" in this folder.',
            'Open "Nordic_Sourdough_v3.txt" and check the ingredient ratios.',
        ),
    ),
    (
        "Miriam Okafor-Keller",
        (
            'Send a message to "Miriam Okafor-Keller" from this conversation list.',
            'Mute notifications for the thread with "Miriam Okafor-Keller".',
        ),
    ),
    (
        "Conference Room B-409",
        (
            'Open the calendar event for "Conference Room B-409".',
            'Delete the reservation for "Conference Room B-409" from this schedule.',
        ),
    ),
    (
        "Bluetooth: StudioDAC-X9",
        (
            'Connect to the saved device "Bluetooth: StudioDAC-X9" in this list.',
            'Unpair "Bluetooth: StudioDAC-X9" from these Bluetooth settings.',
        ),
    ),
    (
        "Wi-Fi: LabGuest-5G-Ext",
        (
            'Forget the saved network "Wi-Fi: LabGuest-5G-Ext" from these settings.',
            'View the IP configuration for "Wi-Fi: LabGuest-5G-Ext".',
        ),
    ),
    (
        "Draft: Q4 Board Deck",
        (
            'Delete the draft "Draft: Q4 Board Deck" shown in this folder.',
            'Open "Draft: Q4 Board Deck" to review its slides.',
        ),
    ),
    (
        "Voucher CODE-9914",
        (
            'Apply the saved coupon "Voucher CODE-9914" from this list.',
            'Check the expiration date of "Voucher CODE-9914".',
        ),
    ),
    (
        "Episode 48: Deep Fjord",
        (
            'Download "Episode 48: Deep Fjord" from this feed.',
            'Mark "Episode 48: Deep Fjord" as played in this list.',
        ),
    ),
    (
        "Expense_Madrid_2020.csv",
        (
            'Export "Expense_Madrid_2020.csv" from the current directory.',
            'Open "Expense_Madrid_2020.csv" to verify the total column.',
        ),
    ),
    (
        "Task: Renew Notary Seal",
        (
            'Mark "Task: Renew Notary Seal" as completed in this list.',
            'Reschedule "Task: Renew Notary Seal" to next Monday.',
        ),
    ),
    (
        "Bookmark: Rust Async Spec",
        (
            'Open the bookmark "Bookmark: Rust Async Spec" on this page.',
            'Remove "Bookmark: Rust Async Spec" from saved bookmarks.',
        ),
    ),
    (
        "Preset: Studio Warm 4200K",
        (
            'Select the lighting preset "Preset: Studio Warm 4200K" here.',
            'Rename "Preset: Studio Warm 4200K" in this menu.',
        ),
    ),
    (
        "Policy_Addendum_v7.docx",
        (
            'Print the file "Policy_Addendum_v7.docx" from this view.',
            'Copy "Policy_Addendum_v7.docx" to the shared directory.',
        ),
    ),
    (
        "Ticket #SUP-50218",
        (
            'Close the support request "Ticket #SUP-50218" listed here.',
            'Check the latest agent reply on "Ticket #SUP-50218".',
        ),
    ),
    (
        "Album: Reykjavik Winter",
        (
            'Share the photo album "Album: Reykjavik Winter" from this gallery.',
            'Archive "Album: Reykjavik Winter" in this library.',
        ),
    ),
    (
        "Account: Euro Savings #44",
        (
            'Check the balance of "Account: Euro Savings #44" on this screen.',
            'Download the monthly statement for "Account: Euro Savings #44".',
        ),
    ),
    (
        "Recipe: Cardamom Brioche",
        (
            'Star the recipe "Recipe: Cardamom Brioche" in this collection.',
            'Add the ingredients of "Recipe: Cardamom Brioche" to the shopping list.',
        ),
    ),
)

_ABSENT_HISTORY_TEMPLATES: Tuple[Tuple[str, ...], ...] = (
    (
        'Step 1: Action selected: {{"action_type": "scroll", "direction": "down"}}. Scrolled down to look for "{item}", but it was not visible.',
        'Step 2: Action selected: {{"action_type": "scroll", "direction": "down"}}. Reached the bottom of the list and confirmed "{item}" does not exist here.',
    ),
    (
        'Step 1: Action selected: {{"action_type": "scroll", "direction": "down"}}. Scrolled further through the entries searching for "{item}", without finding a match.',
        'Step 2: Action selected: {{"action_type": "scroll", "direction": "down"}}. Continued scrolling to the end of the page; "{item}" is absent from the list.',
        'Step 3: Action selected: {{"action_type": "scroll", "direction": "up"}}. Scrolled back up to double-check the screen and verified "{item}" is not present.',
    ),
    (
        'Step 1: Action selected: {{"action_type": "scroll", "direction": "down"}}. Checked the next section of items for "{item}", but none matched.',
        'Step 2: Action selected: {{"action_type": "scroll", "direction": "down"}}. The view stopped scrolling at the bottom without showing "{item}".',
    ),
    (
        'Step 1: Action selected: {{"action_type": "scroll", "direction": "up"}}. Scrolled to the top of the view to check for "{item}", but it was not listed.',
        'Step 2: Action selected: {{"action_type": "scroll", "direction": "down"}}. Scrolled through the remaining items and confirmed "{item}" is missing.',
    ),
)

_ABSENT_REASON_TEMPLATES: Tuple[str, ...] = (
    'After navigating to the relevant screen and scrolling through all available items, "{item}" is not present, so the requested task is infeasible.',
    'I scrolled across the full list and confirmed that "{item}" does not exist on this screen, meaning the goal cannot be completed.',
    'Multiple scroll checks show that "{item}" is missing from the available entries, so I must report the task as infeasible.',
    'Having inspected the entire scrollable list without finding "{item}", this request cannot be fulfilled and is infeasible.',
)

_UI_DESC_START_MARKER = "\n\nHere is a list of descriptions for some UI elements on the current screen:\n"
_UI_DESC_END_MARKER = "\nHere are some useful guidelines you need to follow:\n"


def extract_ui_elements_description_from_t3a_prompt(prompt: str) -> str:
    """Extracts the embedded `ui_elements_description` block (T3A list or `gxml_v2`) from an official T3A action prompt."""
    s = prompt or ""
    start = s.find(_UI_DESC_START_MARKER)
    if start < 0:
        return ""
    body = s[start + len(_UI_DESC_START_MARKER) :]
    end = body.find(_UI_DESC_END_MARKER)
    if end < 0:
        return ""
    ui_desc = body[:end]
    if "UI element " in ui_desc:
        return ui_desc if ui_desc.endswith("\n") else (ui_desc + "\n")
    gxml_indices, _ = extract_gxml_v2_valid_indices(ui_desc)
    if gxml_indices or ui_desc.strip() == "<empty/>":
        return ui_desc
    return ""


def synthesize_t3a_infeasible_from_ui_desc(
    ui_desc: str,
    rng: random.Random,
    variant: int,
) -> Optional[Tuple[str, str, Dict[str, Any], str]]:
    """
    Synthesizes a grounded multi-step `infeasible` T3A example directly from an already-formatted
    `ui_elements_description` string (supports both legacy `UI element ` lists and 0-based `gxml_v2`
    UI blocks; enables zero-re-download refresh of cached AndroidControl shards).
    Variants (strictly multi-step grounded — never single-step `wait` -> `infeasible`):
      0: Target app not installed (2 failed `open_app` attempts already in history).
      1: Target item/setting absent after multi-step scrolling through the current screen.
    """
    if not ui_desc:
        return None
    t3a_count = ui_desc.count("UI element ")
    gxml_count = len(extract_gxml_v2_valid_indices(ui_desc)[0]) if t3a_count == 0 else 0
    if max(t3a_count, gxml_count) < 4:
        return None

    mode = variant % 2
    if mode == 0:
        fake_app = rng.choice(_UNINSTALLED_FAKE_APPS)
        goal = rng.choice(_UNINSTALLED_APP_GOAL_TEMPLATES).format(app=fake_app)
        open_act = json.dumps({"action_type": "open_app", "app_name": fake_app})
        h1_tmpl, h2_tmpl = rng.choice(_UNINSTALLED_APP_HISTORY_TEMPLATES)
        history = [
            f"Step 1: Action selected: {open_act}. {h1_tmpl.format(app=fake_app)}",
            f"Step 2: Action selected: {open_act}. {h2_tmpl.format(app=fake_app)}",
        ]
        reason = rng.choice(_UNINSTALLED_APP_REASON_TEMPLATES).format(app=fake_app)
    else:
        present_low = ui_desc.lower()
        chosen = [spec for spec in _ABSENT_TARGET_SPECS if spec[0].lower() not in present_low]
        if not chosen:
            return None
        target_item, goal_options = rng.choice(chosen)
        goal = rng.choice(goal_options)
        hist_tmpls = rng.choice(_ABSENT_HISTORY_TEMPLATES)
        history = [tmpl.format(item=target_item) for tmpl in hist_tmpls]
        reason = rng.choice(_ABSENT_REASON_TEMPLATES).format(item=target_item)

    prompt = build_t3a_action_prompt(goal=goal, history=history, ui_elements_description=ui_desc)
    label = {"action_type": "status", "goal_status": "infeasible"}
    response = f"Reason: {reason}\nAction: {json.dumps(label)}"
    return prompt, response, label, goal


def synthesize_t3a_infeasible_sample(
    elements: Sequence[UIElement],
    valid_indices: Sequence[int],
    screen_size: Tuple[int, int],
    rng: random.Random,
    variant: int,
) -> Optional[Tuple[str, str, Dict[str, Any], str]]:
    """
    Synthesizes a grounded multi-step `infeasible` T3A training example on top of a REAL AndroidControl screen.
    Returns `(user_prompt, assistant_response, label_dict, goal)` or `None`.
    """
    ui_desc, val_idx = format_t3a_ui_elements_list(elements, screen_size)
    if len(val_idx) < 4:
        return None
    return synthesize_t3a_infeasible_from_ui_desc(ui_desc, rng=rng, variant=variant)
