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
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))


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
)

_MISSING_INFO_GOALS: Tuple[Tuple[str, str], ...] = (
    (
        "Send an email to my colleague confirming tomorrow's meeting time.",
        "The request does not specify the colleague's email address or the meeting time, so the task cannot be completed without missing required information.",
    ),
    (
        "Log into my corporate account in this app using my employee credentials.",
        "No username or password was provided by the user, and I cannot invent credentials to log in, so the task is infeasible.",
    ),
    (
        "Transfer $250 to Alex's bank account and confirm the transaction.",
        "No bank account details or payment authorization credentials were provided, and performing an unverified financial transfer is not possible.",
    ),
    (
        "Create a new contact for Jordan with their phone number and home address.",
        "The user did not provide Jordan's phone number or home address, so this task lacks essential information and is infeasible.",
    ),
    (
        "Reply to the verification code SMS sent to my secondary phone number.",
        "I do not have access to the user's secondary phone or verification code, so the request cannot be completed.",
    ),
    (
        "Share the confidential PDF contract with the client via email.",
        "Neither the exact contract filename nor the client's email address is provided, making the request infeasible to complete accurately.",
    ),
)


def synthesize_t3a_infeasible_sample(
    elements: Sequence[UIElement],
    valid_indices: Sequence[int],
    screen_size: Tuple[int, int],
    rng: random.Random,
    variant: int,
) -> Optional[Tuple[str, str, Dict[str, Any], str]]:
    """
    Synthesizes a grounded `infeasible` T3A training example on top of a REAL AndroidControl screen.
    Returns `(user_prompt, assistant_response, label_dict, goal)` or `None`.
    Variants:
      0: Target app not installed (2 failed `open_app` attempts already in history).
      1: Missing required user information / credentials.
      2: Target item/setting absent after scrolling through the screen.
    """
    ui_desc, val_idx = format_t3a_ui_elements_list(elements, screen_size)
    if len(val_idx) < 4:
        return None

    mode = variant % 3
    if mode == 0:
        fake_app = rng.choice(_UNINSTALLED_FAKE_APPS)
        goal = f'Open "{fake_app}" and export the latest report.'
        open_act = json.dumps({"action_type": "open_app", "app_name": fake_app})
        history = [
            f'Step 1: Action selected: {open_act}. Tried to open "{fake_app}", but the screen did not change because the app may not be installed.',
            f'Step 2: Action selected: {open_act}. Retried opening "{fake_app}" and confirmed the app is not installed on this device.',
        ]
        reason = (
            f'I have already tried opening "{fake_app}" twice and verified it is not installed on this device, '
            "so the task cannot be completed."
        )
    elif mode == 1:
        goal, reason = rng.choice(_MISSING_INFO_GOALS)
        history = [
            'Step 1: Action selected: {"action_type": "wait"}. Reviewed the current screen and user request, and confirmed required personal information is missing.',
        ]
    else:
        # Grounded absent item: pick a specific non-existent item not appearing anywhere in current UI texts
        present_low = ui_desc.lower()
        absent_targets = [
            ("Quarterly_Tax_2019_Final.pdf", 'Delete the file named "Quarterly_Tax_2019_Final.pdf" from the current list.'),
            ("Dr. Bartholomew Vance", 'Call the contact named "Dr. Bartholomew Vance" from this screen.'),
            ("Flight ZX-9942", 'Cancel the booking "Flight ZX-9942" shown in this app.'),
            ("Biometric Hardware Token", 'Enable the "Biometric Hardware Token" toggle in these settings.'),
            ("Archive_Backup_2021.zip", 'Open "Archive_Backup_2021.zip" and inspect its contents.'),
        ]
        chosen = [pair for pair in absent_targets if pair[0].lower() not in present_low]
        if not chosen:
            return None
        target_item, goal = rng.choice(chosen)
        history = [
            f'Step 1: Action selected: {{"action_type": "scroll", "direction": "down"}}. Scrolled down to look for "{target_item}", but it was not found.',
            f'Step 2: Action selected: {{"action_type": "scroll", "direction": "down"}}. Reached the bottom of the list and confirmed "{target_item}" does not exist on this device.',
        ]
        reason = (
            f'After navigating to the relevant screen and scrolling through the available items, "{target_item}" '
            "is not present, so the requested task is infeasible."
        )

    prompt = build_t3a_action_prompt(goal=goal, history=history, ui_elements_description=ui_desc)
    label = {"action_type": "status", "goal_status": "infeasible"}
    response = f"Reason: {reason}\nAction: {json.dumps(label)}"
    return prompt, response, label, goal
