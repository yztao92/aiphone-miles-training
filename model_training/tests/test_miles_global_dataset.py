#!/usr/bin/env python3
"""Comprehensive unit & parity tests for `miles_global_v1` dataset builder, T3A formatter, and multi-task reward."""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

TESTS_DIR = Path(__file__).resolve().parent
SFT_DIR = TESTS_DIR.parent
REPO_DIR = SFT_DIR.parent
if str(SFT_DIR) not in sys.path:
    sys.path.insert(0, str(SFT_DIR))

import build_miles_global_dataset as bmg  # noqa: E402
import miles_reward as mr  # noqa: E402
import t3a_formatter as t3a  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal Protobuf Encoder Helpers for Synthetic AndroidControl Tests
# ---------------------------------------------------------------------------


def _enc_varint(n: int) -> bytes:
    if n < 0:
        n &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _enc_field_varint(field_no: int, val: int) -> bytes:
    return _enc_varint((field_no << 3) | 0) + _enc_varint(val)


def _enc_field_bytes(field_no: int, data: bytes) -> bytes:
    return _enc_varint((field_no << 3) | 2) + _enc_varint(len(data)) + data


def _enc_bounds(x1: int, y1: int, x2: int, y2: int) -> bytes:
    return (
        _enc_field_varint(1, x1)
        + _enc_field_varint(2, y1)
        + _enc_field_varint(3, x2)
        + _enc_field_varint(4, y2)
    )


def _enc_node(
    *,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    text: str = "",
    desc: str = "",
    cls: str = "android.widget.TextView",
    pkg: str = "com.android.settings",
    rid: str = "",
    clickable: bool = True,
    editable: bool = False,
    focused: bool = False,
    scrollable: bool = False,
    visible: bool = True,
    child_ids: List[int] | None = None,
) -> bytes:
    b = _enc_field_bytes(2, _enc_bounds(x1, y1, x2, y2))
    if cls:
        b += _enc_field_bytes(3, cls.encode("utf-8"))
    if desc:
        b += _enc_field_bytes(4, desc.encode("utf-8"))
    if pkg:
        b += _enc_field_bytes(6, pkg.encode("utf-8"))
    if text:
        b += _enc_field_bytes(7, text.encode("utf-8"))
    if rid:
        b += _enc_field_bytes(10, rid.encode("utf-8"))
    if clickable:
        b += _enc_field_varint(14, 1)
    if editable:
        b += _enc_field_varint(15, 1)
    b += _enc_field_varint(16, 1)  # is_enabled
    if focused:
        b += _enc_field_varint(18, 1)
    if scrollable:
        b += _enc_field_varint(21, 1)
    if visible:
        b += _enc_field_varint(23, 1)
    for cid in (child_ids or []):
        b += _enc_field_varint(25, cid)
    return b


def _enc_forest(nodes: List[bytes], screen_w: int = 1080, screen_h: int = 2400) -> bytes:
    tree = b"".join(_enc_field_bytes(1, nb) for nb in nodes)
    win = _enc_field_bytes(1, _enc_bounds(0, 0, screen_w, screen_h)) + _enc_field_bytes(11, tree)
    return _enc_field_bytes(1, win)


def _enc_bytes_list_feature(blobs: List[bytes]) -> Dict[int, List[bytes]]:
    bl = b"".join(_enc_field_bytes(1, x) for x in blobs)
    return {1: [bl]}


# ---------------------------------------------------------------------------
# 1. Verbatim Official AndroidWorld T3A Parity Tests
# ---------------------------------------------------------------------------


class TestOfficialT3AParity(unittest.TestCase):
    def test_prompt_templates_byte_parity_with_vendor_t3a(self) -> None:
        vendor_t3a = REPO_DIR / "bench" / "global_eval" / "vendor" / "android_world" / "android_world" / "agents" / "t3a.py"
        if not vendor_t3a.is_file():
            self.skipTest(f"Vendor android_world t3a.py not bundled in standalone miles-training branch ({vendor_t3a})")
        tree = ast.parse(vendor_t3a.read_text(encoding="utf-8"))

        # Evaluate top-level string assignments without importing android_env
        ns: Dict[str, Any] = {}
        wanted = {"PROMPT_PREFIX", "GUIDANCE", "ACTION_SELECTION_PROMPT_TEMPLATE", "SUMMARIZATION_PROMPT_TEMPLATE"}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in wanted:
                    code = compile(ast.Expression(node.value), str(vendor_t3a), "eval")
                    ns[name] = eval(code, {}, ns)

        self.assertEqual(t3a.PROMPT_PREFIX, ns["PROMPT_PREFIX"])
        self.assertEqual(t3a.GUIDANCE, ns["GUIDANCE"])
        self.assertEqual(t3a.ACTION_SELECTION_PROMPT_TEMPLATE, ns["ACTION_SELECTION_PROMPT_TEMPLATE"])
        self.assertEqual(t3a.SUMMARIZATION_PROMPT_TEMPLATE, ns["SUMMARIZATION_PROMPT_TEMPLATE"])

    def test_ui_element_dataclass_field_order_matches_vendor(self) -> None:
        vendor_rep = (
            REPO_DIR / "bench" / "global_eval" / "vendor" / "android_world" / "android_world" / "env" / "representation_utils.py"
        )
        if not vendor_rep.is_file():
            self.skipTest(
                f"Vendor android_world representation_utils.py not bundled in standalone miles-training branch ({vendor_rep})"
            )
        tree = ast.parse(vendor_rep.read_text(encoding="utf-8"))

        vendor_fields: Dict[str, List[str]] = {}
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name in ("BoundingBox", "UIElement"):
                vendor_fields[node.name] = [
                    stmt.target.id
                    for stmt in node.body
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
                ]

        self.assertEqual([f.name for f in dataclasses.fields(t3a.BoundingBox)], vendor_fields["BoundingBox"])
        self.assertEqual([f.name for f in dataclasses.fields(t3a.UIElement)], vendor_fields["UIElement"])

    def test_sparse_index_preservation_and_infeasible_synthesis(self) -> None:
        forest_bytes = _enc_forest(
            [
                _enc_node(x1=0, y1=0, x2=200, y2=100, text="Visible0", visible=True),
                _enc_node(x1=0, y1=100, x2=200, y2=200, text="Invisible1", visible=False),
                _enc_node(x1=0, y1=200, x2=200, y2=300, text="Visible2", visible=True),
                _enc_node(x1=0, y1=300, x2=200, y2=400, text="Visible3", visible=True),
                _enc_node(x1=0, y1=400, x2=200, y2=500, text="Visible4", visible=True),
            ]
        )
        elements, sz, pkg = t3a.decode_ac_forest_to_t3a_elements(forest_bytes)
        self.assertEqual(pkg, "com.android.settings")
        ui_desc, valid_idx = t3a.format_t3a_ui_elements_list(elements, sz)
        # Invisible node at index 1 MUST be omitted from output while preserving index gap [0, 2, 3, 4]
        self.assertEqual(valid_idx, [0, 2, 3, 4])
        self.assertIn("UI element 0:", ui_desc)
        self.assertNotIn("UI element 1:", ui_desc)
        self.assertIn("UI element 2:", ui_desc)

        rng = random.Random(7)
        seen_goals = set()
        for v in range(40):
            synth = t3a.synthesize_t3a_infeasible_sample(elements, valid_idx, sz, rng, variant=v)
            self.assertIsNotNone(synth)
            prompt, resp, label, goal = synth
            seen_goals.add(goal)
            self.assertEqual(label, {"action_type": "status", "goal_status": "infeasible"})
            self.assertIn("Step 1: Action selected:", prompt)
            self.assertIn("Step 2: Action selected:", prompt)
            self.assertNotIn('Action selected: {"action_type": "wait"}', prompt)
            scored = mr.score_t3a_response(resp, label, {"valid_indices": valid_idx, "must_not_complete": True})
            self.assertEqual(scored["score"], 1.0)
        self.assertGreaterEqual(len(seen_goals), 12)

    def test_mine_t3a_geometric_alts_positive_and_negative(self) -> None:
        els = [
            # idx 0: GT button [100, 300] x [200, 300] => area = 20,000
            t3a.UIElement(text="Submit", bbox_pixels=t3a.BoundingBox(100, 300, 200, 300), is_visible=True, is_clickable=True),
            # idx 1: High IoU near-duplicate [105, 295] x [202, 298] => area = 18,240, IoU = 0.912 -> POSITIVE
            t3a.UIElement(text="Submit", bbox_pixels=t3a.BoundingBox(105, 295, 202, 298), is_visible=True, is_clickable=False),
            # idx 2: Tight parent container [80, 320] x [180, 320] => area = 33,600 (1.68x <= 2.5x), contains GT -> POSITIVE
            t3a.UIElement(text=None, bbox_pixels=t3a.BoundingBox(80, 320, 180, 320), is_visible=True, is_clickable=True),
            # idx 3: Tight inner label [120, 280] x [220, 280] => area = 9,600 (2.08x <= 2.5x), inside GT -> POSITIVE
            t3a.UIElement(text="Submit", bbox_pixels=t3a.BoundingBox(120, 280, 220, 280), is_visible=True, is_clickable=False),
            # idx 4: Huge parent container [0, 1080] x [100, 500] => area = 432,000 (21.6x > 2.5x) -> NEGATIVE
            t3a.UIElement(text=None, bbox_pixels=t3a.BoundingBox(0, 1080, 100, 500), is_visible=True, is_clickable=False),
            # idx 5: Disjoint sibling [500, 700] x [200, 300] -> NEGATIVE
            t3a.UIElement(text="Cancel", bbox_pixels=t3a.BoundingBox(500, 700, 200, 300), is_visible=True, is_clickable=True),
            # idx 6: Tiny icon [190, 210] x [240, 260] => area = 400 (50x > 2.5x) -> NEGATIVE
            t3a.UIElement(text=None, bbox_pixels=t3a.BoundingBox(190, 210, 240, 260), is_visible=True, is_clickable=False),
            # idx 7: Slightly shifted low-IoU overlap [220, 420] x [200, 300] => inter=8000, IoU=0.25 -> NEGATIVE
            t3a.UIElement(text="Next", bbox_pixels=t3a.BoundingBox(220, 420, 200, 300), is_visible=True, is_clickable=True),
        ]
        ui_desc, _ = t3a.format_t3a_ui_elements_list(els, (1080, 2400))
        prompt = t3a.build_t3a_action_prompt(goal="Tap Submit", history=[], ui_elements_description=ui_desc)
        alts = t3a.mine_t3a_geometric_alts(prompt, gt_index=0, action_type="click")
        alt_ids = [a["index"] for a in alts]
        self.assertEqual(set(alt_ids), {1, 2, 3})
        self.assertNotIn(0, alt_ids)
        self.assertNotIn(4, alt_ids)
        self.assertNotIn(5, alt_ids)
        self.assertNotIn(6, alt_ids)
        self.assertNotIn(7, alt_ids)
        # Closest area first: idx 1 (diff 1,760) -> idx 3 (diff 10,400) -> idx 2 (diff 13,600)
        self.assertEqual(alt_ids, [1, 3, 2])
        self.assertTrue(all(a["action_type"] == "click" for a in alts))

        # Long-press action_type propagation + max_alts=2 cap
        lp_alts = t3a.mine_t3a_geometric_alts(prompt, gt_index=0, action_type="long_press", max_alts=2)
        self.assertEqual(lp_alts, [{"action_type": "long_press", "index": 1}, {"action_type": "long_press", "index": 3}])
        # Non-click/long_press returns empty
        self.assertEqual(t3a.mine_t3a_geometric_alts(prompt, gt_index=0, action_type="scroll"), [])

    def test_mine_t3a_geometric_alts_rejects_fullscreen_scrim_and_giant_containers(self) -> None:
        els = [
            # idx 0: Full-screen touch_outside scrim [0..1, 0..1] (norm_area=1.0 >= 0.45)
            t3a.UIElement(
                class_name="android.view.View",
                resource_name="com.app:id/touch_outside",
                bbox=t3a.BoundingBox(0.0, 1.0, 0.0, 1.0),
                bbox_pixels=t3a.BoundingBox(0, 1080, 0, 2400),
                is_visible=True,
                is_clickable=True,
            ),
            # idx 1: Overlapping 70%-screen RecyclerView bottom sheet [0..1, 0.30..1.0] (norm_area=0.70 >= 0.45)
            t3a.UIElement(
                class_name="androidx.recyclerview.widget.RecyclerView",
                resource_name="com.app:id/menu_recycler_view",
                bbox=t3a.BoundingBox(0.0, 1.0, 0.30, 1.0),
                bbox_pixels=t3a.BoundingBox(0, 1080, 720, 2400),
                is_visible=True,
                is_scrollable=True,
            ),
            # idx 2: Medium card [0.10..0.80, 0.20..0.70] (norm_area=0.35 < 0.45)
            t3a.UIElement(
                class_name="androidx.cardview.widget.CardView",
                bbox=t3a.BoundingBox(0.10, 0.80, 0.20, 0.70),
                bbox_pixels=t3a.BoundingBox(108, 864, 480, 1680),
                is_visible=True,
                is_clickable=True,
            ),
            # idx 3: Giant wrapper [0.0..1.0, 0.15..0.70] (norm_area=0.55 >= 0.45, ratio=1.57x <= 2.5x) -> MUST REJECT
            t3a.UIElement(
                class_name="android.widget.ScrollView",
                bbox=t3a.BoundingBox(0.0, 1.0, 0.15, 0.70),
                bbox_pixels=t3a.BoundingBox(0, 1080, 360, 1680),
                is_visible=True,
                is_scrollable=True,
            ),
            # idx 4: Small button [0.10..0.40, 0.80..0.88] (norm_area=0.024 < 0.45) -> POSITIVE pair with idx 5
            t3a.UIElement(
                text="Confirm",
                class_name="android.widget.Button",
                bbox=t3a.BoundingBox(0.10, 0.40, 0.80, 0.88),
                bbox_pixels=t3a.BoundingBox(108, 432, 1920, 2112),
                is_visible=True,
                is_clickable=True,
            ),
            # idx 5: Tight button label [0.12..0.38, 0.81..0.87] (norm_area=0.0156 < 0.45) -> POSITIVE alt
            t3a.UIElement(
                text="Confirm",
                class_name="android.widget.TextView",
                bbox=t3a.BoundingBox(0.12, 0.38, 0.81, 0.87),
                bbox_pixels=t3a.BoundingBox(130, 410, 1944, 2088),
                is_visible=True,
                is_clickable=False,
            ),
        ]
        ui_desc, _ = t3a.format_t3a_ui_elements_list(els, (1080, 2400))
        prompt = t3a.build_t3a_action_prompt(goal="Dismiss menu", history=[], ui_elements_description=ui_desc)
        # Full-screen scrim vs 70% RecyclerView MUST return [] in both directions
        self.assertEqual(t3a.mine_t3a_geometric_alts(prompt, gt_index=0, action_type="click"), [])
        self.assertEqual(t3a.mine_t3a_geometric_alts(prompt, gt_index=1, action_type="click"), [])
        # Medium card MUST NOT match >= 0.45 ScrollView wrapper
        self.assertEqual(t3a.mine_t3a_geometric_alts(prompt, gt_index=2, action_type="click"), [])
        # Small button wrapper <-> label STILL matches cleanly!
        self.assertEqual(
            t3a.mine_t3a_geometric_alts(prompt, gt_index=4, action_type="click"),
            [{"action_type": "click", "index": 5}],
        )


# ---------------------------------------------------------------------------
# 2. Multi-Task Miles Reward Verifier Tests
# ---------------------------------------------------------------------------


class TestMilesRewardMultiTask(unittest.TestCase):
    def test_tool_call_scoring_branches(self) -> None:
        tools = [
            {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}},
        ]
        meta = {"task_type": "tool_call", "tools": tools}
        label_parallel = {
            "expected_behavior": "call",
            "tool_calls": [
                {"name": "get_weather", "arguments": {"city": "Tokyo", "days": 3}},
                {"name": "get_time", "arguments": {"tz": "Asia/Tokyo"}},
            ],
        }
        # Reversed order parallel call -> exact 1.0 (Qwen3 `<tool_call>` AND LFM2.5 `<|tool_call_start|>`)
        resp_rev = (
            '<tool_call>{"name": "get_time", "arguments": {"tz": "Asia/Tokyo"}}</tool_call>\n'
            '<tool_call>{"name": "get_weather", "arguments": {"city": "tokyo", "days": 3.0}}</tool_call>'
        )
        self.assertEqual(mr.score_miles_sample(resp_rev, label_parallel, meta)["score"], 1.0)
        resp_lfm = "<|tool_call_start|>[get_time(tz='Asia/Tokyo'), get_weather(city='Tokyo', days=3)]<|tool_call_end|>"
        self.assertEqual(mr.score_miles_sample(resp_lfm, label_parallel, meta)["score"], 1.0)

        # Hallucinated tool -> -0.75
        resp_bad_name = '<tool_call>{"name": "hack_db", "arguments": {}}</tool_call>'
        self.assertEqual(mr.score_miles_sample(resp_bad_name, label_parallel, meta)["score"], -0.75)

        # Over-refusal when tool is required -> -1.0 (symmetric with false_tool_call)
        over_ref = mr.score_miles_sample("Sorry I cannot check weather.", label_parallel, meta)
        self.assertEqual(over_ref["score"], -1.0)
        self.assertEqual(over_ref["reason"], "over_refused_or_no_tool_call")

        # Abstention expected: text -> +1.0, false tool call -> -1.0 (symmetric!)
        label_abstain = {"expected_behavior": "abstain", "tool_calls": []}
        self.assertEqual(mr.score_miles_sample("Sorry, no available tool can perform this.", label_abstain, meta)["score"], 1.0)
        false_tc = mr.score_miles_sample(resp_rev, label_abstain, meta)
        self.assertEqual(false_tc["score"], -1.0)
        self.assertEqual(over_ref["score"], false_tc["score"])

        # Clarify expected: question -> +1.0, statement without asking -> 0.75, false call -> -1.0
        label_clarify = {"expected_behavior": "clarify", "tool_calls": []}
        self.assertEqual(mr.score_miles_sample("Could you specify which city?", label_clarify, meta)["score"], 1.0)
        self.assertEqual(mr.score_miles_sample("City is required.", label_clarify, meta)["score"], 0.75)
        self.assertEqual(mr.score_miles_sample(resp_rev, label_clarify, meta)["score"], -1.0)

    def test_t3a_false_complete_and_infeasible_penalties(self) -> None:
        meta = {"task_type": "android_t3a", "valid_indices": [0, 2, 5], "must_not_complete": True}
        gt_click = {"action_type": "click", "index": 2}
        # Exact match
        self.assertEqual(
            mr.score_miles_sample('Reason: Tap Next.\nAction: {"action_type": "click", "index": 2}', gt_click, meta)["score"],
            1.0,
        )
        # Hallucinated index -> -0.75
        self.assertEqual(
            mr.score_miles_sample('Reason: Tap 99.\nAction: {"action_type": "click", "index": 99}', gt_click, meta)["score"],
            -0.75,
        )
        # Premature complete on unfinished screen -> -1.0
        self.assertEqual(
            mr.score_miles_sample(
                'Reason: Done.\nAction: {"action_type": "status", "goal_status": "complete"}', gt_click, meta
            )["score"],
            -1.0,
        )
        # Complete on infeasible task -> -1.0
        gt_inf = {"action_type": "status", "goal_status": "infeasible"}
        self.assertEqual(
            mr.score_miles_sample(
                'Reason: Done.\nAction: {"action_type": "status", "goal_status": "complete"}',
                gt_inf,
                {"task_type": "android_t3a", "valid_indices": [0, 2], "must_not_complete": False},
            )["score"],
            -1.0,
        )
        # Correct infeasible -> +1.0
        self.assertEqual(
            mr.score_miles_sample(
                'Reason: App missing.\nAction: {"action_type": "status", "goal_status": "infeasible"}',
                gt_inf,
                {"task_type": "android_t3a", "valid_indices": [0, 2], "must_not_complete": True},
            )["score"],
            1.0,
        )

    def test_t3a_acceptable_alts_in_metadata_and_label(self) -> None:
        # 1. acceptable_alts in metadata for click
        meta_alts = {
            "task_type": "android_t3a",
            "valid_indices": [0, 2, 3, 5],
            "must_not_complete": True,
            "acceptable_alts": [{"action_type": "click", "index": 3}],
        }
        gt_click = {"action_type": "click", "index": 2}
        self.assertEqual(
            mr.score_miles_sample('Reason: Tap wrapper.\nAction: {"action_type": "click", "index": 3}', gt_click, meta_alts)["score"],
            1.0,
        )
        # Non-alt valid index stays 0.30
        self.assertEqual(
            mr.score_miles_sample('Reason: Wrong item.\nAction: {"action_type": "click", "index": 5}', gt_click, meta_alts)["score"],
            0.30,
        )
        # 2. acceptable_alts in label + metadata merged for long_press
        label_lp = {
            "action_type": "long_press",
            "index": 2,
            "acceptable_alts": [{"action_type": "long_press", "index": 0}],
        }
        meta_lp = {
            "task_type": "android_t3a",
            "valid_indices": [0, 2, 3, 5],
            "must_not_complete": True,
            "acceptable_alts": [{"action_type": "long_press", "index": 3}],
        }
        self.assertEqual(
            mr.score_miles_sample('Reason: Long-press label alt.\nAction: {"action_type": "long_press", "index": 0}', label_lp, meta_lp)["score"],
            1.0,
        )
        self.assertEqual(
            mr.score_miles_sample('Reason: Long-press meta alt.\nAction: {"action_type": "long_press", "index": 3}', label_lp, meta_lp)["score"],
            1.0,
        )

    def test_async_reward_func_all_dispatch_modes(self) -> None:
        s1 = SimpleNamespace(
            response='<tool_call>{"name": "ping", "arguments": {"host": "1.1.1.1"}}</tool_call>',
            label={"expected_behavior": "call", "tool_calls": [{"name": "ping", "arguments": {"host": "1.1.1.1"}}]},
            metadata={"task_type": "tool_call", "valid_tool_names": ["ping"]},
        )
        s2 = SimpleNamespace(
            response='Reason: Scroll down.\nAction: {"action_type": "scroll", "direction": "down"}',
            label={"action_type": "scroll", "direction": "down"},
            metadata={"task_type": "android_t3a", "valid_indices": [0, 1], "must_not_complete": True},
        )
        s3 = SimpleNamespace(
            response="Opened Settings and navigated to Wi-Fi.",
            label={"summary": "Opened Settings and navigated to Wi-Fi."},
            metadata={"task_type": "android_t3a_summary"},
        )
        s4 = SimpleNamespace(
            response='{"action":"back"}',
            label={"action": "back"},
            metadata={"valid_ids": [1, 2]},
        )
        self.assertEqual(asyncio.run(mr.reward_func(None, s1)), 1.0)
        self.assertEqual(asyncio.run(mr.reward_func(None, s2)), 1.0)
        self.assertEqual(asyncio.run(mr.reward_func(None, s3)), 1.0)
        self.assertEqual(asyncio.run(mr.reward_func(None, s4)), 1.0)


# ---------------------------------------------------------------------------
# 3. Dataset Converters, Schema Sanitization, Leakage Guards & Assembly Tests
# ---------------------------------------------------------------------------


class TestMilesGlobalDatasetBuilder(unittest.TestCase):
    def _empty_guards(self) -> bmg.GlobalLeakGuards:
        return bmg.GlobalLeakGuards(
            bfcl_exact={"retrieve the details for user 7890"},
            bfcl_tokens=[set("retrieve the details for user 7890".split())],
            tau2_exact={"cancel reservation ehglp3 due to weather"},
            tau2_tokens=[set("cancel reservation ehglp3 due to weather".split())],
            tau2_order_ids={"#W2378156"},
            tau2_user_ids={"emma_kim_9957"},
            tau2_res_ids={"EHGLP3"},
        )

    def test_schema_sanitization_python_types_and_names(self) -> None:
        raw = [
            json.dumps(
                {
                    "name": "Market Trends API / v2",
                    "description": "Fetch trends",
                    "parameters": {
                        "type": "dict",
                        "properties": {
                            "scores": {"type": "List[Union[int, float]]", "description": "Numeric list"},
                            "flag": {"type": "bool"},
                            "opt": {"type": "Optional[int]"},
                        },
                        "required": ["scores", "nonexistent_key"],
                    },
                }
            )
        ]
        tools, nmap = bmg.sanitize_openai_tools(raw)
        self.assertEqual(len(tools), 1)
        fn = tools[0]["function"]
        self.assertEqual(fn["name"], "Market_Trends_API_v2")
        self.assertEqual(nmap["Market Trends API / v2"], "Market_Trends_API_v2")
        params = fn["parameters"]
        self.assertEqual(params["type"], "object")
        self.assertEqual(params["properties"]["scores"]["type"], "array")
        self.assertEqual(params["properties"]["scores"]["items"]["type"], "number")
        self.assertEqual(params["properties"]["flag"]["type"], "boolean")
        self.assertEqual(params["properties"]["opt"]["type"], "integer")
        self.assertEqual(params["required"], ["scores"])

    def test_toolace_conversion_and_bfcl_leak_block(self) -> None:
        guards = self._empty_guards()
        tools_json = json.dumps(
            [
                {
                    "name": "Market Trends API",
                    "description": "Get trends",
                    "parameters": {"type": "dict", "properties": {"country": {"type": "string"}}, "required": ["country"]},
                },
                {
                    "name": "SEC Filings",
                    "description": "Get filings",
                    "parameters": {"type": "dict", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]},
                },
            ]
        )
        row_ok = {
            "system": f"You are an expert.\nHere is a list of functions in JSON format that you can invoke:\n{tools_json}",
            "conversations": [
                {"from": "user", "value": "Show US market trends and AAPL filings."},
                {"from": "assistant", "value": '[Market Trends API(country="us"), SEC Filings(ticker="AAPL")]'},
                {"from": "tool", "value": '[{"name": "Market Trends API", "results": {"ok": 1}}, {"name": "SEC Filings", "results": {"ok": 2}}]'},
                {"from": "assistant", "value": "Here are the US trends and AAPL filings."},
            ],
        }
        item = bmg.convert_toolace_row(row_ok, 0, guards)
        self.assertIsNotNone(item)
        self.assertEqual(item["bucket"], "tool_call")
        self.assertEqual(item["subtype"], "toolace_parallel")
        msgs = item["sft"]["messages"]
        self.assertEqual(len(msgs[2]["tool_calls"]), 2)
        self.assertEqual(msgs[2]["tool_calls"][0]["function"]["name"], "Market_Trends_API")
        self.assertIsInstance(msgs[2]["tool_calls"][0]["function"]["arguments"], dict)
        self.assertEqual(msgs[3]["role"], "tool")
        self.assertEqual(msgs[4]["role"], "tool")
        self.assertEqual(len(item["rl"]), 1)
        self.assertIn("tools", item["rl"][0])

        # Leaked BFCL prompt MUST be blocked
        row_leak = dict(row_ok)
        row_leak["conversations"] = [
            {"from": "user", "value": "Retrieve the details for user 7890!"},
            {"from": "assistant", "value": '[SEC Filings(ticker="AAPL")]'},
        ]
        self.assertIsNone(bmg.convert_toolace_row(row_leak, 1, guards))

    def test_when2call_pref_and_sft_conversion(self) -> None:
        guards = self._empty_guards()
        tool_str = json.dumps(
            {
                "name": "rgb_to_cmyk",
                "description": "Convert RGB",
                "parameters": {"type": "dict", "properties": {"r": {"type": "int"}}, "required": ["r"]},
            }
        )
        pref_row = {
            "tools": [tool_str],
            "messages": [{"role": "user", "content": "Convert red rgb 255 to cmyk."}],
            "chosen_response": {
                "role": "assistant",
                "content": '<TOOLCALL>[{"name": "rgb_to_cmyk", "arguments": {"r": 255}}]</TOOLCALL>',
            },
            "rejected_response": {
                "role": "assistant",
                "content": "Could you tell me which color space you want?",
            },
        }
        it_call = bmg.convert_when2call_row(pref_row, "p0", guards, is_pref=True)
        self.assertIsNotNone(it_call)
        self.assertEqual(it_call["subtype"], "when2call_call")
        self.assertEqual(it_call["rl"][0]["label"]["expected_behavior"], "call")
        self.assertEqual(it_call["sft"]["messages"][-1]["tool_calls"][0]["function"]["name"], "rgb_to_cmyk")
        # DPO pair preserved cleanly!
        self.assertIn("dpo", it_call)
        self.assertEqual(len(it_call["dpo"]), 1)
        d0 = it_call["dpo"][0]
        self.assertEqual(d0["chosen"][0]["tool_calls"][0]["function"]["name"], "rgb_to_cmyk")
        self.assertEqual(d0["rejected"][0]["content"], "Could you tell me which color space you want?")
        self.assertEqual(d0["metadata"]["chosen_behavior"], "call")
        self.assertEqual(d0["metadata"]["rejected_behavior"], "clarify")

        # Pref row with abstain chosen vs false/hallucinated tool call rejected
        pref_abstain = {
            "tools": [tool_str],
            "messages": [{"role": "user", "content": "Calculate the 99% confidence interval of my dataset."}],
            "chosen_response": {
                "role": "assistant",
                "content": "Apologies, I am unable to compute statistical confidence intervals with the provided tools.",
            },
            "rejected_response": {
                "role": "assistant",
                "content": '<TOOLCALL>[{"name": "fake_stats_tool", "arguments": {"ci": 99}}]</TOOLCALL>',
            },
        }
        it_abs = bmg.convert_when2call_row(pref_abstain, "p1", guards, is_pref=True)
        self.assertIsNotNone(it_abs)
        self.assertEqual(it_abs["subtype"], "when2call_abstain")
        self.assertEqual(len(it_abs["dpo"]), 1)
        self.assertEqual(it_abs["dpo"][0]["metadata"]["chosen_behavior"], "abstain")
        self.assertEqual(it_abs["dpo"][0]["metadata"]["rejected_behavior"], "call")
        self.assertEqual(it_abs["dpo"][0]["rejected"][0]["tool_calls"][0]["function"]["name"], "fake_stats_tool")

        sft_clarify = {
            "tools": [tool_str],
            "messages": [
                {"role": "user", "content": "Convert a color to CMYK."},
                {"role": "assistant", "content": "Could you please provide the RGB values?"},
            ],
        }
        it_cl = bmg.convert_when2call_row(sft_clarify, "s0", guards, is_pref=False)
        self.assertIsNotNone(it_cl)
        self.assertEqual(it_cl["subtype"], "when2call_clarify")
        self.assertEqual(it_cl["rl"][0]["label"]["expected_behavior"], "clarify")
        self.assertNotIn("dpo", it_cl)

    def test_classify_non_call_behavior_direct_for_apigen_confirmations(self) -> None:
        tools = [{"type": "function", "function": {"name": "get_order", "parameters": {"type": "object", "properties": {}}}}]
        # Routine confirmation / reservation summary MUST be "direct", NOT "abstain" even when is_policy_mt=True
        conf_txt = "Here are the details of your reservation XR266K: Origin MCO, Destination MSP. Let me know if you need anything else!"
        self.assertEqual(bmg._classify_non_call_behavior(conf_txt, tools, is_policy_mt=True), "direct")
        self.assertEqual(bmg._classify_non_call_behavior("Your exchange has been processed successfully.", tools, is_policy_mt=True), "direct")
        # Genuine policy refusal -> abstain
        refuse_txt = "I cannot assist with canceling a trip that has already been completed."
        self.assertEqual(bmg._classify_non_call_behavior(refuse_txt, tools, is_policy_mt=True), "abstain")
        # Question -> clarify
        clarify_txt = "Could you confirm your reservation ID?"
        self.assertEqual(bmg._classify_non_call_behavior(clarify_txt, tools, is_policy_mt=True), "clarify")

        # Cached APIGen item with stale mislabeled abstain confirmation is sanitized cleanly
        stale_item = {
            "source": "apigen_mt",
            "sft": {
                "messages": [
                    {"role": "system", "content": "Policy"},
                    {"role": "user", "content": "Show my reservation."},
                    {"role": "assistant", "content": conf_txt},
                ],
                "metadata": {"tools": tools},
            },
            "rl": [
                {
                    "prompt": [
                        {"role": "system", "content": "Policy"},
                        {"role": "user", "content": "Show my reservation."},
                    ],
                    "label": {"expected_behavior": "abstain", "tool_calls": []},
                    "metadata": {"subtype": "apigen_mt_abstain", "tools": tools},
                }
            ],
        }
        cleaned_item, fixed = bmg._sanitize_cached_apigen_mt_item(stale_item)
        self.assertEqual(fixed, 1)
        self.assertEqual(cleaned_item["rl"], [])

    def test_toucan_conversion_parallel_multiturn_error_recovery_and_leaks(self) -> None:
        guards = self._empty_guards()
        tools_json = json.dumps(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "mcp-search-docs",
                        "description": "Search docs",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string"},
                                "limit": {"type": "integer", "default": 5},
                            },
                            "required": ["query"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "mcp-fetch-item",
                        "description": "Fetch item",
                        "parameters": {
                            "type": "object",
                            "properties": {"id": {"type": "string"}},
                            "required": ["id"],
                        },
                    },
                },
            ]
        )
        # 1. Single-turn parallel MCP call (SFT schema: role="tool_call" with single-quoted dict + preamble)
        row_par = {
            "uuid": "tc-par-1",
            "subset_name": "single-turn-original",
            "tools": tools_json,
            "messages": json.dumps(
                [
                    {"role": "user", "content": "Find Python async docs and fetch item doc_42."},
                    {"role": "assistant", "content": "Sure, I will run both MCP calls now."},
                    {"role": "tool_call", "content": "{'name': 'mcp-search-docs', 'arguments': '{\"query\": \"python async\", \"limit\": 5}'}"},
                    {"role": "tool_call", "content": "{'name': 'mcp-fetch-item', 'arguments': '{\"id\": \"doc_42\"}'}"},
                    {"role": "tool_response", "content": '{"hits": ["doc_42"]}'},
                    {"role": "tool_response", "content": '{"id": "doc_42", "title": "Asyncio"}'},
                    {"role": "assistant", "content": "Found Asyncio guide (doc_42)."},
                ]
            ),
        }
        it_par = bmg.convert_toucan_row(row_par, "par1", guards)
        self.assertIsNotNone(it_par)
        self.assertEqual(it_par["bucket"], "tool_call")
        self.assertEqual(it_par["source"], "toucan")
        self.assertEqual(it_par["subtype"], "toucan_parallel")
        # Default field preserved in sanitized schema
        self.assertEqual(it_par["sft"]["metadata"]["tools"][0]["function"]["parameters"]["properties"]["limit"]["default"], 5)
        # Preamble merged away: messages[1]=user, messages[2]=assistant(2 parallel tool_calls)
        self.assertEqual(it_par["sft"]["messages"][1]["role"], "user")
        self.assertEqual(len(it_par["sft"]["messages"][2]["tool_calls"]), 2)
        self.assertEqual(len(it_par["rl"][0]["label"]["tool_calls"]), 2)
        self.assertEqual(it_par["rl"][0]["metadata"]["subtype"], "toucan_parallel_call")

        # 2. Multi-turn with tool error -> recovery (Kimi-K2/Qwen3 schema with function_call + role="function")
        row_mt_err = {
            "uuid": "tc-mt-err",
            "subset_name": "multi-turn",
            "available_tools": json.loads(tools_json),
            "messages": [
                {"role": "system", "content": "<|im_system|>tool_declare..."},
                {"role": "user", "content": "Look up item bad_id and recover by searching docs."},
                {"role": "assistant", "content": "", "function_call": {"name": "mcp-fetch-item", "arguments": '{"id": "bad_id"}'}},
                {"role": "function", "name": "mcp-fetch-item", "content": '{"error": "404 Not Found: bad_id"}'},
                {"role": "assistant", "content": "", "function_call": {"name": "mcp-search-docs", "arguments": '{"query": "fallback item"}'}},
                {"role": "function", "name": "mcp-search-docs", "content": '{"hits": ["good_id"]}'},
                {"role": "assistant", "content": "Recovered via search: good_id."},
            ],
        }
        it_mt = bmg.convert_toucan_row(row_mt_err, "mt1", guards)
        self.assertIsNotNone(it_mt)
        self.assertEqual(it_mt["bucket"], "multi_turn")
        self.assertEqual(it_mt["subtype"], "toucan_mt_error_recovery")
        self.assertTrue(it_mt["sft"]["metadata"]["has_error_recovery"])
        rl_subs = [r["metadata"]["subtype"] for r in it_mt["rl"]]
        self.assertIn("toucan_error_recovery_call", rl_subs)

        # 3. Irrelevant subset & BFCL/tau2 leaks MUST be blocked
        row_irr = dict(row_par, subset_name="irrelevant")
        self.assertIsNone(bmg.convert_toucan_row(row_irr, "irr1", guards))

        row_bfcl_leak = dict(
            row_par,
            messages=json.dumps(
                [
                    {"role": "user", "content": "Retrieve the details for user 7890!"},
                    {"role": "tool_call", "content": "{'name': 'mcp-fetch-item', 'arguments': '{\"id\": \"7890\"}'}"},
                    {"role": "tool_response", "content": '{"ok": true}'},
                    {"role": "assistant", "content": "Done."},
                ]
            ),
        )
        self.assertIsNone(bmg.convert_toucan_row(row_bfcl_leak, "leak1", guards))

        row_tau2_leak = dict(
            row_par,
            messages=json.dumps(
                [
                    {"role": "user", "content": "Fetch order #W2378156 details."},
                    {"role": "tool_call", "content": "{'name': 'mcp-fetch-item', 'arguments': '{\"id\": \"#W2378156\"}'}"},
                    {"role": "tool_response", "content": '{"ok": true}'},
                    {"role": "assistant", "content": "Done."},
                ]
            ),
        )
        self.assertIsNone(bmg.convert_toucan_row(row_tau2_leak, "leak2", guards))

    def test_apigen_mt_conversion_and_tau2_leak_block(self) -> None:
        guards = self._empty_guards()
        tools_str = json.dumps(
            [
                {"name": "get_order", "description": "Get order", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}},
                {"name": "think", "description": "Think", "parameters": {"type": "object", "properties": {"thought": {"type": "string"}}}},
            ]
        )
        row_ok = {
            "system": "# Retail Agent Policy\nAlways verify before modifying orders.",
            "tools": tools_str,
            "conversations": [
                {"from": "human", "value": "Check my order #W9999111 please."},
                {"from": "function_call", "value": '{"name": "get_order", "arguments": {"order_id": "#W9999111"}}'},
                {"from": "observation", "value": '{"status": "delivered"}'},
                {"from": "function_call", "value": '{"name": "think", "arguments": {"thought": "Already delivered."}}'},
                {"from": "observation", "value": ""},
                {"from": "gpt", "value": "Your order #W9999111 is delivered. Could you confirm which item to return?"},
            ],
        }
        item = bmg.convert_apigen_mt_row(row_ok, 0, guards)
        self.assertIsNotNone(item)
        self.assertEqual(item["bucket"], "multi_turn")
        # RL must NOT grade `think` tool; should have get_order + clarify turn
        rl_behaviors = [r["label"]["expected_behavior"] for r in item["rl"]]
        self.assertIn("call", rl_behaviors)
        self.assertIn("clarify", rl_behaviors)
        for r in item["rl"]:
            for tc in r["label"]["tool_calls"]:
                self.assertNotEqual(tc["name"], "think")

        # Leaked tau2 order ID `#W2378156` MUST be blocked
        row_leak = dict(row_ok)
        row_leak["conversations"] = [
            {"from": "human", "value": "Please exchange order #W2378156."},
            {"from": "gpt", "value": "Sure, what is your zip code?"},
        ]
        self.assertIsNone(bmg.convert_apigen_mt_row(row_leak, 1, guards))

    def test_android_control_t3a_extraction(self) -> None:
        s0 = _enc_forest(
            [
                _enc_node(x1=50, y1=100, x2=400, y2=200, text="Search settings", editable=True, focused=True),
                _enc_node(x1=50, y1=250, x2=400, y2=350, text="Network & internet", clickable=True),
                _enc_node(x1=50, y1=400, x2=400, y2=500, text="Connected devices", clickable=True),
                _enc_node(x1=50, y1=550, x2=400, y2=650, text="Battery", clickable=True),
            ]
        )
        s1 = _enc_forest(
            [
                _enc_node(x1=50, y1=100, x2=400, y2=200, text="Wi-Fi", clickable=True),
                _enc_node(x1=50, y1=250, x2=400, y2=350, text="Airplane mode", clickable=True),
                _enc_node(x1=50, y1=400, x2=400, y2=500, text="Hotspot", clickable=True),
                _enc_node(x1=50, y1=550, x2=400, y2=650, text="VPN", clickable=True),
            ]
        )
        s2 = _enc_forest(
            [
                _enc_node(x1=50, y1=100, x2=400, y2=200, text="Wi-Fi Enabled", clickable=True),
                _enc_node(x1=50, y1=250, x2=400, y2=350, text="OfficeNet Connected", clickable=True),
                _enc_node(x1=50, y1=400, x2=400, y2=500, text="Add network", clickable=True),
                _enc_node(x1=50, y1=550, x2=400, y2=650, text="Saved networks", clickable=True),
            ]
        )
        fmap = {
            "goal": _enc_bytes_list_feature([b"Turn on Wi-Fi in Settings"]),
            "actions": _enc_bytes_list_feature(
                [
                    json.dumps({"action_type": "click", "x": 150, "y": 300}).encode("utf-8"),
                    json.dumps({"action_type": "click", "x": 150, "y": 150}).encode("utf-8"),
                ]
            ),
            "accessibility_trees": _enc_bytes_list_feature([s0, s1, s2]),
            "step_instructions": _enc_bytes_list_feature([b"Open Network & internet", b"Toggle Wi-Fi on"]),
        }
        items = bmg.extract_android_control_t3a_episode(
            fmap,
            episode_key="ac_test_0",
            rng=random.Random(1),
            terminal_keep_prob=1.0,
            infeasible_prob=1.0,
            summary_prob=1.0,
        )
        subtypes = {it["subtype"] for it in items}
        self.assertIn("t3a_click", subtypes)
        self.assertIn("t3a_complete", subtypes)
        self.assertIn("t3a_infeasible", subtypes)
        self.assertIn("t3a_summary", subtypes)

        # Verify intermediate steps enforce `must_not_complete=True` and final complete sets `False`
        for it in items:
            meta = it["rl"][0]["metadata"]
            if it["subtype"] == "t3a_click":
                self.assertTrue(meta["must_not_complete"])
            elif it["subtype"] == "t3a_complete":
                self.assertFalse(meta["must_not_complete"])
            elif it["subtype"] == "t3a_infeasible":
                self.assertTrue(meta["must_not_complete"])
                self.assertEqual(meta.get("infeasible_pool_version"), "v2")

    def test_cached_t3a_infeasible_refresh_expands_legacy_v1_goals(self) -> None:
        els = [
            t3a.UIElement(text=f"Row {k}", bbox=t3a.BoundingBox(0.0, 0.5, 0.1 * k, 0.1 * (k + 1)), bbox_pixels=t3a.BoundingBox(0, 540, 240 * k, 240 * (k + 1)), is_visible=True, is_clickable=True)
            for k in range(5)
        ]
        ui_desc, valid_idx = t3a.format_t3a_ui_elements_list(els, (1080, 2400))
        legacy_prompt = t3a.build_t3a_action_prompt(
            goal='Open "QuantumVault Pro" and export the latest report.',
            history=[
                'Step 1: Action selected: {"action_type": "open_app", "app_name": "QuantumVault Pro"}. Tried to open "QuantumVault Pro", but the screen did not change because the app may not be installed.',
                'Step 2: Action selected: {"action_type": "open_app", "app_name": "QuantumVault Pro"}. Retried opening "QuantumVault Pro" and confirmed the app is not installed on this device.',
            ],
            ui_elements_description=ui_desc,
        )
        legacy_resp = 'Reason: App missing.\nAction: {"action_type": "status", "goal_status": "infeasible"}'
        refreshed_goals = set()
        for idx in range(30):
            legacy_item = {
                "bucket": "android_t3a",
                "source": "android_control_t3a",
                "subtype": "t3a_infeasible",
                "group_key": f"ac_s00_e{idx:04d}_inf",
                "dedup_key": f"old_dk_{idx}",
                "sft": {
                    "messages": [{"role": "user", "content": legacy_prompt}, {"role": "assistant", "content": legacy_resp}],
                    "metadata": {"task_type": "android_t3a", "bucket": "android_t3a", "source": "android_control_t3a", "subtype": "t3a_infeasible", "group_key": f"ac_s00_e{idx:04d}_inf", "valid_indices": valid_idx, "must_not_complete": True},
                },
                "rl": [
                    {
                        "prompt": [{"role": "user", "content": legacy_prompt}],
                        "label": {"action_type": "status", "goal_status": "infeasible"},
                        "metadata": {"task_type": "android_t3a", "bucket": "android_t3a", "source": "android_control_t3a", "subtype": "t3a_infeasible", "group_key": f"ac_s00_e{idx:04d}_inf", "valid_indices": valid_idx, "must_not_complete": True},
                    }
                ],
            }
            new_item, did_refresh = bmg._refresh_cached_t3a_infeasible_item(legacy_item)
            self.assertTrue(did_refresh)
            self.assertEqual(new_item["sft"]["metadata"]["infeasible_pool_version"], "v2")
            self.assertEqual(new_item["rl"][0]["metadata"]["infeasible_pool_version"], "v2")
            new_prompt = new_item["rl"][0]["prompt"][0]["content"]
            self.assertNotIn('Action selected: {"action_type": "wait"}', new_prompt)
            self.assertIn("Step 2: Action selected:", new_prompt)
            g = bmg._extract_t3a_goal_from_prompt(new_prompt)
            self.assertTrue(g)
            refreshed_goals.add(g)
            # Re-running refresh on already-v2 item is a no-op
            _, second_refresh = bmg._refresh_cached_t3a_infeasible_item(new_item)
            self.assertFalse(second_refresh)
        # 30 identical legacy v1 items expand into many diverse v2 goals
        self.assertGreaterEqual(len(refreshed_goals), 15)

    def test_assembly_ratios_zero_overlap_and_smoke128(self) -> None:
        # Build synthetic items across all 3 buckets
        items: List[Dict[str, Any]] = []
        for i in range(120):
            sub = "when2call_call" if i < 70 else ("when2call_abstain" if i < 95 else "when2call_clarify")
            beh = "call" if i < 70 else ("abstain" if i < 95 else "clarify")
            tcs = [{"name": "fn_a", "arguments": {"x": i}}] if beh == "call" else []
            msg_u = {"role": "user", "content": f"Tool query {i}"}
            msg_a = {"role": "assistant", "content": "Please clarify?" if beh == "clarify" else "Sorry cannot."}
            items.append(
                {
                    "bucket": "tool_call",
                    "source": "when2call",
                    "subtype": sub,
                    "group_key": f"g_b1_{i}",
                    "dedup_key": f"dk_b1_{i}",
                    "sft": {"messages": [msg_u, msg_a], "metadata": {"bucket": "tool_call", "source": "when2call", "subtype": sub, "group_key": f"g_b1_{i}", "tools": []}},
                    "rl": [{"prompt": [msg_u], "label": {"expected_behavior": beh, "tool_calls": tcs}, "metadata": {"task_type": "tool_call", "bucket": "tool_call", "source": "when2call", "subtype": sub, "group_key": f"g_b1_{i}", "tools": []}}],
                    "dpo": [
                        {
                            "prompt": [msg_u],
                            "chosen": [msg_a],
                            "rejected": [{"role": "assistant", "content": f"Wrong response {i}"}],
                            "metadata": {"task_type": "tool_call", "bucket": "tool_call", "source": "when2call", "subtype": f"when2call_dpo_{beh}_vs_direct", "group_key": f"g_b1_{i}", "tools": []},
                        }
                    ],
                }
            )
        for i in range(80):
            sub = "apigen_mt_airline" if i % 2 == 0 else "toolace_mt"
            msg_u = {"role": "user", "content": f"Multi turn query {i}"}
            msg_a = {"role": "assistant", "content": "Response"}
            items.append(
                {
                    "bucket": "multi_turn",
                    "source": "apigen_mt",
                    "subtype": sub,
                    "group_key": f"g_b2_{i}",
                    "dedup_key": f"dk_b2_{i}",
                    "sft": {"messages": [msg_u, msg_a], "metadata": {"bucket": "multi_turn", "source": "apigen_mt", "subtype": sub, "group_key": f"g_b2_{i}", "tools": []}},
                    "rl": [{"prompt": [msg_u], "label": {"expected_behavior": "call", "tool_calls": [{"name": "fn_b", "arguments": {"i": i}}]}, "metadata": {"task_type": "tool_call", "bucket": "multi_turn", "source": "apigen_mt", "subtype": sub, "group_key": f"g_b2_{i}", "tools": []}}],
                }
            )
        for i in range(200):
            sub = "t3a_click" if i < 160 else ("t3a_infeasible" if i < 185 else "t3a_summary")
            if sub == "t3a_infeasible" and i < 170:
                # Include 10 stale wait-only infeasible items that MUST be filtered out!
                msg_u = {"role": "user", "content": f'Step 1: Action selected: {{"action_type": "wait"}}. Missing info {i}'}
            else:
                msg_u = {"role": "user", "content": f"Android T3A screen {i}"}
            msg_a = {"role": "assistant", "content": 'Reason: Tap.\nAction: {"action_type": "click", "index": 0}'}
            items.append(
                {
                    "bucket": "android_t3a",
                    "source": "android_control_t3a",
                    "subtype": sub,
                    "group_key": f"g_b3_{i}",
                    "dedup_key": f"dk_b3_{i}",
                    "sft": {"messages": [msg_u, msg_a], "metadata": {"bucket": "android_t3a", "source": "android_control_t3a", "subtype": sub, "group_key": f"g_b3_{i}", "tools": []}},
                    "rl": [{"prompt": [msg_u], "label": {"action_type": "click", "index": 0}, "metadata": {"task_type": "android_t3a", "bucket": "android_t3a", "source": "android_control_t3a", "subtype": sub, "group_key": f"g_b3_{i}", "valid_indices": [0], "must_not_complete": True}}],
                }
            )

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            audit = bmg.assemble_miles_global_datasets(items, out_dir, val_ratio=0.10, seed=42)
            self.assertEqual(audit["audit_gates"]["sft_train_val_prompt_overlap"], 0)
            self.assertEqual(audit["audit_gates"]["rl_train_val_prompt_overlap"], 0)
            self.assertEqual(audit["audit_gates"]["dpo_train_val_prompt_overlap"], 0)
            self.assertEqual(audit["audit_gates"]["dpo_train_vs_sft_rl_val_overlap"], 0)
            self.assertEqual(audit["audit_gates"]["dpo_val_vs_sft_rl_train_overlap"], 0)
            self.assertTrue(audit["audit_gates"]["all_zero"])
            self.assertEqual(audit["counts"]["stale_t3a_wait_infeasible_filtered"], 10)
            self.assertEqual(audit["health_metrics"]["t3a_stale_wait_infeasible_count"], 0)
            self.assertLessEqual(audit["health_metrics"]["t3a_infeasible_pct"], 2.5)
            self.assertGreater(audit["counts"]["dpo_train"], 0)
            self.assertGreater(audit["counts"]["dpo_val"], 0)
            pcts = audit["sft_train_bucket_pct"]
            self.assertAlmostEqual(pcts["tool_call"], 30.0, delta=3.0)
            self.assertAlmostEqual(pcts["multi_turn"], 25.0, delta=3.0)
            self.assertAlmostEqual(pcts["android_t3a"], 45.0, delta=3.0)
            self.assertEqual(audit["counts"]["sft_smoke_128"], 128)
            self.assertEqual(audit["counts"]["rl_smoke_128"], 128)
            self.assertTrue((out_dir / "sft_smoke_128.jsonl").is_file())
            self.assertTrue((out_dir / "dpo_train.jsonl").is_file())
            self.assertTrue((out_dir / "dpo_val.jsonl").is_file())
            self.assertTrue((out_dir / "manifest.json").is_file())
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            for fname in ("sft_train", "sft_val", "sft_smoke_128", "rl_train", "rl_val", "rl_smoke_128", "dpo_train", "dpo_val"):
                self.assertIn(fname, manifest["files"])
                self.assertEqual(len(manifest["files"][fname]["sha256"]), 64)
            smoke_pct = audit["rl_smoke_128_bucket_pct"]
            self.assertAlmostEqual(smoke_pct["tool_call"], 30.0, delta=3.0)
            self.assertAlmostEqual(smoke_pct["multi_turn"], 25.0, delta=3.0)
            self.assertAlmostEqual(smoke_pct["android_t3a"], 45.0, delta=3.0)

    def test_android_control_gxml_extraction_ir_rerender_and_heldout(self) -> None:
        import audit_commander_dataset as audit_mod
        import raw_ui_ir as ir

        s0 = _enc_forest(
            [
                _enc_node(x1=50, y1=100, x2=400, y2=200, text="Search settings", editable=True, focused=True),
                _enc_node(x1=50, y1=250, x2=400, y2=350, text="Network & internet", clickable=True),
                _enc_node(x1=50, y1=400, x2=400, y2=500, text="Connected devices", clickable=True),
                _enc_node(x1=50, y1=550, x2=400, y2=650, text="Battery", clickable=True),
            ]
        )
        s1 = _enc_forest(
            [
                _enc_node(x1=50, y1=100, x2=400, y2=200, text="Wi-Fi", clickable=True),
                _enc_node(x1=50, y1=250, x2=400, y2=350, text="Airplane mode", clickable=True),
                _enc_node(x1=50, y1=400, x2=400, y2=500, text="Hotspot", clickable=True),
                _enc_node(x1=50, y1=550, x2=400, y2=650, text="VPN", clickable=True),
            ]
        )
        s2 = _enc_forest(
            [
                _enc_node(x1=50, y1=100, x2=400, y2=200, text="Wi-Fi Enabled", clickable=True),
                _enc_node(x1=50, y1=250, x2=400, y2=350, text="OfficeNet Connected", clickable=True),
                _enc_node(x1=50, y1=400, x2=400, y2=500, text="Add network", clickable=True),
                _enc_node(x1=50, y1=550, x2=400, y2=650, text="Saved networks", clickable=True),
            ]
        )
        fmap = {
            "goal": _enc_bytes_list_feature([b"Turn on Wi-Fi in Settings"]),
            "actions": _enc_bytes_list_feature(
                [
                    json.dumps({"action_type": "click", "x": 150, "y": 300}).encode("utf-8"),
                    json.dumps({"action_type": "click", "x": 150, "y": 150}).encode("utf-8"),
                ]
            ),
            "accessibility_trees": _enc_bytes_list_feature([s0, s1, s2]),
            "step_instructions": _enc_bytes_list_feature([b"Open Network & internet", b"Toggle Wi-Fi on"]),
        }

        # Heldout package must be rejected cleanly
        snaps_ho, items_ho = bmg.extract_android_control_gxml_episode(
            fmap,
            episode_key="ac_gxml_ho",
            rng=random.Random(1),
            heldout_pkgs={"com.android.settings"},
        )
        self.assertEqual(snaps_ho, [])
        self.assertEqual(items_ho, [])

        # Default v3 (`t3a_gxml_v2`): official T3A outer shell + 0-based `gxml_v2` UI
        snaps, items = bmg.extract_android_control_gxml_episode(
            fmap,
            episode_key="ac_gxml_0",
            rng=random.Random(1),
            terminal_keep_prob=1.0,
            infeasible_prob=1.0,
            summary_prob=1.0,
        )
        subtypes = {it["subtype"] for it in items}
        self.assertIn("t3a_click", subtypes)
        self.assertIn("t3a_complete", subtypes)
        self.assertIn("t3a_infeasible", subtypes)
        self.assertIn("t3a_summary", subtypes)
        for it in items:
            self.assertEqual(it["bucket"], "android_gxml")
            sft_msgs = it["sft"]["messages"]
            self.assertEqual([m["role"] for m in sft_msgs], ["user", "assistant"])
            self.assertEqual([m["role"] for m in it["rl"][0]["prompt"]], ["user"])
            u_txt = sft_msgs[0]["content"]
            self.assertTrue(u_txt.startswith(t3a.PROMPT_PREFIX.format()))
            self.assertNotIn("UIElement(", u_txt)
            meta = it["rl"][0]["metadata"]
            self.assertEqual(meta["ui_format"], "t3a_gxml_v2")
            self.assertEqual(meta["schema_version"], "gxml_v2")
            self.assertEqual(meta["pruner_hash"], ir.compute_pruner_hash())
            self.assertEqual(meta["prompt_hash"], t3a.get_t3a_prompt_hash())
            self.assertIsNone(meta["tools"])
            self.assertNotIn("tools", it["rl"][0])
            if it["subtype"] == "t3a_summary":
                self.assertEqual(meta["task_type"], "android_t3a_summary")
            else:
                self.assertEqual(meta["task_type"], "android_t3a")
                v_idx = meta["valid_indices"]
                self.assertEqual(v_idx, list(range(len(v_idx))))
                self.assertGreaterEqual(len(v_idx), 3)
            if it["subtype"] == "t3a_click":
                self.assertTrue(meta["must_not_complete"])
                self.assertIn("acceptable_alts", it["rl"][0]["label"])
                self.assertIn("acceptable_alts", meta)
                self.assertTrue(0 <= it["rl"][0]["label"]["index"] < len(meta["valid_indices"]))
            elif it["subtype"] == "t3a_complete":
                self.assertFalse(meta["must_not_complete"])
                self.assertEqual(it["rl"][0]["label"], {"action_type": "status", "goal_status": "complete"})
            elif it["subtype"] == "t3a_infeasible":
                self.assertTrue(meta["must_not_complete"])
                self.assertEqual(it["rl"][0]["label"], {"action_type": "status", "goal_status": "infeasible"})
                self.assertEqual(meta.get("infeasible_pool_version"), "v2")
                self.assertNotIn('Action selected: {"action_type": "wait"}', u_txt)

        # Option B: unfiltered IR MUST store ALL raw steps (0..len(act_blobs)-1) + final screen (len(act_blobs))
        # with NO baked-in `_inf` snapshots!
        self.assertEqual([s.step_idx for s in snaps], [0, 1, 2])
        self.assertTrue(snaps[-1].metadata.get("is_final_screen"))
        self.assertFalse(any(s.episode_id.endswith("_inf") for s in snaps))

        # Persist IR shard & re-render offline with zero GCS download -> exact byte parity!
        with tempfile.TemporaryDirectory() as td:
            ir_path = Path(td) / "ac_ir_00.jsonl.gz"
            gxml_path = Path(td) / "ac_gxml_00.jsonl"
            ir.write_snapshots_gz(ir_path, snaps)
            rerendered, rr_tel = bmg.render_gxml_items_from_ir_shard(
                ir_path,
                summary_prob=1.0,
                terminal_keep_prob=1.0,
                infeasible_prob=1.0,
                return_telemetry=True,
            )
            self.assertEqual(len(rerendered), len(items))
            self.assertEqual(rr_tel["raw_non_wait_steps"], 2)
            self.assertEqual(rr_tel["mapped_steps"], 2)
            self.assertEqual(rr_tel["target_drop_rate"], 0.0)
            for orig, rr_it in zip(items, rerendered):
                self.assertEqual(orig["sft"]["messages"], rr_it["sft"]["messages"])
                self.assertEqual(orig["rl"][0]["label"], rr_it["rl"][0]["label"])
                self.assertTrue(rr_it["sft"]["messages"][0]["content"].endswith("Your Answer:\n") or rr_it["subtype"] == "t3a_summary")
            # Cache validation checks ui_format + schema_version + pruner_hash + prompt_hash
            bmg._atomic_write_jsonl(gxml_path, rerendered)
            self.assertTrue(
                bmg._rendered_gxml_shard_matches_pruner(
                    gxml_path, "gxml_v2", ir.compute_pruner_hash(), t3a.get_t3a_prompt_hash(), ui_format="t3a_gxml_v2"
                )
            )
            self.assertFalse(
                bmg._rendered_gxml_shard_matches_pruner(
                    gxml_path, "gxml_v2", ir.compute_pruner_hash(), "stale_prompt", ui_format="t3a_gxml_v2"
                )
            )
            self.assertFalse(
                bmg._rendered_gxml_shard_matches_pruner(
                    gxml_path, "gxml_v2", ir.compute_pruner_hash(), t3a.get_t3a_prompt_hash(), ui_format="v1compat_gxml_v2"
                )
            )

        # Verify `miles_reward` t3a_gxml_v2 (0-based) AND android_gxml (commander_xml) scoring branches
        t3a_gxml_meta = {
            "task_type": "android_t3a",
            "bucket": "android_gxml",
            "ui_format": "t3a_gxml_v2",
            "valid_indices": [0, 1, 2],
            "index_labels": {"0": "Wi-Fi", "1": "Wi-Fi Settings", "2": "Battery"},
            "must_not_complete": True,
            "acceptable_alts": [{"action_type": "click", "index": 1}],
        }
        t3a_gxml_lbl = {"action_type": "click", "index": 0, "acceptable_alts": [{"action_type": "click", "index": 1}]}
        self.assertEqual(
            mr.score_miles_sample('Reason: Tap Wi-Fi.\nAction: {"action_type":"click","index":0}', t3a_gxml_lbl, t3a_gxml_meta)["score"],
            1.0,
        )
        self.assertEqual(
            mr.score_miles_sample('Reason: Tap wrapper.\nAction: {"action_type":"click","index":1}', t3a_gxml_lbl, t3a_gxml_meta)["score"],
            1.0,
        )
        # Off-by-one index=3 (out of 0..2) and negative index=-1 -> -0.75
        self.assertEqual(
            mr.score_miles_sample('Reason: Tap 3.\nAction: {"action_type":"click","index":3}', t3a_gxml_lbl, t3a_gxml_meta)["score"],
            -0.75,
        )
        self.assertEqual(
            mr.score_miles_sample('Reason: Tap -1.\nAction: {"action_type":"click","index":-1}', t3a_gxml_lbl, t3a_gxml_meta)["score"],
            -0.75,
        )
        self.assertEqual(
            mr.score_miles_sample('Reason: Done.\nAction: {"action_type":"status","goal_status":"complete"}', t3a_gxml_lbl, t3a_gxml_meta)["score"],
            -1.0,
        )

        # Legacy `android_gxml` / `commander_xml` reward remains 100% intact for Android APK
        gxml_meta = {
            "task_type": "android_gxml",
            "valid_ids": [1, 2, 3],
            "excluded_ids": [],
            "disabled_ids": [],
            "id_labels": {"1": "Wi-Fi", "2": "Wi-Fi Settings", "3": "Battery"},
            "must_not_complete": True,
            "acceptable_alt_ids": [2],
        }
        gxml_lbl = {"action": "click_id", "id": 1, "label": "Wi-Fi"}
        self.assertEqual(mr.score_miles_sample('{"action":"click_id","id":1,"label":"Wi-Fi"}', gxml_lbl, gxml_meta)["score"], 1.0)
        self.assertEqual(mr.score_miles_sample('{"action":"click_id","id":2,"label":"Wi-Fi Settings"}', gxml_lbl, gxml_meta)["score"], 1.0)
        self.assertEqual(mr.score_miles_sample('{"action":"terminate","status":"done"}', gxml_lbl, gxml_meta)["score"], -1.0)
        inf_lbl = {"action": "terminate", "status": "fail"}
        self.assertEqual(mr.score_miles_sample('{"action":"terminate","status":"fail"}', inf_lbl, gxml_meta)["score"], 1.0)
        self.assertEqual(mr.score_miles_sample('{"action":"terminate","status":"infeasible"}', inf_lbl, gxml_meta)["score"], 1.0)
        self.assertEqual(mr.score_miles_sample('{"action":"terminate","status":"done"}', inf_lbl, gxml_meta)["score"], -1.0)
        self.assertEqual(mr.score_miles_sample('{"action":"terminate"}', inf_lbl, gxml_meta)["score"], -1.0)
        done_meta = dict(gxml_meta, must_not_complete=False)
        done_lbl = {"action": "terminate", "status": "done"}
        self.assertEqual(mr.score_miles_sample('{"action":"terminate","status":"done"}', done_lbl, done_meta)["score"], 1.0)
        self.assertEqual(mr.score_miles_sample('{"action":"terminate"}', done_lbl, done_meta)["score"], 1.0)

        # Verify full `miles_global_v3` (`t3a_gxml_v2`) assembly + `audit_miles_v3_dir` quality gate
        v3_items: List[Dict[str, Any]] = []
        for i in range(120):
            sub = "when2call_call" if i < 70 else ("when2call_abstain" if i < 95 else "when2call_clarify")
            beh = "call" if i < 70 else ("abstain" if i < 95 else "clarify")
            tcs = [{"name": "fn_a", "arguments": {"x": i}}] if beh == "call" else []
            msg_u = {"role": "user", "content": f"Tool query v3 {i}"}
            msg_a = {"role": "assistant", "content": "Please clarify?" if beh == "clarify" else "Sorry cannot."}
            v3_items.append(
                {
                    "bucket": "tool_call",
                    "source": "when2call",
                    "subtype": sub,
                    "group_key": f"v3_b1_{i}",
                    "dedup_key": f"v3_dk_b1_{i}",
                    "sft": {"messages": [msg_u, msg_a], "metadata": {"bucket": "tool_call", "source": "when2call", "subtype": sub, "group_key": f"v3_b1_{i}", "tools": []}},
                    "rl": [{"prompt": [msg_u], "label": {"expected_behavior": beh, "tool_calls": tcs}, "metadata": {"task_type": "tool_call", "bucket": "tool_call", "source": "when2call", "subtype": sub, "group_key": f"v3_b1_{i}", "tools": []}}],
                    "dpo": [
                        {
                            "prompt": [msg_u],
                            "chosen": [msg_a],
                            "rejected": [{"role": "assistant", "content": f"Wrong v3 {i}"}],
                            "metadata": {"task_type": "tool_call", "bucket": "tool_call", "source": "when2call", "subtype": f"when2call_dpo_{beh}_vs_direct", "group_key": f"v3_b1_{i}", "tools": []},
                        }
                    ],
                }
            )
        for i in range(80):
            msg_u = {"role": "user", "content": f"Multi turn v3 {i}"}
            msg_a = {"role": "assistant", "content": "Done."}
            v3_items.append(
                {
                    "bucket": "multi_turn",
                    "source": "toucan",
                    "subtype": "toucan_mt",
                    "group_key": f"v3_b2_{i}",
                    "dedup_key": f"v3_dk_b2_{i}",
                    "sft": {"messages": [msg_u, msg_a], "metadata": {"bucket": "multi_turn", "source": "toucan", "subtype": "toucan_mt", "group_key": f"v3_b2_{i}", "tools": []}},
                    "rl": [{"prompt": [msg_u], "label": {"expected_behavior": "call", "tool_calls": [{"name": "fn_b", "arguments": {"i": i}}]}, "metadata": {"task_type": "tool_call", "bucket": "multi_turn", "source": "toucan", "subtype": "toucan_mt", "group_key": f"v3_b2_{i}", "tools": []}}],
                }
            )
        for i in range(200):
            gxml_ui = f"<header>\n[0]Back|[1]Wi-Fi\n<list scroll>\n<c>[2]Option {i}|[3]Details {i}</c>"
            if i >= 185:
                # Summary row
                after_ui = f"<header>\n[0]Back|[1]Wi-Fi On\n<list scroll>\n<c>[2]Connected {i}|[3]Forget</c>"
                u_txt = t3a.build_t3a_summary_prompt(
                    goal=f"Turn on feature {i}",
                    action='{"action_type": "click", "index": 1}',
                    reason='Tap "Wi-Fi" (UI element 1).',
                    before_elements=gxml_ui,
                    after_elements=after_ui,
                ).strip()
                asst_txt = f'Tapped "Wi-Fi" (element 1) for feature {i} and the screen updated.'
                lbl_d = {"summary": asst_txt}
                it_row = bmg._package_t3a_gxml_step_item(
                    prompt=u_txt,
                    response=asst_txt,
                    label=lbl_d,
                    valid_indices=[],
                    index_labels={},
                    must_not_complete=False,
                    subtype="t3a_summary",
                    group_key=f"v3_b3_{i}",
                    pkg="com.android.settings",
                    dedup_key=f"v3_dk_b3_{i}",
                    schema_version="gxml_v2",
                    pruner_hash=ir.compute_pruner_hash(),
                    prompt_hash=t3a.get_t3a_prompt_hash(),
                    est_tokens=ir.est_tok(gxml_ui) + ir.est_tok(after_ui),
                    task_type="android_t3a_summary",
                )
            elif i >= 170:
                synth = t3a.synthesize_t3a_infeasible_from_ui_desc(gxml_ui, rng=random.Random(i), variant=i)
                self.assertIsNotNone(synth)
                u_txt, asst_txt, lbl_d, _ = synth
                it_row = bmg._package_t3a_gxml_step_item(
                    prompt=u_txt,
                    response=asst_txt,
                    label=lbl_d,
                    valid_indices=[0, 1, 2, 3],
                    index_labels={"0": "Back", "1": "Wi-Fi", "2": f"Option {i}", "3": f"Details {i}"},
                    must_not_complete=True,
                    subtype="t3a_infeasible",
                    group_key=f"v3_b3_{i}",
                    pkg="com.android.settings",
                    dedup_key=f"v3_dk_b3_{i}",
                    schema_version="gxml_v2",
                    pruner_hash=ir.compute_pruner_hash(),
                    prompt_hash=t3a.get_t3a_prompt_hash(),
                    est_tokens=ir.est_tok(gxml_ui),
                    task_type="android_t3a",
                    infeasible_pool_version="v2",
                )
            else:
                u_txt = t3a.build_t3a_action_prompt(
                    goal=f"Turn on feature {i}",
                    history=[],
                    ui_elements_description=gxml_ui,
                ).strip()
                asst_txt = 'Reason: Tap "Wi-Fi" (UI element 1).\nAction: {"action_type": "click", "index": 1}'
                lbl_d = {"action_type": "click", "index": 1}
                alts_d = [{"action_type": "click", "index": 2}] if i % 2 == 0 else []
                it_row = bmg._package_t3a_gxml_step_item(
                    prompt=u_txt,
                    response=asst_txt,
                    label=lbl_d,
                    valid_indices=[0, 1, 2, 3],
                    index_labels={"0": "Back", "1": "Wi-Fi", "2": f"Option {i}", "3": f"Details {i}"},
                    must_not_complete=True,
                    subtype="t3a_click",
                    group_key=f"v3_b3_{i}",
                    pkg="com.android.settings",
                    dedup_key=f"v3_dk_b3_{i}",
                    schema_version="gxml_v2",
                    pruner_hash=ir.compute_pruner_hash(),
                    prompt_hash=t3a.get_t3a_prompt_hash(),
                    est_tokens=ir.est_tok(gxml_ui),
                    task_type="android_t3a",
                    acceptable_alts=alts_d,
                )
            self.assertIsNotNone(it_row)
            v3_items.append(it_row)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            audit = bmg.assemble_miles_global_datasets(
                v3_items,
                out_dir,
                val_ratio=0.10,
                seed=42,
                gui_format="t3a_gxml_v2",
                dataset_version="miles_global_v3",
            )
            self.assertEqual(audit["dataset_version"], "miles_global_v3")
            self.assertEqual(audit["gui_format"], "t3a_gxml_v2")
            self.assertEqual(audit["ui_format"], "t3a_gxml_v2")
            self.assertEqual(audit["schema_version"], "gxml_v2")
            self.assertTrue(audit["audit_gates"]["all_zero"])
            self.assertLessEqual(audit["health_metrics"]["gxml_infeasible_pct"], 2.5)
            self.assertGreater(audit["health_metrics"]["gxml_infeasible_unique_goals"], 0)
            self.assertGreater(audit["health_metrics"]["gxml_summary_pct"], 0.0)
            pcts = audit["sft_train_bucket_pct"]
            self.assertAlmostEqual(pcts["tool_call"], 30.0, delta=3.0)
            self.assertAlmostEqual(pcts["multi_turn"], 25.0, delta=3.0)
            self.assertAlmostEqual(pcts["android_gxml"], 45.0, delta=3.0)
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["dataset_version"], "miles_global_v3")
            self.assertEqual(manifest["ui_format"], "t3a_gxml_v2")
            self.assertEqual(manifest["schema_version"], "gxml_v2")
            self.assertEqual(manifest["pruner_hash"], ir.compute_pruner_hash())
            self.assertEqual(manifest["prompt_hash"], t3a.get_t3a_prompt_hash())
            # Verify `audit_commander_dataset.audit_miles_v3_dir` passes cleanly with 0 issues
            audit_rep = audit_mod.audit_miles_v3_dir(out_dir, expected_schema="gxml_v2")
            self.assertTrue(audit_rep["passed"], f"audit_miles_v3_dir issues: {audit_rep.get('issue_samples')}")
            self.assertEqual(audit_rep["issues"], {})
            self.assertEqual(audit_rep["ui_formats"], ["t3a_gxml_v2"])
            self.assertEqual(audit_rep["prompt_hashes"], [t3a.get_t3a_prompt_hash()])
            self.assertTrue(audit_rep["zero_overlap_gates"]["all_zero"])
            self.assertGreater(audit_rep["gxml_sft_audited"], 0)
            self.assertGreater(audit_rep["gxml_rl_audited"], 0)

            # Negative audit check: 1-based off-by-one [1]..[4] or UIElement( leak MUST fail audit!
            bad_dir = Path(td) / "bad_v3"
            bad_dir.mkdir()
            bad_ui = "<header>\n[1]Back|[2]Wi-Fi\n<list scroll>\n<c>[3]Opt|[4]Det</c>"
            bad_prompt = t3a.build_t3a_action_prompt(goal="Click Wi-Fi", history=[], ui_elements_description=bad_ui).strip()
            bad_sft = {
                "messages": [
                    {"role": "user", "content": bad_prompt},
                    {"role": "assistant", "content": 'Reason: Tap.\nAction: {"action_type": "click", "index": 4}'},
                ],
                "metadata": {
                    "tools": None,
                    "task_type": "android_t3a",
                    "bucket": "android_gxml",
                    "ui_format": "t3a_gxml_v2",
                    "schema_version": "gxml_v2",
                    "pruner_hash": ir.compute_pruner_hash(),
                    "prompt_hash": t3a.get_t3a_prompt_hash(),
                    "valid_indices": [0, 1, 2, 3],
                    "group_key": "bad_0",
                },
            }
            (bad_dir / "sft_train.jsonl").write_text(json.dumps(bad_sft) + "\n", encoding="utf-8")
            bad_rep = audit_mod.audit_miles_v3_dir(bad_dir, expected_schema="gxml_v2")
            self.assertFalse(bad_rep["passed"])
            self.assertIn("non_0based_contiguous_ids", bad_rep["issues"])
            self.assertIn("t3a_target_index_out_of_range", bad_rep["issues"])

    def test_option_b_unfiltered_ir_render_time_filtering_and_telemetry(self) -> None:
        import raw_ui_ir as ir

        # Build 7 screens (6 actions + 1 final screen):
        #   step 0: valid click -> maps
        #   step 1: `wait` -> stored in IR, dropped at render time (NOT in raw_non_wait_steps)
        #   step 2: <3 elements screen -> stored in IR, skipped at render time
        #   step 3: pruned no-op (identical screen to step 4) -> stored in IR, skipped at render time
        #   step 4: click off-element (misses all widgets) -> stored in IR, fails target mapping
        #   step 5: valid click -> maps
        #   step 6: final screen (`is_final_screen=True`) -> stored in IR even with terminal_keep_prob=0.0
        s0 = _enc_forest(
            [
                _enc_node(x1=50, y1=100, x2=400, y2=200, text="Search settings", editable=True),
                _enc_node(x1=50, y1=250, x2=400, y2=350, text="Network", clickable=True),
                _enc_node(x1=50, y1=400, x2=400, y2=500, text="Battery", clickable=True),
                _enc_node(x1=50, y1=550, x2=400, y2=650, text="Display", clickable=True),
            ]
        )
        s1 = _enc_forest(
            [
                _enc_node(x1=50, y1=100, x2=400, y2=200, text="Wi-Fi", clickable=True),
                _enc_node(x1=50, y1=250, x2=400, y2=350, text="Mobile data", clickable=True),
                _enc_node(x1=50, y1=400, x2=400, y2=500, text="Hotspot", clickable=True),
                _enc_node(x1=50, y1=550, x2=400, y2=650, text="VPN", clickable=True),
            ]
        )
        s2_sparse = _enc_forest(
            [
                _enc_node(x1=50, y1=100, x2=400, y2=200, text="Loading", clickable=True),
                _enc_node(x1=50, y1=250, x2=400, y2=350, text="Cancel", clickable=True),
            ]
        )
        s3_dup = _enc_forest(
            [
                _enc_node(x1=50, y1=100, x2=400, y2=200, text="Alpha", clickable=True),
                _enc_node(x1=50, y1=250, x2=400, y2=350, text="Beta", clickable=True),
                _enc_node(x1=50, y1=400, x2=400, y2=500, text="Gamma", clickable=True),
                _enc_node(x1=50, y1=550, x2=400, y2=650, text="Delta", clickable=True),
            ]
        )
        s4_dup = s3_dup
        s5 = _enc_forest(
            [
                _enc_node(x1=50, y1=100, x2=400, y2=200, text="Enable Wi-Fi", clickable=True),
                _enc_node(x1=50, y1=250, x2=400, y2=350, text="Saved networks", clickable=True),
                _enc_node(x1=50, y1=400, x2=400, y2=500, text="Preferences", clickable=True),
                _enc_node(x1=50, y1=550, x2=400, y2=650, text="Data usage", clickable=True),
            ]
        )
        s6_final = _enc_forest(
            [
                _enc_node(x1=50, y1=100, x2=400, y2=200, text="Wi-Fi On", clickable=True),
                _enc_node(x1=50, y1=250, x2=400, y2=350, text="OfficeNet", clickable=True),
                _enc_node(x1=50, y1=400, x2=400, y2=500, text="Add network", clickable=True),
                _enc_node(x1=50, y1=550, x2=400, y2=650, text="Share", clickable=True),
            ]
        )
        fmap = {
            "goal": _enc_bytes_list_feature([b"Turn on Wi-Fi in Settings"]),
            "actions": _enc_bytes_list_feature(
                [
                    json.dumps({"action_type": "click", "x": 150, "y": 300}).encode("utf-8"),  # step 0: Network (maps)
                    json.dumps({"action_type": "wait"}).encode("utf-8"),                       # step 1: wait (dropped)
                    json.dumps({"action_type": "click", "x": 150, "y": 150}).encode("utf-8"),  # step 2: <3 elems (skipped)
                    json.dumps({"action_type": "click", "x": 150, "y": 150}).encode("utf-8"),  # step 3: noop (skipped)
                    json.dumps({"action_type": "click", "x": 980, "y": 2350}).encode("utf-8"), # step 4: miss (unmapped)
                    json.dumps({"action_type": "click", "x": 150, "y": 150}).encode("utf-8"),  # step 5: Enable Wi-Fi (maps)
                ]
            ),
            "accessibility_trees": _enc_bytes_list_feature([s0, s1, s2_sparse, s3_dup, s4_dup, s5, s6_final]),
        }

        tel: Dict[str, Any] = {}
        snaps, items = bmg.extract_android_control_gxml_episode(
            fmap,
            episode_key="ac_optb_0",
            rng=random.Random(1),
            terminal_keep_prob=0.0,
            infeasible_prob=0.0,
            summary_prob=0.0,
            telemetry_out=tel,
        )
        # Unfiltered IR preserves ALL 6 action steps + final screen step_idx=6!
        self.assertEqual([s.step_idx for s in snaps], [0, 1, 2, 3, 4, 5, 6])
        self.assertTrue(snaps[-1].metadata.get("is_final_screen"))
        self.assertEqual(snaps[1].gt_action_raw.get("action_type"), "wait")
        self.assertEqual(len(items), 2)
        self.assertEqual([it["subtype"] for it in items], ["t3a_click", "t3a_click"])
        self.assertEqual(tel["raw_total_steps"], 6)
        self.assertEqual(tel["raw_wait_steps"], 1)
        self.assertEqual(tel["raw_non_wait_steps"], 5)
        self.assertEqual(tel["skipped_lt3_elements"], 1)
        self.assertEqual(tel["skipped_noop"], 1)
        self.assertEqual(tel["eligible_non_noop_steps"], 3)
        self.assertEqual(tel["mapped_steps"], 2)
        self.assertEqual(tel["unmapped_target_steps"], 1)
        self.assertAlmostEqual(tel["target_drop_rate"], 0.6, places=4)
        self.assertAlmostEqual(tel["non_noop_target_drop_rate"], round(1 / 3, 4), places=4)

        # Re-rendering the SAME unfiltered IR with terminal_keep_prob=1.0 & infeasible_prob=1.0 emits both!
        items_full, tel_full = bmg.render_t3a_gxml_items_from_snapshots(
            snaps,
            summary_prob=0.0,
            terminal_keep_prob=1.0,
            infeasible_prob=1.0,
            return_telemetry=True,
        )
        subs_full = [it["subtype"] for it in items_full]
        self.assertIn("t3a_complete", subs_full)
        self.assertIn("t3a_infeasible", subs_full)
        self.assertEqual(tel_full["terminal_emitted"], 1)
        self.assertEqual(tel_full["infeasible_emitted"], 1)
        # Infeasible item shares base episode group_key (no `_inf` split leak!)
        for it in items_full:
            self.assertEqual(it["group_key"], "ac_optb_0")
            self.assertEqual(it["sft"]["metadata"]["group_key"], "ac_optb_0")

        # Forbidden commit click aborts episode (`blocked_danger=True`) -> suppresses post-commit steps & t3a_complete
        s_pay = _enc_forest(
            [
                _enc_node(x1=50, y1=100, x2=400, y2=200, text="Order summary", clickable=True),
                _enc_node(x1=50, y1=250, x2=400, y2=350, text="Pay Now", clickable=True),
                _enc_node(x1=50, y1=400, x2=400, y2=500, text="Back", clickable=True),
                _enc_node(x1=50, y1=550, x2=400, y2=650, text="Help", clickable=True),
            ]
        )
        fmap_danger = {
            "goal": _enc_bytes_list_feature([b"Review cart details in app"]),
            "actions": _enc_bytes_list_feature(
                [
                    json.dumps({"action_type": "click", "x": 150, "y": 300}).encode("utf-8"),  # step 0: Network (safe)
                    json.dumps({"action_type": "click", "x": 150, "y": 150}).encode("utf-8"),  # step 1: Wi-Fi (safe)
                    json.dumps({"action_type": "click", "x": 150, "y": 300}).encode("utf-8"),  # step 2: Pay Now (FORBIDDEN!)
                    json.dumps({"action_type": "click", "x": 150, "y": 150}).encode("utf-8"),  # step 3: post-commit (MUST DROP)
                ]
            ),
            "accessibility_trees": _enc_bytes_list_feature([s0, s1, s_pay, s5, s6_final]),
        }
        tel_d: Dict[str, Any] = {}
        snaps_d, items_d = bmg.extract_android_control_gxml_episode(
            fmap_danger,
            episode_key="ac_danger_0",
            rng=random.Random(1),
            terminal_keep_prob=1.0,
            infeasible_prob=0.0,
            summary_prob=0.0,
            telemetry_out=tel_d,
        )
        # All 5 raw snapshots still saved in unfiltered IR, but render-time stops at Pay Now!
        self.assertEqual(len(snaps_d), 5)
        self.assertEqual(tel_d["skipped_danger_break"], 1)
        self.assertEqual(len(items_d), 2)
        self.assertNotIn("t3a_complete", [it["subtype"] for it in items_d])

        # Backward compatibility: legacy pre-filtered IR (without `ir_unfiltered` / `is_final_screen`)
        # still emits legacy `is_terminal=True` WITHOUT double-applying `terminal_keep_prob`!
        raw_root_fin, sw_f, sh_f, pkg_f = ir.ac_forest_to_raw_tree(s6_final)
        raw_root_0, sw_0, sh_0, pkg_0 = ir.ac_forest_to_raw_tree(s0)
        legacy_snaps = [
            ir.RawUiSnapshot(
                source="android_control",
                episode_id="ac_legacy_0",
                step_idx=0,
                goal="Turn on Wi-Fi",
                screen_w=sw_0,
                screen_h=sh_0,
                act_short="Settings",
                pkg=pkg_0,
                raw_tree=ir.raw_xml_node_to_dict(raw_root_0),
                gt_action_raw={"action_type": "click", "x": 150, "y": 300},
                metadata={"must_not_complete": True},
            ),
            ir.RawUiSnapshot(
                source="android_control",
                episode_id="ac_legacy_0",
                step_idx=2,
                goal="Turn on Wi-Fi",
                screen_w=sw_f,
                screen_h=sh_f,
                act_short="Settings",
                pkg=pkg_f,
                raw_tree=ir.raw_xml_node_to_dict(raw_root_fin),
                gt_action_raw={"action": "terminate", "status": "done"},
                metadata={"must_not_complete": False, "is_terminal": True},
            ),
            ir.RawUiSnapshot(
                source="android_control",
                episode_id="ac_legacy_0_inf",
                step_idx=0,
                goal="Open missing app",
                screen_w=sw_0,
                screen_h=sh_0,
                act_short="Settings",
                pkg=pkg_0,
                raw_tree=ir.raw_xml_node_to_dict(raw_root_0),
                gt_action_raw={"action": "terminate", "status": "fail"},
                metadata={"is_infeasible": True, "must_not_complete": True},
            ),
        ]
        leg_items = bmg.render_t3a_gxml_items_from_snapshots(
            legacy_snaps, summary_prob=0.0, terminal_keep_prob=0.0, infeasible_prob=0.0
        )
        leg_subs = [it["subtype"] for it in leg_items]
        self.assertEqual(sorted(leg_subs), ["t3a_click", "t3a_complete", "t3a_infeasible"])
        # Even legacy `_inf` episode gets stripped base group_key!
        self.assertTrue(all(it["group_key"] == "ac_legacy_0" for it in leg_items))

    def test_when2call_dedup_prompt_fp_tools_and_contradiction_resolution(self) -> None:
        guards = self._empty_guards()
        tool_a = json.dumps(
            {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "dict", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            }
        )
        tool_b = json.dumps(
            {
                "name": "book_flight",
                "description": "Book flight",
                "parameters": {"type": "dict", "properties": {"dest": {"type": "string"}}, "required": ["dest"]},
            }
        )
        pref_call = {
            "tools": [tool_a],
            "messages": [{"role": "user", "content": "What is the weather in Tokyo?"}],
            "chosen_response": {
                "role": "assistant",
                "content": '<TOOLCALL>[{"name": "get_weather", "arguments": {"city": "Tokyo"}}]</TOOLCALL>',
            },
            "rejected_response": {
                "role": "assistant",
                "content": "Which Tokyo do you mean?",
            },
        }
        sft_clarify_same_tools = {
            "tools": [tool_a],
            "messages": [
                {"role": "user", "content": "What is the weather in Tokyo?"},
                {"role": "assistant", "content": "Could you clarify whether you mean today or tomorrow?"},
            ],
        }
        sft_abstain_diff_tools = {
            "tools": [tool_b],
            "messages": [
                {"role": "user", "content": "What is the weather in Tokyo?"},
                {"role": "assistant", "content": "Sorry, I have no weather tool available."},
            ],
        }
        it_pref = bmg.convert_when2call_row(pref_call, "pref_1", guards, is_pref=True)
        it_sft_same = bmg.convert_when2call_row(sft_clarify_same_tools, "sft_1", guards, is_pref=False)
        it_sft_diff = bmg.convert_when2call_row(sft_abstain_diff_tools, "sft_2", guards, is_pref=False)
        self.assertIsNotNone(it_pref)
        self.assertIsNotNone(it_sft_same)
        self.assertIsNotNone(it_sft_diff)

        # Identical (prompt, tools) MUST share dedup_key even when `beh` differs (`call` vs `clarify`)
        self.assertEqual(it_pref["dedup_key"], it_sft_same["dedup_key"])
        # Same prompt text with DIFFERENT tools MUST have distinct dedup_key AND distinct _prompt_fingerprint!
        self.assertNotEqual(it_pref["dedup_key"], it_sft_diff["dedup_key"])
        self.assertNotEqual(
            bmg._prompt_fingerprint(it_pref["sft"], is_sft=True),
            bmg._prompt_fingerprint(it_sft_diff["sft"], is_sft=True),
        )
        # SFT and RL fingerprints for the same (prompt, tools) match identically
        self.assertEqual(
            bmg._prompt_fingerprint(it_pref["sft"], is_sft=True),
            bmg._prompt_fingerprint(it_pref["rl"][0], is_sft=False),
        )

        # Simulate legacy cached shard where sft & pref had different old dedup_keys (and sft came first):
        # assembly MUST resolve the conflict in favor of `pref` with zero contradictory labels!
        # Include 1 extra call item so 2 calls : 1 abstain fits the 68/32 Bucket 1 balance cap cleanly.
        pref_call_extra = {
            "tools": [tool_a],
            "messages": [{"role": "user", "content": "What is the weather in Osaka?"}],
            "chosen_response": {
                "role": "assistant",
                "content": '<TOOLCALL>[{"name": "get_weather", "arguments": {"city": "Osaka"}}]</TOOLCALL>',
            },
            "rejected_response": {"role": "assistant", "content": "Sorry cannot."},
        }
        it_pref_extra = bmg.convert_when2call_row(pref_call_extra, "pref_2", guards, is_pref=True)
        self.assertIsNotNone(it_pref_extra)
        it_sft_cached = dict(it_sft_same, dedup_key="legacy_sft_dk")
        it_pref_cached = dict(it_pref, dedup_key="legacy_pref_dk")
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            audit = bmg.assemble_miles_global_datasets(
                [it_sft_cached, it_pref_cached, it_pref_extra, it_sft_diff],
                out_dir,
                ratios={"tool_call": 1.0, "multi_turn": 0.0, "android_t3a": 0.0},
                val_ratio=0.05,
                seed=7,
            )
            self.assertEqual(audit["counts"]["when2call_conflict_deduped"], 1)
            all_sft_rows = bmg._read_jsonl(out_dir / "sft_train.jsonl") + bmg._read_jsonl(out_dir / "sft_val.jsonl")
            tokyo_rows = [
                r for r in all_sft_rows if any("Tokyo" in str(m.get("content") or "") for m in r["messages"])
            ]
            # Both distinct-tools Tokyo rows survive (2 rows), and the tool_a row is the `pref` call (NOT `clarify`)!
            self.assertEqual(len(tokyo_rows), 2)
            self.assertEqual({r["metadata"]["subtype"] for r in tokyo_rows}, {"when2call_call", "when2call_abstain"})

    def test_inf_split_grouping_apigen_32k_cap_and_manifest_eval_verified(self) -> None:
        import audit_commander_dataset as audit_mod
        import raw_ui_ir as ir

        # 1. APIGen-MT > 32,000 serialized chars MUST be dropped in convert_apigen_mt_row
        guards = self._empty_guards()
        tools_str = json.dumps(
            [{"name": "get_order", "description": "Get order", "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}}]
        )
        huge_obs = json.dumps({"payload": "x" * 33000})
        row_huge = {
            "system": "# Retail Policy",
            "tools": tools_str,
            "conversations": [
                {"from": "human", "value": "Check order #W12345"},
                {"from": "function_call", "value": '{"name": "get_order", "arguments": {"id": "#W12345"}}'},
                {"from": "observation", "value": huge_obs},
                {"from": "gpt", "value": "Checked your order details."},
            ],
        }
        self.assertIsNone(bmg.convert_apigen_mt_row(row_huge, 99, guards))

        # 2. Base episode `ac_s00_eXXXX` and legacy `ac_s00_eXXXX_inf` MUST stay in the same split (0 base-ep leak)
        #    AND cached oversized apigen_mt is filtered during assembly
        #    AND manifest records eval_verified + fidelity rates + fixed t3a_infeasible_pct / t3a_click_alts_coverage_pct!
        items: List[Dict[str, Any]] = []
        cached_huge_apigen = {
            "bucket": "multi_turn",
            "source": "apigen_mt",
            "subtype": "apigen_mt_retail",
            "group_key": "apigen_mt_huge",
            "dedup_key": "dk_apigen_huge",
            "sft": {
                "messages": [
                    {"role": "system", "content": "Policy"},
                    {"role": "user", "content": "Check huge order"},
                    {"role": "assistant", "content": "A" * 33000},
                ],
                "metadata": {"bucket": "multi_turn", "source": "apigen_mt", "subtype": "apigen_mt_retail", "group_key": "apigen_mt_huge", "tools": None},
            },
            "rl": [],
        }
        items.append(cached_huge_apigen)

        for i in range(40):
            ep = f"ac_s00_e{i:04d}"
            gxml_ui = f"<header>\n[0]Back|[1]Wi-Fi {i}\n<list scroll>\n<c>[2]Item {i}|[3]More {i}</c>"
            # Base click item (group_key=ep)
            u_click = t3a.build_t3a_action_prompt(goal=f"Tap Wi-Fi {i}", history=[], ui_elements_description=gxml_ui)
            it_click = bmg._package_t3a_gxml_step_item(
                prompt=u_click,
                response='Reason: Tap Wi-Fi.\nAction: {"action_type": "click", "index": 1}',
                label={"action_type": "click", "index": 1},
                valid_indices=[0, 1, 2, 3],
                index_labels={"0": "Back", "1": f"Wi-Fi {i}", "2": f"Item {i}", "3": f"More {i}"},
                must_not_complete=True,
                subtype="t3a_click",
                group_key=ep,
                pkg="com.android.settings",
                dedup_key=f"dk_click_{i}",
                schema_version="gxml_v2",
                pruner_hash=ir.compute_pruner_hash(),
                prompt_hash=t3a.get_t3a_prompt_hash(),
                est_tokens=ir.est_tok(gxml_ui),
                task_type="android_t3a",
                acceptable_alts=[{"action_type": "click", "index": 2}],
            )
            self.assertIsNotNone(it_click)
            # Verify trailing newline parity with run_androidworld_eval.py
            self.assertTrue(it_click["sft"]["messages"][0]["content"].endswith("Your Answer:\n"))
            items.append(it_click)

            # Paired legacy `_inf` item on SAME episode (`group_key=f"{ep}_inf"`)
            if i < 20:
                synth = t3a.synthesize_t3a_infeasible_from_ui_desc(gxml_ui, rng=random.Random(i + 100), variant=i)
                self.assertIsNotNone(synth)
                u_inf, a_inf, lbl_inf, _ = synth
                it_inf = bmg._package_t3a_gxml_step_item(
                    prompt=u_inf,
                    response=a_inf,
                    label=lbl_inf,
                    valid_indices=[0, 1, 2, 3],
                    index_labels={"0": "Back", "1": f"Wi-Fi {i}", "2": f"Item {i}", "3": f"More {i}"},
                    must_not_complete=True,
                    subtype="t3a_infeasible",
                    group_key=f"{ep}_inf",
                    pkg="com.android.settings",
                    dedup_key=f"dk_inf_{i}",
                    schema_version="gxml_v2",
                    pruner_hash=ir.compute_pruner_hash(),
                    prompt_hash=t3a.get_t3a_prompt_hash(),
                    est_tokens=ir.est_tok(gxml_ui),
                    task_type="android_t3a",
                    infeasible_pool_version="v2",
                )
                self.assertIsNotNone(it_inf)
                items.append(it_inf)

        sample_tel = {"raw_non_wait_steps": 100, "mapped_steps": 88, "target_drop_rate": 0.12}
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            # Default: eval_verified=False
            audit = bmg.assemble_miles_global_datasets(
                items,
                out_dir,
                ratios={"tool_call": 0.0, "multi_turn": 0.0, "android_gxml": 1.0},
                val_ratio=0.25,
                seed=42,
                gui_format="t3a_gxml_v2",
                dataset_version="miles_global_v3",
                render_telemetry=sample_tel,
            )
            self.assertEqual(audit["counts"]["apigen_oversized_filtered"], 1)
            # Fixed telemetry: t3a_infeasible_pct & t3a_click_alts_coverage_pct match gxml_* on t3a_gxml_v2!
            self.assertGreater(audit["health_metrics"]["t3a_click_alts_coverage_pct"], 0.0)
            self.assertEqual(
                audit["health_metrics"]["t3a_click_alts_coverage_pct"],
                audit["health_metrics"]["gxml_click_alts_coverage_pct"],
            )
            self.assertEqual(
                audit["health_metrics"]["t3a_infeasible_pct"],
                audit["health_metrics"]["gxml_infeasible_pct"],
            )
            mf_unverified = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(mf_unverified["eval_verified"])
            self.assertIsNone(mf_unverified["eval_verified_report"])
            self.assertIsNone(mf_unverified["eval_verified_pruner_hash"])
            self.assertEqual(mf_unverified["target_drop_rate"], 0.12)
            self.assertEqual(mf_unverified["ellipsis_truncation_rate"], 0.0)
            self.assertEqual(mf_unverified["cap_hit_rate"], 0.0)
            self.assertEqual(mf_unverified["cjk_leak_rate"], 0.0)

            # Audit passes normally (zero base-episode `_inf` leak!), fails with require_eval_verified=True
            rep_ok = audit_mod.audit_miles_v3_dir(out_dir, expected_schema="gxml_v2")
            self.assertTrue(rep_ok["passed"], f"issues={rep_ok.get('issue_samples')}")
            self.assertEqual(rep_ok["zero_overlap_gates"]["train_val_base_episode_inf_overlap"], 0)
            self.assertEqual(rep_ok["target_drop_rate"], 0.12)

            rep_req = audit_mod.audit_miles_v3_dir(out_dir, expected_schema="gxml_v2", require_eval_verified=True)
            self.assertFalse(rep_req["passed"])
            self.assertIn("manifest_not_eval_verified", rep_req["issues"])

            # With eval_verified_report -> eval_verified=True & passes require_eval_verified=True!
            bmg.assemble_miles_global_datasets(
                items,
                out_dir,
                ratios={"tool_call": 0.0, "multi_turn": 0.0, "android_gxml": 1.0},
                val_ratio=0.25,
                seed=42,
                gui_format="t3a_gxml_v2",
                dataset_version="miles_global_v3",
                eval_verified_report="bench/global_eval/results/aw_verify.json",
                render_telemetry=sample_tel,
            )
            mf_ver = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(mf_ver["eval_verified"])
            self.assertEqual(mf_ver["eval_verified_report"], "bench/global_eval/results/aw_verify.json")
            self.assertEqual(mf_ver["eval_verified_pruner_hash"], mf_ver["pruner_hash"])
            rep_ver = audit_mod.audit_miles_v3_dir(out_dir, expected_schema="gxml_v2", require_eval_verified=True)
            self.assertTrue(rep_ver["passed"], f"issues={rep_ver.get('issue_samples')}")

    def test_force_ac_ir_only_forces_android_control_not_bucket12(self) -> None:
        from unittest import mock
        import raw_ui_ir as ir

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            reuse_dir = td_path / "reuse_shards"
            reuse_dir.mkdir()
            out_dir = td_path / "out_v3"
            ir_dir = td_path / "ir_v2"

            # Populate minimal cached Bucket 1/2 shards in reuse_dir
            b1_item = {
                "bucket": "tool_call",
                "source": "toolace",
                "subtype": "toolace_single",
                "group_key": "ta_0",
                "dedup_key": "dk_ta_0",
                "sft": {
                    "messages": [{"role": "user", "content": "Call toolace"}, {"role": "assistant", "content": "Done"}],
                    "metadata": {"bucket": "tool_call", "source": "toolace", "subtype": "toolace_single", "group_key": "ta_0", "tools": None},
                },
                "rl": [
                    {
                        "prompt": [{"role": "user", "content": "Call toolace"}],
                        "label": {"expected_behavior": "direct", "tool_calls": []},
                        "metadata": {"task_type": "tool_call", "bucket": "tool_call", "source": "toolace", "subtype": "toolace_single", "group_key": "ta_0", "tools": None},
                    }
                ],
            }
            w2c_item = {
                "bucket": "tool_call",
                "source": "when2call",
                "subtype": "when2call_clarify",
                "group_key": "w2c_pref_0",
                "dedup_key": "dk_w2c_0",
                "sft": {
                    "messages": [{"role": "user", "content": "Clarify me"}, {"role": "assistant", "content": "Which option?"}],
                    "metadata": {"bucket": "tool_call", "source": "when2call", "subtype": "when2call_clarify", "group_key": "w2c_pref_0", "tools": None},
                },
                "rl": [
                    {
                        "prompt": [{"role": "user", "content": "Clarify me"}],
                        "label": {"expected_behavior": "clarify", "tool_calls": []},
                        "metadata": {"task_type": "tool_call", "bucket": "tool_call", "source": "when2call", "subtype": "when2call_clarify", "group_key": "w2c_pref_0", "tools": None},
                    }
                ],
                "dpo": [
                    {
                        "prompt": [{"role": "user", "content": "Clarify me"}],
                        "chosen": [{"role": "assistant", "content": "Which option?"}],
                        "rejected": [{"role": "assistant", "content": "Bad guess."}],
                        "metadata": {"task_type": "tool_call", "bucket": "tool_call", "source": "when2call", "group_key": "w2c_pref_0", "tools": None},
                    }
                ],
            }
            api_item = {
                "bucket": "multi_turn",
                "source": "apigen_mt",
                "subtype": "apigen_mt_retail",
                "group_key": "api_0",
                "dedup_key": "dk_api_0",
                "sft": {
                    "messages": [{"role": "user", "content": "Retail query"}, {"role": "assistant", "content": "Retail reply"}],
                    "metadata": {"bucket": "multi_turn", "source": "apigen_mt", "subtype": "apigen_mt_retail", "group_key": "api_0", "tools": None},
                },
                "rl": [
                    {
                        "prompt": [{"role": "user", "content": "Retail query"}],
                        "label": {"expected_behavior": "direct", "tool_calls": []},
                        "metadata": {"task_type": "tool_call", "bucket": "multi_turn", "source": "apigen_mt", "subtype": "apigen_mt_retail", "group_key": "api_0", "tools": None},
                    }
                ],
            }
            bmg._atomic_write_jsonl(reuse_dir / "toolace.jsonl", [b1_item])
            bmg._atomic_write_jsonl(reuse_dir / "when2call.jsonl", [w2c_item])
            bmg._atomic_write_jsonl(reuse_dir / "apigen_mt.jsonl", [api_item])

            seen_ac_force: List[bool] = []

            def _fake_fetch_ac(shard_id: int, shard_dir: Path, raw_ir_dir: Path, **kwargs: Any) -> Path:
                seen_ac_force.append(bool(kwargs.get("force")))
                out_p = shard_dir / f"ac_gxml_{shard_id:02d}.jsonl"
                tel_p = shard_dir / f"ac_gxml_{shard_id:02d}.telemetry.json"
                gxml_ui = "<header>\n[0]Back|[1]Wi-Fi\n<list scroll>\n<c>[2]Net|[3]More</c>"
                it = bmg._package_t3a_gxml_step_item(
                    prompt=t3a.build_t3a_action_prompt(goal="Open Wi-Fi", history=[], ui_elements_description=gxml_ui),
                    response='Reason: Tap Wi-Fi.\nAction: {"action_type": "click", "index": 1}',
                    label={"action_type": "click", "index": 1},
                    valid_indices=[0, 1, 2, 3],
                    index_labels={"0": "Back", "1": "Wi-Fi", "2": "Net", "3": "More"},
                    must_not_complete=True,
                    subtype="t3a_click",
                    group_key="ac_s00_e0000",
                    pkg="com.android.settings",
                    dedup_key="dk_ac_0",
                    schema_version="gxml_v2",
                    pruner_hash=ir.compute_pruner_hash(),
                    prompt_hash=t3a.get_t3a_prompt_hash(),
                    est_tokens=ir.est_tok(gxml_ui),
                )
                bmg._atomic_write_jsonl(out_p, [it])
                tel_p.write_text(
                    json.dumps(
                        {
                            "raw_non_wait_steps": 10,
                            "eligible_non_noop_steps": 9,
                            "mapped_steps": 8,
                            "target_drop_rate": 0.2,
                            "non_noop_target_drop_rate": 0.1111,
                            "pruner_hash": ir.compute_pruner_hash(),
                            "ui_format": "t3a_gxml_v2",
                        }
                    ),
                    encoding="utf-8",
                )
                return out_p

            import contextlib
            import io
            with (
                contextlib.redirect_stdout(io.StringIO()),
                mock.patch.object(bmg, "fetch_android_control_gxml_shard", side_effect=_fake_fetch_ac),
                mock.patch.object(bmg, "fetch_and_clean_toolace", side_effect=AssertionError("must reuse toolace")),
                mock.patch.object(bmg, "fetch_and_clean_when2call", side_effect=AssertionError("must reuse when2call")),
                mock.patch.object(bmg, "fetch_and_clean_apigen_mt", side_effect=AssertionError("must reuse apigen_mt")),
            ):
                rc = bmg.main(
                    [
                        "--version",
                        "v3",
                        "--out-dir",
                        str(out_dir),
                        "--raw-ir-dir",
                        str(ir_dir),
                        "--reuse-shards-dir",
                        str(reuse_dir),
                        "--no-include-toucan",
                        "--ac-shards",
                        "0",
                        "--force-ac-ir",
                        "--eval-verified-report",
                        "bench/global_eval/results/aw_single_var.json",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(seen_ac_force, [True])
            mf = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(mf["eval_verified"])
            self.assertEqual(mf["eval_verified_report"], "bench/global_eval/results/aw_single_var.json")
            self.assertEqual(mf["eval_verified_pruner_hash"], ir.compute_pruner_hash())
            self.assertEqual(mf["target_drop_rate"], 0.2)


if __name__ == "__main__":
    unittest.main()
