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
        for v in (0, 1, 2):
            synth = t3a.synthesize_t3a_infeasible_sample(elements, valid_idx, sz, rng, variant=v)
            self.assertIsNotNone(synth)
            prompt, resp, label, _ = synth
            self.assertEqual(label, {"action_type": "status", "goal_status": "infeasible"})
            self.assertIn("Step 1: Action selected:", prompt)
            scored = mr.score_t3a_response(resp, label, {"valid_indices": valid_idx, "must_not_complete": True})
            self.assertEqual(scored["score"], 1.0)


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

        # Over-refusal when tool is required -> -0.5
        self.assertEqual(mr.score_miles_sample("Sorry I cannot check weather.", label_parallel, meta)["score"], -0.5)

        # Abstention expected: text -> +1.0, false tool call -> -1.0
        label_abstain = {"expected_behavior": "abstain", "tool_calls": []}
        self.assertEqual(mr.score_miles_sample("Sorry, no available tool can perform this.", label_abstain, meta)["score"], 1.0)
        self.assertEqual(mr.score_miles_sample(resp_rev, label_abstain, meta)["score"], -1.0)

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
        }
        it_call = bmg.convert_when2call_row(pref_row, "p0", guards, is_pref=True)
        self.assertIsNotNone(it_call)
        self.assertEqual(it_call["subtype"], "when2call_call")
        self.assertEqual(it_call["rl"][0]["label"]["expected_behavior"], "call")
        self.assertEqual(it_call["sft"]["messages"][-1]["tool_calls"][0]["function"]["name"], "rgb_to_cmyk")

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
            pcts = audit["sft_train_bucket_pct"]
            self.assertAlmostEqual(pcts["tool_call"], 30.0, delta=3.0)
            self.assertAlmostEqual(pcts["multi_turn"], 25.0, delta=3.0)
            self.assertAlmostEqual(pcts["android_t3a"], 45.0, delta=3.0)
            self.assertEqual(audit["counts"]["sft_smoke_128"], 128)
            self.assertEqual(audit["counts"]["rl_smoke_128"], 128)
            self.assertTrue((out_dir / "sft_smoke_128.jsonl").is_file())
            smoke_pct = audit["rl_smoke_128_bucket_pct"]
            self.assertAlmostEqual(smoke_pct["tool_call"], 30.0, delta=3.0)
            self.assertAlmostEqual(smoke_pct["multi_turn"], 25.0, delta=3.0)
            self.assertAlmostEqual(smoke_pct["android_t3a"], 45.0, delta=3.0)


if __name__ == "__main__":
    unittest.main()
