#!/usr/bin/env python3
"""Comprehensive unit tests for `model_training/miles_reward.py` (reward fixes + multi-model formats)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_TRAINING = HERE.parent
REPO_ROOT = MODEL_TRAINING.parent
for _p in (str(REPO_ROOT), str(MODEL_TRAINING)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import model_training.miles_reward as mr  # noqa: E402


class TestMilesRewardFixesAndMultiModel(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Mixed hyphenated parallel tool calls
    # ------------------------------------------------------------------
    def test_mixed_hyphenated_parallel_tool_calls_parse_all_calls(self) -> None:
        resp = (
            "<|tool_call_start|>"
            "[Real-time_User_Search(keyword='fitness'), Get_TikTok_Post(aweme_id='6957348396732312834')]"
            "<|tool_call_end|>"
        )
        calls = mr.extract_tool_calls_from_response(resp)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], {"name": "Real-time_User_Search", "arguments": {"keyword": "fitness"}})
        self.assertEqual(calls[1], {"name": "Get_TikTok_Post", "arguments": {"aweme_id": "6957348396732312834"}})

        lbl = {
            "expected_behavior": "call",
            "tool_calls": [
                {"name": "Real-time_User_Search", "arguments": {"keyword": "fitness"}},
                {"name": "Get_TikTok_Post", "arguments": {"aweme_id": "6957348396732312834"}},
            ],
        }
        meta = {
            "task_type": "tool_call",
            "valid_tool_names": ["Real-time_User_Search", "Get_TikTok_Post"],
        }
        res = mr.score_tool_call_response(resp, lbl, meta)
        self.assertEqual(res["score"], 1.0)
        self.assertEqual(res["reason"], "exact_tool_match")

    def test_mixed_hyphenated_five_way_parallel_calls(self) -> None:
        resp = (
            "<|tool_call_start|>"
            "[Get_Place_Details(xid='OTM1'), Verify_PAN-Aadhaar_Link(request_id='123'), "
            "Get_State_from_Zip_Code(zip='90210'), balance(), list-webhooks()]"
            "<|tool_call_end|>"
        )
        calls = mr.extract_tool_calls_from_response(resp)
        self.assertEqual(
            [c["name"] for c in calls],
            [
                "Get_Place_Details",
                "Verify_PAN-Aadhaar_Link",
                "Get_State_from_Zip_Code",
                "balance",
                "list-webhooks",
            ],
        )

    # ------------------------------------------------------------------
    # 2. Reserved Python keyword parameter names
    # ------------------------------------------------------------------
    def test_python_keyword_parameter_names_hyphenated_and_normal(self) -> None:
        resp1 = (
            "<|tool_call_start|>"
            "[mina-archive-node-api-query-events(from=473114, to=473200, class='blocks', in=['main', 'dev'], global=True, lambda=0.5)]"
            "<|tool_call_end|>"
        )
        calls1 = mr.extract_tool_calls_from_response(resp1)
        self.assertEqual(len(calls1), 1)
        self.assertEqual(calls1[0]["name"], "mina-archive-node-api-query-events")
        self.assertEqual(
            calls1[0]["arguments"],
            {
                "from": 473114,
                "to": 473200,
                "class": "blocks",
                "in": ["main", "dev"],
                "global": True,
                "lambda": 0.5,
            },
        )
        lbl1 = {
            "expected_behavior": "call",
            "tool_calls": [
                {
                    "name": "mina-archive-node-api-query-events",
                    "arguments": {
                        "from": 473114,
                        "to": 473200,
                        "class": "blocks",
                        "in": ["main", "dev"],
                        "global": True,
                        "lambda": 0.5,
                    },
                }
            ],
        }
        res1 = mr.score_tool_call_response(
            resp1,
            lbl1,
            {"task_type": "tool_call", "valid_tool_names": ["mina-archive-node-api-query-events"]},
        )
        self.assertEqual(res1["score"], 1.0)

        # Normal identifier function name with keyword params + comma inside quoted value + nested dict
        resp2 = (
            "<|tool_call_start|>"
            '[search_flights(from="SFO, CA", class="economy", in=["US"], filter={"from": "2026-01-01", "global": False})]'
            "<|tool_call_end|>"
        )
        calls2 = mr.extract_tool_calls_from_response(resp2)
        self.assertEqual(len(calls2), 1)
        self.assertEqual(calls2[0]["arguments"]["from"], "SFO, CA")
        self.assertEqual(calls2[0]["arguments"]["class"], "economy")
        self.assertEqual(calls2[0]["arguments"]["filter"], {"from": "2026-01-01", "global": False})

    # ------------------------------------------------------------------
    # 3. Abstain / clarify / direct stray-tag reward hack fix
    # ------------------------------------------------------------------
    def test_abstain_clarify_direct_rejects_stray_or_unclosed_tool_tags(self) -> None:
        bad_outputs = [
            "<|tool_call_start|>[hallucinated_fn(x=1)",
            "<tool_call><function=get_weather><parameter=city>Tokyo",
            "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}",
            "Sure, calling <|tool_call_end|> now.",
            "</tool_call> done",
            "<|message_model|>foo<|content_invoke_tool_json|>{\"name\":\"foo\"",
        ]
        for beh in ("abstain", "clarify", "direct"):
            lbl = {"expected_behavior": beh, "tool_calls": []}
            for bad in bad_outputs:
                res = mr.score_tool_call_response(bad, lbl, {"task_type": "tool_call"})
                self.assertEqual(
                    res["score"],
                    -1.0,
                    f"Expected -1.0 for beh={beh} raw={bad!r}, got {res}",
                )

        # Clean abstain / clarify / direct still score +1.0
        self.assertEqual(
            mr.score_tool_call_response(
                "I do not have access to a tool for that request.",
                {"expected_behavior": "abstain", "tool_calls": []},
                {"task_type": "tool_call"},
            )["score"],
            1.0,
        )
        self.assertEqual(
            mr.score_tool_call_response(
                "Could you specify which city you want the weather for?",
                {"expected_behavior": "clarify", "tool_calls": []},
                {"task_type": "tool_call"},
            )["score"],
            1.0,
        )

    # ------------------------------------------------------------------
    # 4. Prompt-prefilled `<think>` (LFM2.5-QAD / Inkling) & end_sampling
    # ------------------------------------------------------------------
    def test_strip_think_checked_prompt_prefilled_and_inkling_end_sampling(self) -> None:
        # Prompt ended with `<think>`, so completion starts with reasoning and closes with `</think>`
        raw_prefilled = (
            "The user wants Tokyo weather, so call get_weather.\n"
            "</think>\n"
            "<|tool_call_start|>[get_weather(city='Tokyo')]<|tool_call_end|>"
        )
        clean, pen, err = mr._strip_think_checked(raw_prefilled)
        self.assertIsNone(err)
        self.assertEqual(pen, 0.0)
        self.assertEqual(clean, "<|tool_call_start|>[get_weather(city='Tokyo')]<|tool_call_end|>")

        lbl = {
            "expected_behavior": "call",
            "tool_calls": [{"name": "get_weather", "arguments": {"city": "Tokyo"}}],
        }
        res = mr.score_tool_call_response(
            raw_prefilled, lbl, {"task_type": "tool_call", "valid_tool_names": ["get_weather"]}
        )
        self.assertEqual(res["score"], 1.0)

        # Prompt-prefilled think works for T3A and Commander JSON too
        t3a_prefilled = 'Check settings icon.\n</think>\nReason: Tap Settings\nAction: {"action_type": "click", "index": 3}'
        t3a_res = mr.score_t3a_response(
            t3a_prefilled,
            {"action_type": "click", "index": 3},
            {"task_type": "android_t3a", "valid_indices": [0, 1, 2, 3]},
        )
        self.assertEqual(t3a_res["score"], 1.0)

        cmd_prefilled = '点第3项\n</think>\n{"action":"click_id","id":3,"label":"设置"}<|content_model_end_sampling|>'
        cmd_res = mr.score_commander_response(
            cmd_prefilled,
            {"action": "click_id", "id": 3},
            {"task_type": "android_gxml", "valid_ids": [1, 2, 3]},
        )
        self.assertEqual(cmd_res["score"], 1.0)

        # Unclosed `<think>` still fails with -1.0
        self.assertEqual(
            mr.score_tool_call_response("<think>thinking forever...", lbl, {"task_type": "tool_call"})["score"],
            -1.0,
        )
        # Prompt-prefilled close followed by stray unclosed `<think>` also fails
        self.assertEqual(
            mr._strip_think_checked("ok</think><think>unclosed")[2],
            "unclosed_think",
        )
        # Long prompt-prefilled reasoning still applies penalty
        long_raw = ("x" * 1300) + "</think>\nHello there, I cannot help with that."
        clean_long, pen_long, err_long = mr._strip_think_checked(long_raw)
        self.assertIsNone(err_long)
        self.assertGreater(pen_long, 0.0)
        self.assertEqual(clean_long, "Hello there, I cannot help with that.")

        # Inkling end_sampling marker + native thinking block stripped cleanly
        ink_abstain = (
            "<|message_model|><|content_thinking|>No tool matches.<|end_message|>"
            "<|message_model|><|content_text|>I cannot look up live private records.<|end_message|>"
            "<|content_model_end_sampling|>"
        )
        res_ink_abs = mr.score_tool_call_response(
            ink_abstain,
            {"expected_behavior": "abstain", "tool_calls": []},
            {"task_type": "tool_call"},
        )
        self.assertEqual(res_ink_abs["score"], 1.0)

    # ------------------------------------------------------------------
    # 5. Qwen3.5 native XML tool calls + Inkling `"args"` JSON format
    # ------------------------------------------------------------------
    def test_qwen35_native_xml_tool_calls_single_parallel_and_types(self) -> None:
        qwen_resp = (
            "I will fetch the forecast and check the station.\n\n"
            "<tool_call>\n"
            "<function=get_forecast>\n"
            "<parameter=city>\nTokyo\n</parameter>\n"
            "<parameter=days>\n5\n</parameter>\n"
            "<parameter=include_hourly>\nTrue\n</parameter>\n"
            "<parameter=zip_code>\n01234\n</parameter>\n"
            "<parameter=metrics>\n[\"temp\", \"humidity\"]\n</parameter>\n"
            "<parameter=opts>\n{\"unit\": \"c\", \"from\": 1}\n</parameter>\n"
            "</function>\n"
            "</tool_call>\n"
            "<tool_call>\n"
            "<function=ping_station>\n"
            "</function>\n"
            "</tool_call>"
        )
        calls = mr.extract_tool_calls_from_response(qwen_resp)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["name"], "get_forecast")
        self.assertEqual(
            calls[0]["arguments"],
            {
                "city": "Tokyo",
                "days": 5,
                "include_hourly": True,
                "zip_code": "01234",
                "metrics": ["temp", "humidity"],
                "opts": {"unit": "c", "from": 1},
            },
        )
        self.assertEqual(calls[1], {"name": "ping_station", "arguments": {}})

        lbl = {
            "expected_behavior": "call",
            "tool_calls": [
                {
                    "name": "get_forecast",
                    "arguments": {
                        "city": "Tokyo",
                        "days": 5,
                        "include_hourly": True,
                        "zip_code": "01234",
                        "metrics": ["temp", "humidity"],
                        "opts": {"unit": "c", "from": 1},
                    },
                },
                {"name": "ping_station", "arguments": {}},
            ],
        }
        res = mr.score_tool_call_response(
            qwen_resp,
            lbl,
            {"task_type": "tool_call", "valid_tool_names": ["get_forecast", "ping_station"]},
        )
        self.assertEqual(res["score"], 1.0)

        # Truncated parameter inside XML function must NOT produce partial call
        trunc_xml = (
            "<tool_call>\n<function=get_forecast>\n"
            "<parameter=city>\nTokyo\n</parameter>\n"
            "<parameter=days>\n5"
            "</function>\n</tool_call>"
        )
        self.assertEqual(mr.extract_tool_calls_from_response(trunc_xml), [])

    def test_inkling_args_json_and_native_wrapper(self) -> None:
        lbl = {
            "expected_behavior": "call",
            "tool_calls": [{"name": "get_weather", "arguments": {"city": "Osaka", "unit": "celsius"}}],
        }
        meta = {"task_type": "tool_call", "valid_tool_names": ["get_weather"]}

        # 1. Raw JSON using "args"
        raw_json = '{"name": "get_weather", "args": {"city": "Osaka", "unit": "celsius"}}<|content_model_end_sampling|>'
        self.assertEqual(mr.score_tool_call_response(raw_json, lbl, meta)["score"], 1.0)

        # 2. `<tool_call>` JSON using "args"
        tc_json = '<tool_call>{"name": "get_weather", "args": {"city": "Osaka", "unit": "celsius"}}</tool_call>'
        self.assertEqual(mr.score_tool_call_response(tc_json, lbl, meta)["score"], 1.0)

        # 3. Full Inkling native wrapper with thinking + tool invoke + end sampling
        ink_full = (
            "<|message_model|><|content_thinking|>Call get_weather for Osaka.<|end_message|>"
            '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Osaka","unit":"celsius"}}<|end_message|>'
            "<|content_model_end_sampling|>"
        )
        self.assertEqual(mr.score_tool_call_response(ink_full, lbl, meta)["score"], 1.0)


if __name__ == "__main__":
    unittest.main()
