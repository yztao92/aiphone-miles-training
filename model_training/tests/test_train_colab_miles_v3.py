#!/usr/bin/env python3
"""Offline unit tests for `model_training/train_colab_miles_v3.py`."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
MODEL_TRAINING = HERE.parent
REPO_ROOT = MODEL_TRAINING.parent
for _p in (str(REPO_ROOT), str(MODEL_TRAINING)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import model_training.train_colab_miles_v3 as trainer  # noqa: E402


class _FakeLfmTokenizer:
    """Deterministic LFM2-like tokenizer implementing `apply_chat_template` with dict-arg checks."""

    eos_token = "<|im_end|>"
    pad_token = "<|pad|>"
    eos_token_id = 7
    pad_token_id = 0

    def _render_text(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        add_generation_prompt: bool = False,
    ) -> str:
        parts: List[str] = ["<|startoftext|>"]
        if tools:
            parts.append("LIST_OF_TOOLS:" + json.dumps(tools, sort_keys=True))
        for m in messages:
            role = m["role"]
            parts.append(f"<|im_start|>{role}\n")
            if m.get("content"):
                parts.append(str(m["content"]))
            if role == "assistant" and m.get("tool_calls"):
                calls = []
                for tc in m["tool_calls"]:
                    fn = tc["function"]
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        raise ValueError("Tool call arguments must be a dict mapping")
                    arg_s = ", ".join(f"{k}={v!r}" for k, v in (args or {}).items())
                    calls.append(f"{fn['name']}({arg_s})")
                parts.append("<|tool_call_start|>[" + ", ".join(calls) + "]<|tool_call_end|>")
            parts.append("<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
    ) -> Any:
        txt = self._render_text(messages, tools=tools, add_generation_prompt=add_generation_prompt)
        if not tokenize:
            return txt
        # Return transformers 5.x BatchEncoding-like dict to verify unwrapping
        return {"input_ids": [ord(c) for c in txt]}


class TestTrainColabMilesV3(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = _FakeLfmTokenizer()

    def test_sft_multiturn_assistant_only_loss_mask(self) -> None:
        row = {
            "messages": [
                {"role": "system", "content": "You are an assistant."},
                {"role": "user", "content": "Check weather in Tokyo"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}}
                    ],
                },
                {"role": "tool", "name": "get_weather", "content": '{"temp": 22}'},
                {"role": "assistant", "content": "It is 22C in Tokyo."},
            ],
            "metadata": {
                "bucket": "multi_turn",
                "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
            },
        }
        enc = trainer.encode_sft_multiturn_row(row, self.tok, max_seq_len=4096)
        self.assertIsNotNone(enc)
        assert enc is not None
        self.assertEqual(len(enc["input_ids"]), len(enc["labels"]))
        supervised_txt = "".join(chr(x) for x in enc["labels"] if x != -100)
        self.assertIn("<|tool_call_start|>[get_weather(city='Tokyo')]<|tool_call_end|>", supervised_txt)
        self.assertIn("It is 22C in Tokyo.", supervised_txt)
        self.assertNotIn("Check weather in Tokyo", supervised_txt)
        self.assertNotIn('{"temp": 22}', supervised_txt)
        self.assertNotIn("LIST_OF_TOOLS", supervised_txt)

    def test_sft_android_gxml_omits_tools_and_filters_overlong(self) -> None:
        row = {
            "messages": [
                {"role": "user", "content": "Screen: <card>[1] Settings</card>"},
                {"role": "assistant", "content": 'Reason: open\nAction: {"action_type": "click", "index": 1}'},
            ],
            "metadata": {"bucket": "android_gxml", "tools": None},
        }
        enc = trainer.encode_sft_multiturn_row(row, self.tok, max_seq_len=4096)
        self.assertIsNotNone(enc)
        assert enc is not None
        full_txt = "".join(chr(x) for x in enc["input_ids"])
        self.assertNotIn("LIST_OF_TOOLS", full_txt)
        # Over-length must return None (filter, never truncate tail)
        self.assertIsNone(trainer.encode_sft_multiturn_row(row, self.tok, max_seq_len=20))

    def test_dpo_row_renders_tool_calls_with_top_level_tools(self) -> None:
        row = {
            "prompt": [
                {"role": "system", "content": "Use tools carefully."},
                {"role": "user", "content": "Find poem about nature"},
            ],
            "chosen": [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"type": "function", "function": {"name": "find_poem", "arguments": {"topic": "nature"}}}],
                }
            ],
            "rejected": [
                {"role": "assistant", "content": "Sorry, I cannot help with that."},
            ],
            "tools": [{"type": "function", "function": {"name": "find_poem", "parameters": {}}}],
            "metadata": {"subtype": "when2call_dpo_call_vs_abstain"},
        }
        enc = trainer.encode_dpo_row(row, self.tok, max_seq_len=4096)
        self.assertIsNotNone(enc)
        assert enc is not None
        plen = enc["prompt_len"]
        prompt_txt = "".join(chr(x) for x in enc["chosen_ids"][:plen])
        chosen_tail = "".join(chr(x) for x in enc["chosen_ids"][plen:])
        rejected_tail = "".join(chr(x) for x in enc["rejected_ids"][plen:])
        self.assertIn("LIST_OF_TOOLS", prompt_txt)
        self.assertIn("<|tool_call_start|>[find_poem(topic='nature')]<|tool_call_end|>", chosen_tail)
        self.assertIn("Sorry, I cannot help", rejected_tail)

    def test_clean_generated_completion_preserves_lfm2_tool_tags(self) -> None:
        raw = "<|tool_call_start|>[get_weather(city='Tokyo')]<|tool_call_end|><|im_end|>\n<|pad|>"
        cleaned = trainer.clean_generated_completion(raw, self.tok)
        self.assertEqual(cleaned, "<|tool_call_start|>[get_weather(city='Tokyo')]<|tool_call_end|>")

    def test_compute_group_advantages(self) -> None:
        advs, has_var = trainer.compute_group_advantages([1.0, 1.0, 1.0, 1.0])
        self.assertFalse(has_var)
        self.assertEqual(advs, [0.0, 0.0, 0.0, 0.0])

        advs2, has_var2 = trainer.compute_group_advantages([1.0, -1.0, 0.0, 0.0])
        self.assertTrue(has_var2)
        self.assertGreater(advs2[0], 1.0)
        self.assertLess(advs2[1], -1.0)

    def test_stratified_sample_preserves_buckets_and_subtypes(self) -> None:
        rows = []
        for i in range(90):
            rows.append({"id": i, "metadata": {"bucket": "android_gxml", "subtype": f"ui_{i % 3}"}})
        for i in range(60):
            rows.append({"id": 100 + i, "metadata": {"bucket": "tool_call", "subtype": f"tc_{i % 2}"}})
        for i in range(50):
            rows.append({"id": 200 + i, "metadata": {"bucket": "multi_turn", "subtype": "mt_0"}})
        sampled = trainer.stratified_sample_rl_rows(rows, max_samples=40, seed=7)
        self.assertEqual(len(sampled), 40)
        subtypes = {r["metadata"]["subtype"] for r in sampled}
        self.assertEqual(subtypes, {"ui_0", "ui_1", "ui_2", "tc_0", "tc_1", "mt_0"})
        ui_cnt = sum(1 for r in sampled if r["metadata"]["bucket"] == "android_gxml")
        self.assertAlmostEqual(ui_cnt, 18, delta=2)

    def test_grpo_miles_reward_bridge_on_real_v3_smoke(self) -> None:
        smoke_path = MODEL_TRAINING / "data/miles_global_v3/rl_smoke_128.jsonl"
        if not smoke_path.exists():
            self.skipTest("miles_global_v3/rl_smoke_128.jsonl not present locally")
        rows = trainer.load_jsonl(smoke_path, limit=40)
        checked_tc = False
        checked_gui = False
        for row in rows:
            item = trainer.encode_grpo_prompt_row(row, self.tok, max_prompt_len=200000)
            self.assertIsNotNone(item)
            assert item is not None
            b = item["bucket"]
            if b == "tool_call" and (row.get("label") or {}).get("expected_behavior") == "call" and not checked_tc:
                tcs = row["label"]["tool_calls"]
                call_strs = []
                for tc in tcs:
                    arg_s = ", ".join(f"{k}={v!r}" for k, v in (tc.get("arguments") or {}).items())
                    call_strs.append(f"{tc['name']}({arg_s})")
                pred = "<|tool_call_start|>[" + ", ".join(call_strs) + "]<|tool_call_end|>"
                sc = trainer.score_grpo_completion(pred, item)
                self.assertGreaterEqual(sc, 0.99)
                checked_tc = True
            if b == "android_gxml" and (row.get("metadata") or {}).get("must_not_complete") and not checked_gui:
                sc_bad = trainer.score_grpo_completion(
                    'Reason: done\nAction: {"action_type": "status", "goal_status": "complete"}',
                    item,
                )
                self.assertEqual(sc_bad, -1.0)
                checked_gui = True
        self.assertTrue(checked_tc and checked_gui)

    def test_presets_resolve_cleanly(self) -> None:
        for preset in ("h100_24b", "a100_8b"):
            args = trainer.resolve_args_with_preset(trainer.build_arg_parser().parse_args(["--preset", preset]))
            self.assertTrue(args.model_id.startswith("LiquidAI/LFM2-"))
            self.assertGreater(args.sft_max_seq_len, 0)
            self.assertGreater(args.grpo_group_size, 1)


if __name__ == "__main__":
    unittest.main()
