#!/usr/bin/env python3
"""Offline unit tests for `model_training/train_colab_miles_v3.py`."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest import mock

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
        args_24b = trainer.resolve_args_with_preset(
            trainer.build_arg_parser().parse_args(["--preset", "h100_24b"])
        )
        self.assertEqual(args_24b.model_id, "LiquidAI/LFM2-24B-A2B")
        self.assertEqual(args_24b.sft_max_seq_len, 10240)
        self.assertEqual(args_24b.grpo_max_prompt_len, 7680)
        self.assertEqual(args_24b.grpo_max_new_tokens, 512)
        self.assertGreater(args_24b.grpo_group_size, 1)

        args_8b = trainer.resolve_args_with_preset(
            trainer.build_arg_parser().parse_args(["--preset", "a100_8b"])
        )
        self.assertEqual(args_8b.model_id, "LiquidAI/LFM2-8B-A1B")
        self.assertEqual(args_8b.sft_max_seq_len, 10240)
        self.assertEqual(args_8b.grpo_max_prompt_len, 7680)
        self.assertEqual(args_8b.grpo_max_new_tokens, 512)

    def test_stages_sft_dpo_and_all_skip_inline_grpo_and_explicit_grpo_sets_zero_dropout(self) -> None:
        self.assertEqual(trainer.resolve_pipeline_stages("all"), ["sft", "dpo"])
        self.assertEqual(trainer.resolve_pipeline_stages("sft_dpo"), ["sft", "dpo"])
        self.assertEqual(trainer.resolve_pipeline_stages("sft"), ["sft"])
        self.assertEqual(trainer.resolve_pipeline_stages("dpo"), ["dpo"])
        self.assertEqual(trainer.resolve_pipeline_stages("grpo"), ["grpo"])

        args_sft_dpo = trainer.resolve_args_with_preset(
            trainer.build_arg_parser().parse_args(["--stage", "sft_dpo"])
        )
        self.assertEqual(args_sft_dpo.stage, "sft_dpo")
        self.assertEqual(args_sft_dpo.lora_dropout, 0.05)

        args_grpo = trainer.resolve_args_with_preset(
            trainer.build_arg_parser().parse_args(["--stage", "grpo"])
        )
        self.assertEqual(args_grpo.lora_dropout, 0.0)

    def test_set_lora_dropout_enforces_eval_train_parity_and_restores(self) -> None:
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch not installed in this python environment")

        class _MockPeftLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.base = nn.Linear(8, 8, bias=False)
                self.lora_dropout = nn.ModuleDict({"default": nn.Dropout(p=0.5)})
                self.lora_A = nn.Linear(8, 4, bias=False)
                self.lora_B = nn.Linear(4, 8, bias=False)

            def forward(self, x: Any) -> Any:
                return self.base(x) + self.lora_B(self.lora_A(self.lora_dropout["default"](x)))

        torch.manual_seed(0)
        mod = _MockPeftLayer()
        x = torch.randn(4, 8)
        mod.eval()
        y_eval = mod(x).detach().clone()

        prev = trainer.set_lora_dropout(mod, 0.0)
        self.assertEqual(len(prev), 1)
        mod.train()
        y_train_zero_drop = mod(x).detach().clone()
        self.assertTrue(torch.allclose(y_eval, y_train_zero_drop, atol=1e-6))

        trainer.restore_lora_dropout(prev)
        self.assertAlmostEqual(mod.lora_dropout["default"].p, 0.5, places=6)

    def test_reload_lora_adapter_weights_restores_best_safetensors(self) -> None:
        try:
            import torch
            import torch.nn as nn
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("torch/safetensors not installed in this python environment")

        class _TinyLoRA(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lora_A = nn.ModuleDict({"default": nn.Linear(4, 2, bias=False)})

        m = _TinyLoRA()
        best_w = torch.full((2, 4), 3.25)
        with tempfile.TemporaryDirectory() as td:
            adir = Path(td) / "stage3_grpo_best"
            adir.mkdir(parents=True)
            save_file({"lora_A.weight": best_w}, str(adir / "adapter_model.safetensors"))

            with torch.no_grad():
                m.lora_A["default"].weight.fill_(-9.0)
            ok = trainer.reload_lora_adapter_weights(m, adir)
            self.assertTrue(ok)
            self.assertTrue(torch.allclose(m.lora_A["default"].weight, best_w))

    def test_apply_chat_ids_passes_enable_thinking_false_only_when_supported(self) -> None:
        class _FakeQwen35Tokenizer:
            chat_template = "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}"

            def __init__(self) -> None:
                self.seen_enable_thinking: List[Any] = []

            def apply_chat_template(
                self,
                messages: List[Dict[str, Any]],
                tools: Optional[List[Dict[str, Any]]] = None,
                tokenize: bool = True,
                add_generation_prompt: bool = False,
                **kwargs: Any,
            ) -> List[int]:
                et = kwargs.get("enable_thinking", True)
                self.seen_enable_thinking.append(et)
                parts = []
                for m in messages:
                    if m["role"] == "assistant":
                        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n" + str(m.get("content") or "") + "<|im_end|>\n")
                    else:
                        parts.append(f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>\n")
                if add_generation_prompt:
                    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n" if et is False else "<|im_start|>assistant\n<think>\n")
                return [ord(c) for c in "".join(parts)]

        qtok = _FakeQwen35Tokenizer()
        row = {
            "prompt": [{"role": "user", "content": "Hello"}],
            "chosen": [{"role": "assistant", "content": "Hi there!"}],
            "rejected": [{"role": "assistant", "content": "Wrong."}],
        }
        enc = trainer.encode_dpo_row(row, qtok, max_seq_len=4096)
        self.assertIsNotNone(enc)
        self.assertTrue(all(x is False for x in qtok.seen_enable_thinking))

        # LFM2 mock tokenizer without enable_thinking still works untouched
        self.assertFalse(trainer._tokenizer_supports_enable_thinking(self.tok))
        self.assertTrue(trainer._tokenizer_supports_enable_thinking(qtok))

    def test_apply_chat_ids_real_qwen35_tokenizer_zero_dpo_drops_and_clean_sft_mask(self) -> None:
        qwen_dir = MODEL_TRAINING / "base_model_qwen35_4b"
        if not qwen_dir.exists():
            self.skipTest("base_model_qwen35_4b not present locally")
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest("transformers not installed in this python environment")

        qtok = AutoTokenizer.from_pretrained(str(qwen_dir))
        self.assertTrue(trainer._tokenizer_supports_enable_thinking(qtok))

        # Verify synthetic DPO pair + real dpo_val rows (0% drops)
        dpo_val = MODEL_TRAINING / "data/miles_global_v3/dpo_val.jsonl"
        if dpo_val.exists():
            dpo_rows = trainer.load_jsonl(dpo_val, limit=50)
            kept = [trainer.encode_dpo_row(r, qtok, max_seq_len=8192) for r in dpo_rows]
            self.assertEqual(sum(1 for x in kept if x is not None), len(dpo_rows))

        # Verify real sft_smoke_128 rows (100% kept, 0 <think>/</think> in supervised labels)
        sft_smoke = MODEL_TRAINING / "data/miles_global_v3/sft_smoke_128.jsonl"
        if sft_smoke.exists():
            sft_rows = trainer.load_jsonl(sft_smoke, limit=64)
            for r in sft_rows:
                enc = trainer.encode_sft_multiturn_row(r, qtok, max_seq_len=10240)
                self.assertIsNotNone(enc)
                assert enc is not None
                sup_txt = qtok.decode([x for x in enc["labels"] if x != -100])
                self.assertNotIn("<think>", sup_txt)
                self.assertNotIn("</think>", sup_txt)

    def test_clean_generated_completion_strips_inkling_end_sampling(self) -> None:
        raw = '{"name": "ping", "args": {"x": 1}}<|content_model_end_sampling|>'
        self.assertEqual(
            trainer.clean_generated_completion(raw, self.tok),
            '{"name": "ping", "args": {"x": 1}}',
        )

    def _make_v3_dir(self, root: Path, manifest: Optional[Dict[str, Any]]) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        for f in ("sft_train.jsonl", "sft_val.jsonl", "dpo_train.jsonl", "dpo_val.jsonl", "rl_train.jsonl", "rl_smoke_128.jsonl"):
            (root / f).write_text("{}\n", encoding="utf-8")
        if manifest is not None:
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return root

    def test_safety_lock_2_manifest_pruner_hash_and_eval_verified(self) -> None:
        exp_hash = "abc123def456"
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)

            # 1. Missing manifest.json -> fails
            d_missing = self._make_v3_dir(base / "missing_manifest", None)
            with self.assertRaises(FileNotFoundError):
                trainer.ensure_v3_dataset(d_missing, auto_download=False, expected_pruner_hash=exp_hash)

            # 2. Stale pruner_hash mismatch -> fails
            d_stale = self._make_v3_dir(
                base / "stale_hash",
                {"pruner_hash": "old000000000", "eval_verified": True, "eval_verified_pruner_hash": "old000000000"},
            )
            with self.assertRaises(RuntimeError) as ctx_stale:
                trainer.ensure_v3_dataset(d_stale, auto_download=False, expected_pruner_hash=exp_hash)
            self.assertIn("pruner_hash", str(ctx_stale.exception))

            # 3. Matching pruner_hash but eval_verified=False -> fails on full run
            d_unver = self._make_v3_dir(
                base / "unverified",
                {"pruner_hash": exp_hash, "eval_verified": False},
            )
            with self.assertRaises(RuntimeError) as ctx_unver:
                trainer.ensure_v3_dataset(
                    d_unver, auto_download=False, expected_pruner_hash=exp_hash, allow_unverified=False, dry_run_smoke=False
                )
            self.assertIn("eval_verified", str(ctx_unver.exception))

            # 3b. Bypassed by allow_unverified=True or dry_run_smoke=True
            trainer.ensure_v3_dataset(
                d_unver, auto_download=False, expected_pruner_hash=exp_hash, allow_unverified=True, dry_run_smoke=False
            )
            trainer.ensure_v3_dataset(
                d_unver, auto_download=False, expected_pruner_hash=exp_hash, allow_unverified=False, dry_run_smoke=True
            )

            # 4. eval_verified=True but eval_verified_pruner_hash != pruner_hash -> fails
            d_bad_ev_hash = self._make_v3_dir(
                base / "bad_ev_hash",
                {"pruner_hash": exp_hash, "eval_verified": True, "eval_verified_pruner_hash": "different123"},
            )
            with self.assertRaises(RuntimeError):
                trainer.ensure_v3_dataset(d_bad_ev_hash, auto_download=False, expected_pruner_hash=exp_hash)

            # 5. Valid manifest passes cleanly
            d_ok = self._make_v3_dir(
                base / "valid",
                {"pruner_hash": exp_hash, "eval_verified": True, "eval_verified_pruner_hash": exp_hash},
            )
            self.assertEqual(
                trainer.ensure_v3_dataset(d_ok, auto_download=False, expected_pruner_hash=exp_hash),
                d_ok,
            )

    def test_safety_lock_2_auto_download_wipes_stale_cache_and_redownloads(self) -> None:
        exp_hash = "fresh9999999"
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cache_dir = self._make_v3_dir(
                base / "cache",
                {"pruner_hash": "stale1111111", "eval_verified": True, "eval_verified_pruner_hash": "stale1111111"},
            )
            (cache_dir / "stale_marker.txt").write_text("old", encoding="utf-8")

            # Prepare a valid in-memory tarball with fresh manifest
            tar_buf = io.BytesIO()
            with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
                for fname in ("sft_train.jsonl", "sft_val.jsonl", "dpo_train.jsonl", "dpo_val.jsonl", "rl_train.jsonl", "rl_smoke_128.jsonl"):
                    data = b'{"fresh": true}\n'
                    ti = tarfile.TarInfo(name=fname)
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))
                m_bytes = json.dumps(
                    {"pruner_hash": exp_hash, "eval_verified": True, "eval_verified_pruner_hash": exp_hash}
                ).encode("utf-8")
                ti_m = tarfile.TarInfo(name="manifest.json")
                ti_m.size = len(m_bytes)
                tf.addfile(ti_m, io.BytesIO(m_bytes))
            tar_bytes = tar_buf.getvalue()
            sha_hex = hashlib.sha256(tar_bytes).hexdigest()

            def _fake_curl(cmd: List[str], check: bool = True) -> None:
                dest = Path(cmd[cmd.index("-o") + 1])
                if dest.name.endswith(".sha256"):
                    dest.write_text(f"{sha_hex}  {trainer.V3_TARBALL_NAME}\n", encoding="utf-8")
                else:
                    dest.write_bytes(tar_bytes)

            with mock.patch.object(trainer.subprocess, "run", side_effect=_fake_curl) as m_run:
                res_dir = trainer.ensure_v3_dataset(
                    cache_dir,
                    auto_download=True,
                    expected_pruner_hash=exp_hash,
                    allow_unverified=False,
                    dry_run_smoke=False,
                )
            self.assertEqual(res_dir, cache_dir)
            self.assertEqual(m_run.call_count, 2)
            self.assertFalse((cache_dir / "stale_marker.txt").exists())
            new_manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(new_manifest["pruner_hash"], exp_hash)


if __name__ == "__main__":
    unittest.main()
