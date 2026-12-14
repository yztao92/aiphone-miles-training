#!/usr/bin/env python3
"""Offline unit tests for `model_training/train_colab_iterative_rl.py` (TITO + R3 + TIS + GRPO)."""

from __future__ import annotations

import base64
import collections
import io
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from model_training.train_colab_iterative_rl import (
    _append_safety_lock_flags,
    build_active_group_records,
    build_arg_parser,
    compute_clean_group_advantages,
    compute_grpo_loss_terms,
    decode_routed_experts_u8_bytes,
    encode_grpo_prompt_row,
    extract_strict_tito_completion,
    partition_rl_rows_stratified,
    verify_rl_dataset_safety_lock,
)


class _DummyTokenizer:
    eos_token = "<|im_end|>"
    pad_token = "<|endoftext|>"
    eos_token_id = 7
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False):
        return [10 + (ord(ch) % 50) for ch in text[:12]]


class TestTrainColabIterativeRL(unittest.TestCase):
    def test_partition_rl_rows_stratified_disjoint_complete_balanced(self) -> None:
        rows = []
        idx = 0
        for bucket, subtype, n in [
            ("android_gxml", "click", 450),
            ("tool_call", "single", 300),
            ("multi_turn", "policy", 250),
        ]:
            for _ in range(n):
                rows.append({"id": idx, "metadata": {"bucket": bucket, "subtype": subtype}})
                idx += 1

        shards = partition_rl_rows_stratified(rows, num_rounds=5, seed=42)
        self.assertEqual(len(shards), 5)

        seen = set()
        for shard in shards:
            self.assertEqual(len(shard), 200)
            b_counts = collections.Counter(r["metadata"]["bucket"] for r in shard)
            self.assertEqual(b_counts["android_gxml"], 90)
            self.assertEqual(b_counts["tool_call"], 60)
            self.assertEqual(b_counts["multi_turn"], 50)
            for r in shard:
                seen.add(r["id"])

        self.assertEqual(len(seen), 1000)

    def test_partition_deterministic(self) -> None:
        rows = [{"id": i, "metadata": {"bucket": "a" if i % 2 else "b", "subtype": "s"}} for i in range(53)]
        s1 = partition_rl_rows_stratified(rows, num_rounds=5, seed=123)
        s2 = partition_rl_rows_stratified(rows, num_rounds=5, seed=123)
        self.assertEqual([[r["id"] for r in x] for x in s1], [[r["id"] for r in x] for x in s2])
        self.assertEqual(sum(len(x) for x in s1), 53)

    def test_compute_clean_group_advantages_filters_tiny_spread_and_floors_std(self) -> None:
        advs, ok = compute_clean_group_advantages([1.0, 1.0, 1.0, 1.0])
        self.assertFalse(ok)
        self.assertEqual(advs, [0.0, 0.0, 0.0, 0.0])

        advs, ok = compute_clean_group_advantages([0.92, 0.94, 0.93, 0.92], min_spread=0.05)
        self.assertFalse(ok)

        advs, ok = compute_clean_group_advantages([0.90, 0.90, 0.90, 0.80], min_spread=0.05, std_floor=0.15)
        self.assertTrue(ok)
        self.assertAlmostEqual(sum(advs), 0.0, places=6)
        self.assertLess(abs(advs[3]), 1.0)

        advs, ok = compute_clean_group_advantages([1.0, 0.5, -0.5, -1.0])
        self.assertTrue(ok)
        self.assertAlmostEqual(sum(advs), 0.0, places=6)
        self.assertGreater(advs[0], advs[1])
        self.assertGreater(advs[1], advs[2])
        self.assertGreater(advs[2], advs[3])

    def test_strict_tito_enforces_exact_output_ids_and_logprob_alignment(self) -> None:
        tok = _DummyTokenizer()
        good = {
            "text": "<|tool_call_start|>[ping(x=1)]<|tool_call_end|><|im_end|>",
            "output_ids": [101, 102, 103, 7],
            "meta_info": {
                "output_token_logprobs": [
                    (-0.1, 101, None),
                    (-0.2, 102, None),
                    (-0.3, 103, None),
                    (-0.01, 7, None),
                ]
            },
        }
        c_ids, clean, lps = extract_strict_tito_completion(
            good, tok, strict_tito=True, require_logprobs=True
        )
        self.assertEqual(c_ids, [101, 102, 103, 7])
        self.assertEqual(clean, "<|tool_call_start|>[ping(x=1)]<|tool_call_end|>")
        self.assertEqual(lps, [-0.1, -0.2, -0.3, -0.01])

        # Missing output_ids under strict_tito=True must raise!
        with self.assertRaises(ValueError):
            extract_strict_tito_completion({"text": "hello"}, tok, strict_tito=True)

        # Mismatched token ID inside output_token_logprobs must raise!
        bad_lp = {
            "text": "hi",
            "output_ids": [101, 102],
            "meta_info": {"output_token_logprobs": [(-0.1, 101, None), (-0.2, 999, None)]},
        }
        with self.assertRaises(ValueError):
            extract_strict_tito_completion(bad_lp, tok, strict_tito=True, require_logprobs=True)

    def test_decode_routed_experts_u8_slices_moe_layers_cleanly(self) -> None:
        # Simulate LFM2-24B layout: T=5 tokens, 6 total layers (2 dense + 4 MoE), top_k=4
        full_ints = []
        expected_moe = bytearray()
        for t in range(5):
            for lyr in range(6):
                if lyr < 2:
                    vals = [0, 0, 0, 0]
                else:
                    vals = [lyr, (lyr + t) % 64, (lyr + 2 * t) % 64, 63]
                    expected_moe.extend(vals)
                full_ints.extend(vals)
        raw_bytes = struct.pack(f"<{len(full_ints)}i", *full_ints)
        b64 = base64.b64encode(raw_bytes).decode("utf-8")

        u8 = decode_routed_experts_u8_bytes(
            b64, expected_tokens=5, num_hidden_layers=6, num_dense_layers=2, top_k=4
        )
        self.assertEqual(len(u8), 5 * 4 * 4)
        self.assertEqual(u8, bytes(expected_moe))

        # Wrong token length must fail loudly
        with self.assertRaises(ValueError):
            decode_routed_experts_u8_bytes(
                b64, expected_tokens=6, num_hidden_layers=6, num_dense_layers=2, top_k=4
            )

    def test_build_active_group_records_tito_r3_slab_and_miles_reward(self) -> None:
        tok = _DummyTokenizer()
        item = {
            "prompt_ids": [1, 2, 3, 4],
            "bucket": "tool_call",
            "subtype": "single",
            "label": {
                "task_type": "tool_call",
                "expected_behavior": "call",
                "tool_calls": [{"name": "get_weather", "arguments": {"city": "Tokyo"}}],
                "valid_tool_names": ["get_weather"],
            },
            "metadata": {"task_type": "tool_call", "bucket": "tool_call", "subtype": "single"},
        }
        # prompt_len=4, comp_len=3 -> T_re = 4 + 3 - 1 = 6; 4 total layers (2 dense + 2 MoE), top_k=2
        re_good_bytes = struct.pack("<48i", *([11] * 48))
        re_bad_bytes = struct.pack("<48i", *([29] * 48))
        good_out = {
            "text": '<|tool_call_start|>[get_weather(city="Tokyo")]<|tool_call_end|><|im_end|>',
            "output_ids": [20, 21, 7],
            "meta_info": {
                "output_token_logprobs": [(-0.05, 20, None), (-0.04, 21, None), (-0.01, 7, None)],
                "routed_experts": base64.b64encode(re_good_bytes).decode("utf-8"),
            },
        }
        bad_out = {
            "text": "I cannot check the weather right now.<|im_end|>",
            "output_ids": [30, 31, 7],
            "meta_info": {
                "output_token_logprobs": [(-0.8, 30, None), (-0.7, 31, None), (-0.02, 7, None)],
                "routed_experts": base64.b64encode(re_bad_bytes).decode("utf-8"),
            },
        }
        slab = io.BytesIO()
        r3_cfg = {"num_hidden_layers": 4, "num_dense_layers": 2, "num_moe_layers": 2, "top_k": 2}
        active, stats, end_cursor = build_active_group_records(
            [item],
            [[good_out, bad_out]],
            tok,
            strict_tito=True,
            require_logprobs=True,
            r3_config=r3_cfg,
            r3_slab_fh=slab,
            r3_byte_cursor=0,
        )
        self.assertEqual(stats["total_prompts"], 1)
        self.assertEqual(stats["active_groups"], 1)
        self.assertEqual(end_cursor, 2 * (6 * 2 * 2))
        trajs = active[0]["trajectories"]
        self.assertGreater(trajs[0]["reward"], trajs[1]["reward"])
        self.assertGreater(trajs[0]["adv"], 0.0)
        self.assertLess(trajs[1]["adv"], 0.0)
        self.assertEqual(trajs[0]["sglang_lps"], [-0.05, -0.04, -0.01])

        raw_buf = slab.getvalue()
        off0, t0 = trajs[0]["r3_offset"], trajs[0]["r3_tokens"]
        off1, t1 = trajs[1]["r3_offset"], trajs[1]["r3_tokens"]
        slice0 = raw_buf[off0 : off0 + t0 * 2 * 2]
        slice1 = raw_buf[off1 : off1 + t1 * 2 * 2]
        self.assertEqual(slice0, bytes([11] * (t0 * 2 * 2)))
        self.assertEqual(slice1, bytes([29] * (t1 * 2 * 2)))

    def test_compute_grpo_loss_terms_dapo_clip_tis_and_k3_kl(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in local test env")

        ref_lp = torch.tensor([-1.0, -2.0, -0.5])
        old_lp = ref_lp.clone()
        rollout_lp = ref_lp.clone()

        new_lp_id = ref_lp.clone().requires_grad_(True)
        loss, pg, kl, clip_f, tis_w = compute_grpo_loss_terms(
            new_lp_id, old_lp, ref_lp, adv=1.5, kl_coef=0.04, rollout_lp=rollout_lp, tis_cap=2.0
        )
        self.assertAlmostEqual(float(kl.item()), 0.0, places=6)
        self.assertAlmostEqual(float(pg.item()), -1.5, places=6)
        self.assertAlmostEqual(clip_f, 0.0, places=6)
        self.assertAlmostEqual(tis_w, 1.0, places=6)
        loss.backward()
        self.assertIsNotNone(new_lp_id.grad)

        # TIS capping when old_lp >> rollout_lp (e.g. +3.0 -> exp(3) ~ 20.1 capped to 2.0)
        diverged_rollout = old_lp - 3.0
        new_lp_hi = (old_lp + math.log(1.8)).detach().requires_grad_(True)
        loss2, pg2, kl2, clip_f2, tis_w2 = compute_grpo_loss_terms(
            new_lp_hi,
            old_lp,
            ref_lp,
            adv=1.0,
            eps_low=0.20,
            eps_high=0.28,
            kl_coef=0.04,
            rollout_lp=diverged_rollout,
            tis_cap=2.0,
        )
        self.assertAlmostEqual(tis_w2, 2.0, places=5)
        self.assertAlmostEqual(float(pg2.item()), -1.28 * 2.0, places=4)
        self.assertGreater(float(kl2.item()), 0.0)
        self.assertAlmostEqual(clip_f2, 1.0, places=6)

    def test_cli_defaults_updated_for_clean_grpo(self) -> None:
        args = build_arg_parser().parse_args([])
        self.assertEqual(args.lora_dropout, 0.0)
        self.assertEqual(args.max_prompt_len, 7680)
        self.assertEqual(args.max_new_tokens, 512)
        self.assertEqual(args.sglang_context_len, 8704)
        self.assertFalse(args.allow_unverified)
        self.assertIsNone(args.expected_pruner_hash)

    def test_safety_lock_2_blocks_unverified_or_stale_and_forwards_flags(self) -> None:
        exp_hash = "cafe12345678"
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)

            # 1. Missing manifest.json -> fails
            args_missing = build_arg_parser().parse_args(
                ["--data-dir", str(data_dir), "--expected-pruner-hash", exp_hash]
            )
            with self.assertRaises(FileNotFoundError):
                verify_rl_dataset_safety_lock(args_missing)

            # 2. Stale pruner_hash -> fails even with --allow-unverified
            (data_dir / "manifest.json").write_text(
                json.dumps({"pruner_hash": "dead00000000", "eval_verified": True, "eval_verified_pruner_hash": "dead00000000"}),
                encoding="utf-8",
            )
            args_stale = build_arg_parser().parse_args(
                ["--data-dir", str(data_dir), "--expected-pruner-hash", exp_hash, "--allow-unverified"]
            )
            with self.assertRaises(RuntimeError):
                verify_rl_dataset_safety_lock(args_stale)

            # 3. Matching hash, eval_verified=False -> fails on full run, passes on --allow-unverified or --dry-run-smoke
            (data_dir / "manifest.json").write_text(
                json.dumps({"pruner_hash": exp_hash, "eval_verified": False}),
                encoding="utf-8",
            )
            args_full = build_arg_parser().parse_args(
                ["--data-dir", str(data_dir), "--expected-pruner-hash", exp_hash]
            )
            with self.assertRaises(RuntimeError):
                verify_rl_dataset_safety_lock(args_full)

            args_bypass = build_arg_parser().parse_args(
                ["--data-dir", str(data_dir), "--expected-pruner-hash", exp_hash, "--allow-unverified"]
            )
            verify_rl_dataset_safety_lock(args_bypass)

            args_smoke = build_arg_parser().parse_args(
                ["--data-dir", str(data_dir), "--expected-pruner-hash", exp_hash, "--dry-run-smoke"]
            )
            verify_rl_dataset_safety_lock(args_smoke)

            # 4. Valid manifest with eval_verified=True and matching hash passes full run
            (data_dir / "manifest.json").write_text(
                json.dumps({"pruner_hash": exp_hash, "eval_verified": True, "eval_verified_pruner_hash": exp_hash}),
                encoding="utf-8",
            )
            m = verify_rl_dataset_safety_lock(args_full)
            self.assertEqual(m["pruner_hash"], exp_hash)

            # 5. Subprocess flag forwarding preserves both flags
            cmd = ["python", "script.py"]
            _append_safety_lock_flags(cmd, args_bypass)
            self.assertIn("--allow-unverified", cmd)
            self.assertIn("--expected-pruner-hash", cmd)
            self.assertIn(exp_hash, cmd)

    def test_grpo_prompt_encoding_safe_enable_thinking_false_on_qwen35(self) -> None:
        qwen_dir = Path(__file__).resolve().parent.parent / "base_model_qwen35_4b"
        if not qwen_dir.exists():
            self.skipTest("base_model_qwen35_4b not present locally")
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest("transformers not installed in this python environment")

        qtok = AutoTokenizer.from_pretrained(str(qwen_dir))
        row = {
            "prompt": [{"role": "user", "content": "Check weather in Tokyo"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
            "label": {"expected_behavior": "call", "tool_calls": []},
            "metadata": {"bucket": "tool_call", "subtype": "single", "task_type": "tool_call"},
        }
        item = encode_grpo_prompt_row(row, qtok, max_prompt_len=7680)
        self.assertIsNotNone(item)
        assert item is not None
        decoded = qtok.decode(item["prompt_ids"])
        # With enable_thinking=False, Qwen3.5 closes the empty think block before assistant generation
        self.assertTrue(decoded.endswith("<think>\n\n</think>\n\n"), f"Unexpected prompt suffix: {decoded[-40:]!r}")


if __name__ == "__main__":
    unittest.main()
