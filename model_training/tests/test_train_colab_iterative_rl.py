#!/usr/bin/env python3
"""Offline unit tests for `model_training/train_colab_iterative_rl.py`."""

from __future__ import annotations

import collections
import math
import unittest

from model_training.train_colab_iterative_rl import (
    build_active_group_records,
    compute_clean_group_advantages,
    compute_grpo_loss_terms,
    extract_completion_token_ids,
    partition_rl_rows_stratified,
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
        # Zero variance -> filtered out
        advs, ok = compute_clean_group_advantages([1.0, 1.0, 1.0, 1.0])
        self.assertFalse(ok)
        self.assertEqual(advs, [0.0, 0.0, 0.0, 0.0])

        # Tiny spread below min_spread=0.05 -> filtered out
        advs, ok = compute_clean_group_advantages([0.92, 0.94, 0.93, 0.92], min_spread=0.05)
        self.assertFalse(ok)

        # Moderate spread -> std floored at 0.15, zero-sum
        advs, ok = compute_clean_group_advantages([0.90, 0.90, 0.90, 0.80], min_spread=0.05, std_floor=0.15)
        self.assertTrue(ok)
        self.assertAlmostEqual(sum(advs), 0.0, places=6)
        self.assertLess(abs(advs[3]), 1.0)  # std floor prevents blow-up

        # High spread -> zero-sum, positive for winner, negative for loser
        advs, ok = compute_clean_group_advantages([1.0, 0.5, -0.5, -1.0])
        self.assertTrue(ok)
        self.assertAlmostEqual(sum(advs), 0.0, places=6)
        self.assertGreater(advs[0], advs[1])
        self.assertGreater(advs[1], advs[2])
        self.assertGreater(advs[2], advs[3])

    def test_extract_completion_token_ids_prefers_output_ids_and_preserves_tool_tags(self) -> None:
        tok = _DummyTokenizer()
        out_with_ids = {
            "text": "<|tool_call_start|>[ping(x=1)]<|tool_call_end|><|im_end|>",
            "output_ids": [101, 102, 103, 7],
            "meta_info": {"finish_reason": {"type": "stop"}},
        }
        c_ids, clean = extract_completion_token_ids(out_with_ids, tok, eos_id=7, pad_id=0)
        self.assertEqual(c_ids, [101, 102, 103, 7])
        self.assertEqual(clean, "<|tool_call_start|>[ping(x=1)]<|tool_call_end|>")

        # Fallback re-encode appends EOS on stop
        out_no_ids = {
            "text": '{"action_type": "click", "index": 3}',
            "meta_info": {"finish_reason": {"type": "stop"}},
        }
        c_ids2, clean2 = extract_completion_token_ids(out_no_ids, tok, eos_id=7, pad_id=0)
        self.assertEqual(c_ids2[-1], 7)
        self.assertEqual(clean2, '{"action_type": "click", "index": 3}')

    def test_build_active_group_records_scores_with_miles_reward(self) -> None:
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
        good_out = {
            "text": '<|tool_call_start|>[get_weather(city="Tokyo")]<|tool_call_end|><|im_end|>',
            "output_ids": [20, 21, 7],
        }
        bad_out = {
            "text": "I cannot check the weather right now.<|im_end|>",
            "output_ids": [30, 31, 7],
        }
        active, stats = build_active_group_records([item], [[good_out, bad_out]], tok)
        self.assertEqual(stats["total_prompts"], 1)
        self.assertEqual(stats["active_groups"], 1)
        self.assertEqual(len(active), 1)
        trajs = active[0]["trajectories"]
        self.assertGreater(trajs[0]["reward"], trajs[1]["reward"])
        self.assertGreater(trajs[0]["adv"], 0.0)
        self.assertLess(trajs[1]["adv"], 0.0)

    def test_compute_grpo_loss_terms_dapo_clip_and_k3_kl(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in local test env")

        ref_lp = torch.tensor([-1.0, -2.0, -0.5])
        old_lp = ref_lp.clone()

        # At identity (new == old == ref), KL == 0 and ratio == 1
        new_lp_id = ref_lp.clone().requires_grad_(True)
        loss, pg, kl, clip_f = compute_grpo_loss_terms(new_lp_id, old_lp, ref_lp, adv=1.5, kl_coef=0.04)
        self.assertAlmostEqual(float(kl.item()), 0.0, places=6)
        self.assertAlmostEqual(float(pg.item()), -1.5, places=6)
        self.assertAlmostEqual(clip_f, 0.0, places=6)
        loss.backward()
        self.assertIsNotNone(new_lp_id.grad)

        # Positive shift beyond eps_high=0.28 -> clipped!
        new_lp_hi = (old_lp + math.log(1.8)).detach().requires_grad_(True)
        loss2, pg2, kl2, clip_f2 = compute_grpo_loss_terms(
            new_lp_hi, old_lp, ref_lp, adv=1.0, eps_low=0.20, eps_high=0.28, kl_coef=0.04
        )
        self.assertAlmostEqual(float(pg2.item()), -1.28, places=4)
        self.assertGreater(float(kl2.item()), 0.0)
        self.assertAlmostEqual(clip_f2, 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
