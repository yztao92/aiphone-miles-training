#!/usr/bin/env python3
"""Unit tests for Safety Lock #1 hard gates in `audit_commander_dataset.py`."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

TESTS_DIR = Path(__file__).resolve().parent
SFT_DIR = TESTS_DIR.parent
if str(SFT_DIR) not in sys.path:
    sys.path.insert(0, str(SFT_DIR))

import audit_commander_dataset as audit_mod  # noqa: E402
import pruner_grouped_xml as pgx  # noqa: E402
import raw_ui_ir as ir  # noqa: E402
import t3a_formatter as t3a  # noqa: E402


def _make_clean_v3_dir(
    root: Path,
    *,
    pruner_hash: str | None = None,
    eval_verified: bool = False,
    eval_verified_pruner_hash: str | None = None,
    eval_verified_report: str | None = None,
    target_drop_rate: float | None = 0.08,
    n_gui_train: int = 10,
    ellipsis_indices: set[int] | None = None,
    cap_hit_indices: set[int] | None = None,
    cjk_indices: set[int] | None = None,
    extra_sft_train: List[Dict[str, Any]] | None = None,
    extra_sft_val: List[Dict[str, Any]] | None = None,
    extra_rl_train: List[Dict[str, Any]] | None = None,
    extra_rl_val: List[Dict[str, Any]] | None = None,
    extra_dpo_train: List[Dict[str, Any]] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    ph = pruner_hash or ir.compute_pruner_hash()
    pmh = t3a.get_t3a_prompt_hash()
    ellipsis_set = ellipsis_indices or set()
    cap_set = cap_hit_indices or set()
    cjk_set = cjk_indices or set()

    sft_train: List[Dict[str, Any]] = []
    sft_val: List[Dict[str, Any]] = []
    rl_train: List[Dict[str, Any]] = []
    rl_val: List[Dict[str, Any]] = []
    dpo_train: List[Dict[str, Any]] = []
    dpo_val: List[Dict[str, Any]] = []

    def _build_gui_pair(idx: int, ep_id: str) -> tuple[Dict[str, Any], Dict[str, Any]]:
        if idx in cap_set:
            n_nodes = pgx.RUNTIME_MAX_ITEMS
            tokens = [f"[{k}]Item {k}" for k in range(n_nodes)]
            ui_block = "<header>\n" + "|".join(tokens[:2]) + "\n<list scroll>\n" + "\n".join(f"<c>{t}</c>" for t in tokens[2:])
            idx_labels = {str(k): f"Item {k}" for k in range(n_nodes)}
            valid_idx = list(range(n_nodes))
        else:
            lbl1 = f"Very long truncated title {idx}…" if idx in ellipsis_set else (f"返回 {idx}" if idx in cjk_set else f"Wi-Fi {idx}")
            ui_block = f"<header>\n[0]Back|[1]{lbl1}\n<list scroll>\n<c>[2]Option {idx}|[3]Details {idx}</c>"
            idx_labels = {"0": "Back", "1": lbl1, "2": f"Option {idx}", "3": f"Details {idx}"}
            valid_idx = [0, 1, 2, 3]
        prompt = t3a.build_t3a_action_prompt(goal=f"Open setting {idx}", history=[], ui_elements_description=ui_block)
        asst = 'Reason: Tap target option.\nAction: {"action_type": "click", "index": 1}'
        meta = {
            "tools": None,
            "task_type": "android_t3a",
            "bucket": "android_gxml",
            "source": "android_control_gxml",
            "subtype": "t3a_click",
            "group_key": ep_id,
            "ui_format": "t3a_gxml_v2",
            "schema_version": "gxml_v2",
            "pruner_hash": ph,
            "prompt_hash": pmh,
            "valid_indices": valid_idx,
            "index_labels": idx_labels,
            "must_not_complete": True,
        }
        sft_row = {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": asst}], "metadata": dict(meta)}
        rl_row = {"prompt": [{"role": "user", "content": prompt}], "label": {"action_type": "click", "index": 1}, "metadata": dict(meta)}
        return sft_row, rl_row

    for i in range(n_gui_train):
        sr, rr = _build_gui_pair(i, f"ac_s00_e{i:04d}")
        sft_train.append(sr)
        rl_train.append(rr)

    sr_v, rr_v = _build_gui_pair(999, "ac_s00_e0999")
    sft_val.append(sr_v)
    rl_val.append(rr_v)

    # Add clean Bucket 1/2 + DPO records
    tool_def = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather lookup",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]
    sft_train.append(
        {
            "messages": [
                {"role": "system", "content": "Use tools carefully."},
                {"role": "user", "content": "Weather in Paris?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}],
                },
                {"role": "tool", "tool_call_id": "c1", "name": "get_weather", "content": '{"temp": 20}'},
                {"role": "assistant", "content": "It is 20C in Paris."},
            ],
            "metadata": {"tools": tool_def, "task_type": "tool_call", "bucket": "tool_call", "source": "when2call", "group_key": "w2c_0"},
        }
    )
    rl_train.append(
        {
            "prompt": [{"role": "system", "content": "Use tools carefully."}, {"role": "user", "content": "Weather in London?"}],
            "tools": tool_def,
            "label": {"expected_behavior": "call", "tool_calls": [{"name": "get_weather", "arguments": {"city": "London"}}]},
            "metadata": {"tools": tool_def, "task_type": "tool_call", "bucket": "tool_call", "source": "when2call", "group_key": "w2c_1"},
        }
    )
    dpo_train.append(
        {
            "prompt": [{"role": "system", "content": "Use tools carefully."}, {"role": "user", "content": "Weather in Rome?"}],
            "tools": tool_def,
            "chosen": [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome"}}}]}],
            "rejected": [{"role": "assistant", "content": "I cannot check Rome weather."}],
            "metadata": {"tools": tool_def, "task_type": "tool_call", "bucket": "tool_call", "source": "when2call", "group_key": "w2c_2"},
        }
    )

    if extra_sft_train:
        sft_train.extend(extra_sft_train)
    if extra_sft_val:
        sft_val.extend(extra_sft_val)
    if extra_rl_train:
        rl_train.extend(extra_rl_train)
    if extra_rl_val:
        rl_val.extend(extra_rl_val)
    if extra_dpo_train:
        dpo_train.extend(extra_dpo_train)

    def _write_jl(p: Path, rows: List[Dict[str, Any]]) -> None:
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""), encoding="utf-8")

    _write_jl(root / "sft_train.jsonl", sft_train)
    _write_jl(root / "sft_val.jsonl", sft_val)
    _write_jl(root / "rl_train.jsonl", rl_train)
    _write_jl(root / "rl_val.jsonl", rl_val)
    _write_jl(root / "dpo_train.jsonl", dpo_train)
    _write_jl(root / "dpo_val.jsonl", dpo_val)

    manifest = {
        "dataset_version": "miles_global_v3",
        "gui_format": "t3a_gxml_v2",
        "ui_format": "t3a_gxml_v2",
        "schema_version": "gxml_v2",
        "pruner_hash": ph,
        "prompt_hash": pmh,
        "eval_verified": eval_verified,
        "eval_verified_report": eval_verified_report,
        "eval_verified_pruner_hash": eval_verified_pruner_hash,
        "target_drop_rate": target_drop_rate,
        "health_metrics": {"target_drop_rate": target_drop_rate},
    }
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return root


class TestAuditCommanderDatasetSafetyLock1(unittest.TestCase):
    def test_clean_dir_and_require_eval_verified_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = _make_clean_v3_dir(Path(td) / "clean", eval_verified=False, target_drop_rate=0.075)
            rep = audit_mod.audit_miles_v3_dir(d, expected_schema="gxml_v2")
            self.assertTrue(rep["passed"], f"issues={rep.get('issue_samples')}")
            self.assertEqual(rep["target_drop_rate"], 0.075)
            self.assertEqual(rep["t3a_action_coverage"]["sft_train"]["click"], 10)
            self.assertEqual(rep["t3a_action_coverage"]["rl_train"]["click"], 10)
            self.assertIn("answer", rep["t3a_action_coverage"]["zero_count_actions"])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(audit_mod.main(["--miles-dir", str(d), "--expected-schema", "gxml_v2"]), 0)
                # `--require-eval-verified` MUST fail when eval_verified=False
                self.assertEqual(
                    audit_mod.main(["--miles-dir", str(d), "--expected-schema", "gxml_v2", "--require-eval-verified"]), 1
                )

            # Mismatched eval_verified_pruner_hash MUST fail
            d_mismatch = _make_clean_v3_dir(
                Path(td) / "mismatch",
                eval_verified=True,
                eval_verified_report="aw_rep.json",
                eval_verified_pruner_hash="deadbeef0000",
            )
            rep_mm = audit_mod.audit_miles_v3_dir(d_mismatch, require_eval_verified=True)
            self.assertFalse(rep_mm["passed"])
            self.assertIn("eval_verified_pruner_hash_mismatch", rep_mm["issues"])

            # Matching eval_verified=True & hash -> PASS (exit 0)
            d_ok = _make_clean_v3_dir(
                Path(td) / "verified",
                eval_verified=True,
                eval_verified_report="aw_rep.json",
                eval_verified_pruner_hash=ir.compute_pruner_hash(),
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    audit_mod.main(["--miles-dir", str(d_ok), "--expected-schema", "gxml_v2", "--require-eval-verified"]), 0
                )

    def test_stale_pruner_hash_gate_and_allow_stale_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = _make_clean_v3_dir(Path(td) / "stale", pruner_hash="193a9bd17f57")
            rep_fail = audit_mod.audit_miles_v3_dir(d)
            self.assertFalse(rep_fail["passed"])
            self.assertIn("stale_manifest_pruner_hash", rep_fail["issues"])
            self.assertIn("stale_row_pruner_hash", rep_fail["issues"])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(audit_mod.main(["--miles-dir", str(d)]), 1)

            rep_ok = audit_mod.audit_miles_v3_dir(d, allow_stale_pruner=True)
            self.assertTrue(rep_ok["passed"], f"issues={rep_ok.get('issue_samples')}")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(audit_mod.main(["--miles-dir", str(d), "--allow-stale-pruner"]), 0)

    def test_ellipsis_cap_hit_and_cjk_hard_gates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. Ellipsis rate 2/11 = 18.2% > 10% -> FAIL
            d_ell = _make_clean_v3_dir(Path(td) / "ell", n_gui_train=10, ellipsis_indices={0, 1})
            rep_ell = audit_mod.audit_miles_v3_dir(d_ell)
            self.assertFalse(rep_ell["passed"])
            self.assertIn("ellipsis_truncation_rate_exceeded", rep_ell["issues"])
            self.assertGreater(rep_ell["fidelity_metrics"]["ellipsis_truncation_rate"], 0.10)
            # Raising threshold allows it
            self.assertTrue(audit_mod.audit_miles_v3_dir(d_ell, max_ellipsis_rate=0.25)["passed"])

            # 2. Cap-hit rate 1/11 = 9.09% > 3% -> FAIL
            d_cap = _make_clean_v3_dir(Path(td) / "cap", n_gui_train=10, cap_hit_indices={0})
            rep_cap = audit_mod.audit_miles_v3_dir(d_cap)
            self.assertFalse(rep_cap["passed"])
            self.assertIn("cap_hit_rate_exceeded", rep_cap["issues"])
            self.assertGreater(rep_cap["fidelity_metrics"]["cap_hit_rate"], 0.03)
            self.assertTrue(audit_mod.audit_miles_v3_dir(d_cap, max_cap_hit_rate=0.15)["passed"])

            # 3. CJK leak rate 1/11 = 9.09% > 1% -> FAIL
            d_cjk = _make_clean_v3_dir(Path(td) / "cjk", n_gui_train=10, cjk_indices={0})
            rep_cjk = audit_mod.audit_miles_v3_dir(d_cjk)
            self.assertFalse(rep_cjk["passed"])
            self.assertIn("cjk_leak_rate_exceeded", rep_cjk["issues"])
            self.assertGreater(rep_cjk["fidelity_metrics"]["cjk_leak_rate"], 0.01)
            self.assertTrue(audit_mod.audit_miles_v3_dir(d_cjk, max_cjk_rate=0.15)["passed"])

    def test_base_episode_inf_leak_and_contradictory_labels_with_tools_fp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. Cross-split base-episode `_inf` leak: `ac_s00_e0000` in train, `ac_s00_e0000_inf` in val
            ui_block = "<header>\n[0]Back|[1]Settings\n<list scroll>\n<c>[2]A|[3]B</c>"
            synth = t3a.synthesize_t3a_infeasible_from_ui_desc(ui_block, rng=__import__("random").Random(1), variant=1)
            self.assertIsNotNone(synth)
            u_inf, a_inf, lbl_inf, _ = synth
            inf_sft_val = {
                "messages": [{"role": "user", "content": u_inf}, {"role": "assistant", "content": a_inf}],
                "metadata": {
                    "tools": None,
                    "task_type": "android_t3a",
                    "bucket": "android_gxml",
                    "source": "android_control_gxml",
                    "subtype": "t3a_infeasible",
                    "group_key": "ac_s00_e0000_inf",
                    "ui_format": "t3a_gxml_v2",
                    "schema_version": "gxml_v2",
                    "pruner_hash": ir.compute_pruner_hash(),
                    "prompt_hash": t3a.get_t3a_prompt_hash(),
                    "valid_indices": [0, 1, 2, 3],
                    "must_not_complete": True,
                },
            }
            d_inf = _make_clean_v3_dir(Path(td) / "inf_leak", extra_sft_val=[inf_sft_val])
            rep_inf = audit_mod.audit_miles_v3_dir(d_inf)
            self.assertFalse(rep_inf["passed"])
            self.assertIn("train_val_base_episode_inf_leak", rep_inf["issues"])
            self.assertEqual(rep_inf["zero_overlap_gates"]["train_val_base_episode_inf_overlap"], 1)

            # 2. Same user text with DIFFERENT tools -> MUST PASS (`_prompt_fp_audit` includes `tools`!)
            tool_a = [{"type": "function", "function": {"name": "fn_a", "parameters": {"type": "object", "properties": {}}}}]
            tool_b = [{"type": "function", "function": {"name": "fn_b", "parameters": {"type": "object", "properties": {}}}}]
            sft_t_a = {
                "messages": [{"role": "user", "content": "Same prompt text"}, {"role": "assistant", "content": "Answer A"}],
                "metadata": {"tools": tool_a, "task_type": "tool_call", "bucket": "tool_call", "source": "when2call", "group_key": "gk_ta"},
            }
            sft_t_b = {
                "messages": [{"role": "user", "content": "Same prompt text"}, {"role": "assistant", "content": "Answer B"}],
                "metadata": {"tools": tool_b, "task_type": "tool_call", "bucket": "tool_call", "source": "when2call", "group_key": "gk_tb"},
            }
            d_diff_tools = _make_clean_v3_dir(Path(td) / "diff_tools", extra_sft_train=[sft_t_a, sft_t_b])
            rep_dt = audit_mod.audit_miles_v3_dir(d_diff_tools)
            self.assertTrue(rep_dt["passed"], f"issues={rep_dt.get('issue_samples')}")

            # 3. Identical (prompt, tools) with contradictory SFT AND RL labels -> MUST FAIL!
            sft_conflict = {
                "messages": [{"role": "user", "content": "Same prompt text"}, {"role": "assistant", "content": "Contradictory A2"}],
                "metadata": {"tools": tool_a, "task_type": "tool_call", "bucket": "tool_call", "source": "when2call", "group_key": "gk_ta2"},
            }
            rl_c1 = {
                "prompt": [{"role": "user", "content": "RL conflict prompt"}],
                "tools": tool_a,
                "label": {"expected_behavior": "call", "tool_calls": [{"name": "fn_a", "arguments": {}}]},
                "metadata": {"tools": tool_a, "task_type": "tool_call", "bucket": "tool_call", "source": "when2call", "group_key": "gk_rc1"},
            }
            rl_c2 = {
                "prompt": [{"role": "user", "content": "RL conflict prompt"}],
                "tools": tool_a,
                "label": {"expected_behavior": "clarify", "tool_calls": []},
                "metadata": {"tools": tool_a, "task_type": "tool_call", "bucket": "tool_call", "source": "when2call", "group_key": "gk_rc2"},
            }
            d_conf = _make_clean_v3_dir(
                Path(td) / "conflict",
                extra_sft_train=[sft_t_a, sft_conflict],
                extra_rl_train=[rl_c1, rl_c2],
            )
            rep_conf = audit_mod.audit_miles_v3_dir(d_conf)
            self.assertFalse(rep_conf["passed"])
            self.assertIn("intra_split_contradictory_sft_labels", rep_conf["issues"])
            self.assertIn("intra_split_contradictory_rl_labels", rep_conf["issues"])

    def test_bucket12_and_dpo_integrity_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_sft_empty_asst = {
                "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "   "}],
                "metadata": {"tools": None, "task_type": "tool_call", "bucket": "tool_call", "source": "toolace", "group_key": "bad_s1"},
            }
            bad_sft_str_args = {
                "messages": [
                    {"role": "user", "content": "Call fn"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "fn", "arguments": '{"a":1}'}}]},
                ],
                "metadata": {"tools": None, "task_type": "tool_call", "bucket": "tool_call", "source": "toolace", "group_key": "bad_s2"},
            }
            bad_dpo_eq = {
                "prompt": [{"role": "user", "content": "DPO dup prompt"}],
                "chosen": [{"role": "assistant", "content": "Same text"}],
                "rejected": [{"role": "assistant", "content": "Same text"}],
                "metadata": {"tools": None, "task_type": "tool_call", "bucket": "tool_call", "source": "when2call", "group_key": "bad_d1"},
            }
            d = _make_clean_v3_dir(
                Path(td) / "b12_bad",
                extra_sft_train=[bad_sft_empty_asst, bad_sft_str_args],
                extra_dpo_train=[bad_dpo_eq],
            )
            # Append a malformed JSON line to rl_val.jsonl
            with (d / "rl_val.jsonl").open("a", encoding="utf-8") as f:
                f.write("{not valid json\n")

            rep = audit_mod.audit_miles_v3_dir(d)
            self.assertFalse(rep["passed"])
            self.assertIn("b12_sft_empty_assistant_turn", rep["issues"])
            self.assertIn("b12_sft_non_dict_tool_call_arguments", rep["issues"])
            self.assertIn("dpo_chosen_equals_rejected", rep["issues"])
            self.assertIn("malformed_jsonl_line", rep["issues"])


if __name__ == "__main__":
    unittest.main()
