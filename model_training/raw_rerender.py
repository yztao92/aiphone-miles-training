#!/usr/bin/env python3
"""
D0.1 Offline Raw-Tree Re-Renderer & Parity Checker (`docs/07_post_training.md` §2 D0.1).

Replays recorded `raw/iter_NNN.xml.gz` + `obs.raw` metadata (including `grouped`, `grouped_overlay`,
`ocr_fused`, `ime_top_px`, and `excluded`) through Python's Grouped XML vNext pruner and verifies
byte-for-byte parity with the on-device `obs.xml` recorded at collection time.

Usage:
  python3 model_training/raw_rerender.py --check bench/general_v1/runs/d0_smoke
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from pruner_grouped_xml import (  # noqa: E402
    fuse_ocr_into_grouped_xml,
    parse_ocr_boxes,
    prune_xml_grouped,
)

RERENDERABLE_PATHS = {"grouped", "grouped_overlay", "ocr_fused"}


def rerender_step(run_dir: Path | str, step: Dict[str, Any]) -> Optional[str]:
    """Re-renders a single step's raw gzipped XML / OCR boxes if eligible; returns `None` when ineligible."""
    if not isinstance(step, dict):
        return None
    obs = step.get("obs")
    if not isinstance(obs, dict):
        return None
    raw = obs.get("raw")
    if not isinstance(raw, dict):
        return None
    render_path = raw.get("render_path")
    if render_path not in RERENDERABLE_PATHS:
        return None

    sw = int(raw.get("screen_w") or 960)
    sh = int(raw.get("screen_h") or 2142)
    ime_raw = raw.get("ime_top_px")
    ime_top_px = int(ime_raw) if ime_raw is not None else 0
    raw_ex = raw.get("excluded") or []
    excluded_set: Optional[Set[str]] = {str(x) for x in raw_ex if str(x).strip()} or None
    rel_path = raw.get("path") or ""

    if render_path in ("grouped", "grouped_overlay"):
        if not rel_path:
            return None
        gz_file = Path(run_dir) / str(rel_path)
        if not gz_file.is_file():
            return None
        xml_text = gzip.decompress(gz_file.read_bytes()).decode("utf-8")
        return prune_xml_grouped(
            xml_text,
            screen_w=sw,
            screen_h=sh,
            excluded_NormKeys=excluded_set,
            runtime_slim=True,
            ime_top_px=ime_top_px,
        ).xml_text

    # render_path == "ocr_fused"
    ocr_boxes = parse_ocr_boxes(raw.get("ocr") or [])
    real_l1 = []
    base_raw_text = ""
    if rel_path:
        gz_file = Path(run_dir) / str(rel_path)
        if gz_file.is_file():
            xml_text = gzip.decompress(gz_file.read_bytes()).decode("utf-8")
            base_pruned = prune_xml_grouped(
                xml_text,
                screen_w=sw,
                screen_h=sh,
                excluded_NormKeys=excluded_set,
                runtime_slim=True,
                ime_top_px=ime_top_px,
            )
            real_l1 = [el for el in base_pruned.elements.values() if not el.is_unlabeled_icon]
            base_raw_text = base_pruned.raw_text
    if not ocr_boxes and not real_l1:
        return None

    scrim_range: Optional[Tuple[int, int]] = None
    if raw.get("scrim_norm_y_top") is not None and raw.get("scrim_norm_y_bottom") is not None:
        scrim_range = (int(raw["scrim_norm_y_top"]), int(raw["scrim_norm_y_bottom"]))

    return fuse_ocr_into_grouped_xml(
        real_l1_elements=real_l1,
        ocr_boxes=ocr_boxes,
        existing_raw_text=base_raw_text,
        screen_w=sw,
        screen_h=sh,
        excluded_NormKeys=excluded_set,
        scrim_norm_y_range=scrim_range,
    ).xml_text


def _read_steps(steps_file: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not steps_file.is_file():
        return out
    for ln in steps_file.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            out.append(json.loads(ln))
        except Exception:
            continue
    return out


def _check_single_task_dir(task_dir: Path) -> Dict[str, Any]:
    steps = _read_steps(task_dir / "steps.jsonl")
    total = 0
    eligible = 0
    match = 0
    ime_non_null = 0
    mismatches: List[Any] = []
    by_path: Dict[str, Dict[str, int]] = {}

    for s in steps:
        total += 1
        obs = s.get("obs") if isinstance(s.get("obs"), dict) else {}
        raw = obs.get("raw") if isinstance(obs.get("raw"), dict) else None
        path_key = str(raw.get("render_path") or "none") if raw is not None else "none"
        if raw is not None and raw.get("ime_top_px") is not None:
            ime_non_null += 1
        entry = by_path.setdefault(path_key, {"n": 0, "eligible": 0, "match": 0})
        entry["n"] += 1

        rerendered = rerender_step(task_dir, s)
        if rerendered is not None:
            eligible += 1
            entry["eligible"] += 1
            if rerendered == obs.get("xml"):
                match += 1
                entry["match"] += 1
            else:
                mismatches.append(s.get("iter"))

    return {
        "total": total,
        "eligible": eligible,
        "match": match,
        "match_rate": (match / eligible) if eligible > 0 else 1.0,
        "mismatches": mismatches,
        "by_path": by_path,
        "ime_non_null": ime_non_null,
    }


def check_run(run_dir: Path | str) -> Dict[str, Any]:
    """
    Checks `steps.jsonl` in a single task directory OR aggregates across all child task directories
    when `run_dir` is a multi-task run root (e.g. `bench/general_v1/runs/d0_smoke`).
    """
    p = Path(run_dir)
    if (p / "steps.jsonl").is_file():
        rep = _check_single_task_dir(p)
        rep.pop("ime_non_null", None)
        return rep

    sub_dirs = sorted(d for d in p.rglob("*") if d.is_dir() and (d / "steps.jsonl").is_file())
    total = 0
    eligible = 0
    match = 0
    ime_non_null = 0
    mismatches: List[Any] = []
    by_path: Dict[str, Dict[str, int]] = {}

    for sd in sub_dirs:
        sub_rep = _check_single_task_dir(sd)
        total += sub_rep["total"]
        eligible += sub_rep["eligible"]
        match += sub_rep["match"]
        ime_non_null += sub_rep["ime_non_null"]
        rel_name = str(sd.relative_to(p))
        for it in sub_rep["mismatches"]:
            mismatches.append(f"{rel_name}:{it}")
        for pk, pv in sub_rep["by_path"].items():
            dst = by_path.setdefault(pk, {"n": 0, "eligible": 0, "match": 0})
            dst["n"] += pv["n"]
            dst["eligible"] += pv["eligible"]
            dst["match"] += pv["match"]

    return {
        "tasks": len(sub_dirs),
        "total": total,
        "eligible": eligible,
        "match": match,
        "match_rate": (match / eligible) if eligible > 0 else 1.0,
        "mismatches": mismatches,
        "by_path": by_path,
        "ime_non_null": ime_non_null,
        "ime_non_null_rate": round(ime_non_null / total, 4) if total > 0 else 0.0,
        "path_share": {
            k: round(v["n"] / total, 4) if total > 0 else 0.0
            for k, v in sorted(by_path.items())
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", type=Path, required=True, help="Single task run dir or multi-task runs/<tag> dir")
    args = ap.parse_args()

    rep = check_run(args.check)
    if "path_share" not in rep and (args.check / "steps.jsonl").is_file():
        single = _check_single_task_dir(args.check)
        tot = max(1, single["total"])
        rep = {
            **rep,
            "ime_non_null": single["ime_non_null"],
            "ime_non_null_rate": round(single["ime_non_null"] / tot, 4) if single["total"] > 0 else 0.0,
            "path_share": {k: round(v["n"] / tot, 4) for k, v in sorted(rep["by_path"].items())},
        }
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0 if rep["match_rate"] >= 0.99 else 1


if __name__ == "__main__":
    raise SystemExit(main())
