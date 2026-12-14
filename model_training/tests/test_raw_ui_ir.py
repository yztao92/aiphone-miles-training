#!/usr/bin/env python3
"""Unit tests for canonical `raw_ui_ir.py` (RawUiSnapshot IR, converters, geometric alts, v1compat renderer)."""

from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SFT_DIR = HERE.parent
if str(SFT_DIR) not in sys.path:
    sys.path.insert(0, str(SFT_DIR))

import pruner_grouped_xml as pgx  # noqa: E402
import raw_rerender as rr  # noqa: E402
import raw_ui_ir as ir  # noqa: E402
from tests.test_miles_global_dataset import _enc_forest, _enc_node  # noqa: E402


SAMPLE_XML = """<hierarchy rotation="0">
  <node package="com.demo.shop" class="android.widget.FrameLayout" bounds="[0,0][1080,2400]" clickable="false">
    <node package="com.demo.shop" class="android.widget.EditText" text="Search products" hint="Search products" bounds="[120,100][840,200]" clickable="true" focusable="true" focused="true" enabled="true" />
    <node package="com.demo.shop" class="android.widget.Button" text="Search" bounds="[860,100][1040,200]" clickable="true" enabled="true" />
    <node package="com.demo.shop" class="androidx.recyclerview.widget.RecyclerView" bounds="[0,240][1080,2200]" scrollable="true">
      <node package="com.demo.shop" class="android.widget.LinearLayout" bounds="[40,300][1040,520]" clickable="false">
        <node package="com.demo.shop" class="android.widget.TextView" text="Wireless Earbuds $49" bounds="[60,320][700,480]" clickable="true" enabled="true" />
        <node package="com.demo.shop" class="android.widget.Button" text="Add" bounds="[740,340][1000,460]" clickable="true" enabled="true" />
      </node>
      <node package="com.demo.shop" class="android.widget.LinearLayout" bounds="[40,560][1040,780]" clickable="false">
        <node package="com.demo.shop" class="android.widget.TextView" text="Sponsored Banner Promo" bounds="[60,580][700,740]" clickable="true" enabled="true" />
        <node package="com.demo.shop" class="android.widget.Button" text="Details" bounds="[740,600][1000,720]" clickable="true" enabled="true" />
      </node>
      <node package="com.demo.shop" class="android.widget.Button" text="Bottom Action" bounds="[100,1900][980,2060]" clickable="true" enabled="true" />
    </node>
  </node>
</hierarchy>"""


SAMPLE_MODAL_XML = """<hierarchy rotation="0">
  <node package="com.demo.shop" class="android.widget.FrameLayout" bounds="[0,0][1080,2400]" clickable="false">
    <node package="com.demo.shop" class="android.widget.TextView" text="Background Item" bounds="[80,400][600,520]" clickable="true" enabled="true" />
  </node>
  <node package="com.demo.shop" class="android.widget.FrameLayout" bounds="[80,700][1000,1400]" forced-modal="true" clickable="false">
    <node package="com.demo.shop" class="android.widget.TextView" text="Allow location?" bounds="[140,780][920,900]" clickable="false" enabled="true" />
    <node package="com.demo.shop" class="android.widget.Button" text="Allow" bounds="[140,1150][500,1300]" clickable="true" enabled="true" />
    <node package="com.demo.shop" class="android.widget.Button" text="Deny" bounds="[540,1150][920,1300]" clickable="true" enabled="true" />
  </node>
</hierarchy>"""


class TestRawUiIr(unittest.TestCase):
    def test_schema_and_pruner_hash_parity(self) -> None:
        self.assertEqual(ir.get_gxml_schema_version(), pgx.SCHEMA_VERSION)
        self.assertEqual(ir.get_gxml_schema_version(), "gxml_v2")
        self.assertEqual(ir.compute_pruner_hash(), pgx.get_pruner_hash())
        self.assertEqual(len(ir.get_prompt_hash()), 12)
        self.assertNotEqual(ir.get_prompt_hash(False), ir.get_prompt_hash(True))
        sample = "<header>\n[1]返回|[2:input]搜索商品\n<list scroll>\n<c>[3]无线耳机 ¥49|[4]加购</c>"
        self.assertEqual(ir.est_tok(sample), pgx.est_tok(sample))

    def test_snapshot_dict_and_gz_roundtrip(self) -> None:
        snap = ir.xml_str_to_raw_snapshot(
            SAMPLE_XML,
            episode_id="ep_rt_0",
            step_idx=2,
            goal="Add Wireless Earbuds to cart",
            source="unit_test",
            obs_raw={"screen_w": 1080, "screen_h": 2400, "ime_top_px": 1600, "excluded": ["Sponsored Banner Promo"]},
            gt_action_raw={"action_type": "click", "x": 850, "y": 400},
            history_raw=[
                {"kind": "OPEN_APP", "subgoal_idx": 0, "desc": "打开应用「Shop」", "outcome": "NEW_PAGE"},
                {"kind": "ACTION", "subgoal_idx": 0, "desc": "向下滑动页面", "outcome": "UPDATED"},
                {"kind": "ACTION", "subgoal_idx": 0, "desc": "向下滑动页面", "outcome": "UPDATED"},
            ],
        )
        self.assertEqual(snap.schema, ir.RAW_UI_IR_SCHEMA)
        self.assertEqual(snap.ime_top_px, 1600)
        self.assertEqual(snap.excluded, ["Sponsored Banner Promo"])

        with tempfile.TemporaryDirectory() as td:
            gz_path = Path(td) / "snaps.jsonl.gz"
            n_written = ir.write_snapshots_gz(gz_path, [snap])
            self.assertEqual(n_written, 1)
            loaded = list(ir.iter_snapshots_gz(gz_path))
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].to_dict(), snap.to_dict())

            # Re-rendering original vs loaded snapshot must be byte-for-byte identical
            r1 = ir.render_snapshot_to_v1compat(snap)
            r2 = ir.render_snapshot_to_v1compat(loaded[0])
            self.assertIsNotNone(r1)
            self.assertIsNotNone(r2)
            self.assertEqual(r1["user"], r2["user"])
            self.assertEqual(r1["assistant"], r2["assistant"])
            self.assertEqual(r1["label"], r2["label"])

    def test_xml_gz_forced_modal_ime_excluded_and_history_folding(self) -> None:
        gz_bytes = gzip.compress(SAMPLE_XML.encode("utf-8"))
        snap = ir.xml_str_to_raw_snapshot(
            gz_bytes,
            episode_id="ep_ime",
            step_idx=3,
            goal="Add Wireless Earbuds to cart",
            obs_raw={"screen_w": 1080, "screen_h": 2400, "ime_top_px": 1600, "excluded": ["Sponsored Banner Promo"]},
            gt_action_raw={"action_type": "click", "x": 850, "y": 400},
            history_raw=[
                {"kind": "ACTION", "subgoal_idx": 0, "desc": "向下滑动页面", "outcome": "UPDATED"},
                {"kind": "ACTION", "subgoal_idx": 0, "desc": "向下滑动页面", "outcome": "UPDATED"},
                {"kind": "ACTION", "subgoal_idx": 0, "desc": "向下滑动页面", "outcome": "UPDATED"},
            ],
        )
        res = ir.render_snapshot_to_v1compat(snap)
        self.assertIsNotNone(res)
        xml_txt = res["pruned"].xml_text
        # Compact gxml_v2 syntax checks
        self.assertIn("<list scroll>", xml_txt)
        self.assertIn("<c>", xml_txt)
        self.assertNotIn("</header>", xml_txt)
        self.assertNotIn("</list>", xml_txt)
        # IME top_px=1600 occludes Bottom Action at y=1900..2060
        self.assertNotIn("Bottom Action", xml_txt)
        # Excluded candidate gets clean `[id:excluded]label` with no `⛔`
        self.assertIn(":excluded]Sponsored Banner Promo", xml_txt)
        self.assertNotIn("⛔", xml_txt)
        # History uses Kotlin `HistoryRenderer` `×3` folding
        self.assertIn("×3", res["history_text"])
        self.assertEqual(res["label"]["action"], "click_id")
        self.assertEqual(res["label"]["label"], "Add")

        # Forced modal XML preserves forced-modal flag through RawUiSnapshot round-trip
        m_snap = ir.xml_str_to_raw_snapshot(
            SAMPLE_MODAL_XML,
            episode_id="ep_modal",
            step_idx=0,
            goal="Allow location permission",
            gt_action_raw={"action_type": "click", "x": 300, "y": 1220},
        )
        self.assertTrue(m_snap.forced_modal)
        m_res = ir.render_snapshot_to_v1compat(ir.RawUiSnapshot.from_dict(m_snap.to_dict()))
        self.assertIsNotNone(m_res)
        self.assertIn("<modal>", m_res["pruned"].xml_text)
        self.assertEqual(m_res["label"]["label"], "Allow")

    def test_ocr_fusion_matches_raw_rerender_byte_for_byte(self) -> None:
        base_xml = """<hierarchy rotation="0">
          <node package="com.demo.game" class="android.widget.FrameLayout" bounds="[0,0][960,2142]" clickable="false">
            <node package="com.demo.game" class="android.widget.ImageButton" content-desc="返回" bounds="[20,80][120,180]" clickable="true" enabled="true" />
          </node>
        </hierarchy>"""
        ocr_lines = [
            "立即领取\t280,900,680,1040",
            "×\t820,260,900,340",
        ]
        obs_raw = {
            "render_path": "ocr_fused",
            "path": "raw/iter_001.xml.gz",
            "screen_w": 960,
            "screen_h": 2142,
            "ime_top_px": 0,
            "ocr": ocr_lines,
        }
        snap = ir.xml_str_to_raw_snapshot(
            base_xml,
            episode_id="ep_ocr",
            step_idx=1,
            goal="关闭弹窗",
            obs_raw=obs_raw,
            gt_action_raw={"action_type": "click", "x": 860, "y": 300},
        )
        res = ir.render_snapshot_to_v1compat(snap)
        self.assertIsNotNone(res)
        self.assertEqual(res["label"]["action"], "click_id")
        self.assertEqual(res["label"]["label"], "关闭")

        # Verify byte-exact parity against `raw_rerender.rerender_step`
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            (run_dir / "raw").mkdir(parents=True)
            (run_dir / "raw" / "iter_001.xml.gz").write_bytes(gzip.compress(base_xml.encode("utf-8")))
            rerendered = rr.rerender_step(run_dir, {"obs": {"raw": obs_raw}})
            self.assertEqual(res["pruned"].xml_text, rerendered)

    def test_ac_forest_to_raw_snapshot_and_action_mapping(self) -> None:
        forest = _enc_forest(
            [
                _enc_node(x1=50, y1=100, x2=800, y2=200, text="Search settings", editable=True, focused=True),
                _enc_node(x1=50, y1=260, x2=900, y2=380, text="Network & internet", clickable=True),
                _enc_node(x1=50, y1=420, x2=900, y2=540, text="Connected devices", clickable=True),
                _enc_node(x1=50, y1=800, x2=900, y2=920, text="Apps & notifications", clickable=True),
                _enc_node(x1=0, y1=240, x2=1080, y2=2200, cls="androidx.recyclerview.widget.RecyclerView", scrollable=True),
            ]
        )
        # click_id
        s_click = ir.ac_forest_to_raw_snapshot(
            forest,
            episode_id="ac_ep1",
            step_idx=0,
            goal="Open Network settings",
            gt_action_raw={"action_type": "click", "x": 300, "y": 320},
        )
        r_click = ir.render_snapshot_to_v1compat(s_click)
        self.assertIsNotNone(r_click)
        self.assertEqual(r_click["label"]["action"], "click_id")
        self.assertEqual(r_click["label"]["label"], "Network & internet"[:16])

        # long_press
        s_lp = ir.ac_forest_to_raw_snapshot(
            forest,
            episode_id="ac_ep1",
            step_idx=1,
            goal="Long press Connected devices",
            gt_action_raw={"action_type": "long_press", "x": 300, "y": 480},
        )
        r_lp = ir.render_snapshot_to_v1compat(s_lp)
        self.assertIsNotNone(r_lp)
        self.assertEqual(r_lp["label"]["action"], "long_press")

        # type
        s_type = ir.ac_forest_to_raw_snapshot(
            forest,
            episode_id="ac_ep1",
            step_idx=2,
            goal="Search Wi-Fi",
            gt_action_raw={"action_type": "input_text", "text": "Wi-Fi"},
        )
        r_type = ir.render_snapshot_to_v1compat(s_type)
        self.assertIsNotNone(r_type)
        self.assertEqual(r_type["label"]["action"], "type")
        self.assertEqual(r_type["label"]["text"], "Wi-Fi")

        # scroll, back, home, open, note, answer, terminate(done|fail)
        for gt_raw, exp_act in [
            ({"action_type": "scroll", "direction": "down"}, "scroll"),
            ({"action_type": "navigate_back"}, "back"),
            ({"action_type": "navigate_home"}, "home"),
            ({"action_type": "open_app", "app_name": "Settings"}, "open"),
            ({"action": "note", "text": "Wi-Fi is on"}, "note"),
            ({"action": "answer", "text": "Wi-Fi is currently enabled."}, "answer"),
            ({"action": "terminate", "status": "done"}, "terminate"),
            ({"action": "terminate", "status": "fail"}, "terminate"),
        ]:
            s_a = ir.ac_forest_to_raw_snapshot(
                forest,
                episode_id="ac_ep1",
                step_idx=3,
                goal="Test action",
                gt_action_raw=gt_raw,
            )
            r_a = ir.render_snapshot_to_v1compat(s_a)
            self.assertIsNotNone(r_a, f"failed to render {gt_raw}")
            self.assertEqual(r_a["label"]["action"], exp_act)
            if gt_raw.get("status") == "fail":
                self.assertEqual(r_a["label"]["status"], "fail")

    def test_mine_grouped_geometric_alts_positive_and_negative(self) -> None:
        # Construct a synthetic GroupedPrunedScreen with:
        #   id=1: GT inner label button [100,400,500,520]
        #   id=2: Tight overlapping wrapper [90,390,530,530] (area ratio ~1.28, tight containment -> ACCEPT)
        #   id=3: Giant container [0,200,1080,1800] (>= 0.45 screen area -> REJECT)
        #   id=4: Disjoint sibling button [600,400,980,520] -> REJECT
        #   id=5: Overlapping forbidden commit button [100,400,500,520] "立即支付" -> REJECT
        #   id=6: Overlapping disabled button [100,400,500,520] -> REJECT
        mk = lambda idx, lbl, b, st="", clk=True: pgx.GroupedUiElement(
            id=idx,
            label=lbl,
            state=st,
            bounds=b,
            vis_bounds=b,
            center=((b[0] + b[2]) // 2, (b[1] + b[3]) // 2),
            clickable=clk,
            enabled=(st != "disabled"),
        )
        screen = pgx.GroupedPrunedScreen(
            xml_text="<list>\n[1]Wi-Fi|[2]Wi-Fi Settings|[3]Page|[4]Bluetooth|[5]立即支付|[6:disabled]Wi-Fi",
            raw_text="Wi-Fi Bluetooth",
            elements={
                1: mk(1, "Wi-Fi", (100, 400, 500, 520)),
                2: mk(2, "Wi-Fi Settings", (90, 390, 530, 530)),
                3: mk(3, "Page Container", (0, 200, 1080, 1800)),
                4: mk(4, "Bluetooth", (600, 400, 980, 520)),
                5: mk(5, "立即支付", (100, 400, 500, 520)),
                6: mk(6, "Wi-Fi", (100, 400, 500, 520), st="disabled"),
            },
            has_active_input=False,
            has_scrollable=False,
            has_modal=False,
            unlabeled_icon_count=0,
            screen_w=1080,
            screen_h=2400,
        )
        alts = ir.mine_grouped_geometric_alts(screen, 1)
        self.assertEqual(alts, [2])

    def test_render_snapshot_to_t3a_gxml_0based_actions_and_alts(self) -> None:
        import miles_reward as mr
        import t3a_formatter as t3a

        forest = _enc_forest(
            [
                _enc_node(x1=50, y1=100, x2=800, y2=200, text="Search settings", editable=True, focused=True),
                _enc_node(x1=50, y1=260, x2=900, y2=380, text="Network & internet", clickable=True),
                _enc_node(x1=50, y1=420, x2=900, y2=540, text="Connected devices", clickable=True),
                _enc_node(x1=50, y1=800, x2=900, y2=920, text="Apps & notifications", clickable=True),
                _enc_node(x1=0, y1=240, x2=1080, y2=2200, cls="androidx.recyclerview.widget.RecyclerView", scrollable=True),
            ]
        )

        # Click -> 0-based index, official T3A outer shell, NO system prompt, NO UIElement(
        s_click = ir.ac_forest_to_raw_snapshot(
            forest,
            episode_id="t3a_gxml_ep1",
            step_idx=0,
            goal="Open Network settings",
            gt_action_raw={"action_type": "click", "x": 300, "y": 320, "step_instruction": "Tap Network & internet"},
            history_raw=[{"kind": "OPEN_APP", "subgoal_idx": 0, "desc": "打开应用「Settings」", "outcome": "HOME"}],
        )
        r_click = ir.render_snapshot_to_t3a_gxml(s_click)
        self.assertIsNotNone(r_click)
        self.assertEqual(r_click["ui_format"], "t3a_gxml_v2")
        self.assertEqual(r_click["schema_version"], "gxml_v2")
        self.assertEqual(r_click["pruner_hash"], ir.compute_pruner_hash())
        self.assertEqual(r_click["prompt_hash"], t3a.get_t3a_prompt_hash())
        self.assertTrue(r_click["user"].startswith(t3a.PROMPT_PREFIX.format()))
        self.assertNotIn("UIElement(", r_click["user"])
        self.assertNotIn("打开应用", r_click["user"])
        self.assertIn('Opened the "Settings" app.', r_click["user"])

        n_elems = len(r_click["gxml_elements"])
        self.assertEqual(r_click["valid_indices"], list(range(n_elems)))
        self.assertNotIn(f"[{n_elems}]", r_click["gxml_0based_text"])
        idx = r_click["action_dict"]["index"]
        self.assertTrue(0 <= idx < n_elems)
        self.assertEqual(r_click["gxml_elements"][idx].label, "Network & internet")
        self.assertEqual(r_click["index_labels"][str(idx)], "Network & internet")
        self.assertIn("acceptable_alts", r_click["label"])
        self.assertNotIn("acceptable_alts", r_click["action_json"])
        # Self-score via score_t3a_response must be 1.0
        sc = mr.score_t3a_response(
            r_click["assistant"],
            r_click["label"],
            {"valid_indices": r_click["valid_indices"], "must_not_complete": True, "acceptable_alts": r_click["acceptable_alts"]},
        )
        self.assertEqual(sc["score"], 1.0)

        # Verify ALL official T3A action types render cleanly with 0-based indices
        for gt_raw, exp_type in [
            ({"action_type": "long_press", "x": 300, "y": 480}, "long_press"),
            ({"action_type": "input_text", "text": "Wi-Fi"}, "input_text"),
            ({"action_type": "scroll", "direction": "down"}, "scroll"),
            ({"action_type": "navigate_back"}, "navigate_back"),
            ({"action_type": "navigate_home"}, "navigate_home"),
            ({"action_type": "open_app", "app_name": "Settings"}, "open_app"),
            ({"action_type": "wait"}, "wait"),
            ({"action_type": "answer", "text": "Wi-Fi is enabled"}, "answer"),
            ({"action": "terminate", "status": "done"}, "status"),
            ({"action": "terminate", "status": "fail"}, "status"),
        ]:
            s_a = ir.ac_forest_to_raw_snapshot(
                forest, episode_id="t3a_gxml_ep1", step_idx=1, goal="Test action", gt_action_raw=gt_raw
            )
            r_a = ir.render_snapshot_to_t3a_gxml(s_a)
            self.assertIsNotNone(r_a, f"failed to render {gt_raw}")
            self.assertEqual(r_a["action_dict"]["action_type"], exp_type)
            if exp_type in ("long_press", "input_text"):
                self.assertTrue(0 <= r_a["action_dict"]["index"] < len(r_a["gxml_elements"]))
            if gt_raw.get("status") == "done":
                self.assertEqual(r_a["action_dict"]["goal_status"], "complete")
            elif gt_raw.get("status") == "fail":
                self.assertEqual(r_a["action_dict"]["goal_status"], "infeasible")

        # Verify 0-based geometric alts guard (max_norm_area=0.45, disabled/forbidden rejection)
        mk = lambda idx_v, lbl, b, st="", clk=True: pgx.GroupedUiElement(
            id=idx_v,
            label=lbl,
            state=st,
            bounds=b,
            vis_bounds=b,
            center=((b[0] + b[2]) // 2, (b[1] + b[3]) // 2),
            clickable=clk,
            enabled=(st != "disabled"),
        )
        screen = pgx.GroupedPrunedScreen(
            xml_text="<list>\n[1]Wi-Fi|[2]Wi-Fi Settings|[3]Page|[4]Bluetooth|[5]立即支付|[6:disabled]Wi-Fi",
            raw_text="Wi-Fi Bluetooth",
            elements={
                1: mk(1, "Wi-Fi", (100, 400, 500, 520)),
                2: mk(2, "Wi-Fi Settings", (90, 390, 530, 530)),
                3: mk(3, "Page Container", (0, 200, 1080, 1800)),
                4: mk(4, "Bluetooth", (600, 400, 980, 520)),
                5: mk(5, "立即支付", (100, 400, 500, 520)),
                6: mk(6, "Wi-Fi", (100, 400, 500, 520), st="disabled"),
            },
            has_active_input=False,
            has_scrollable=False,
            has_modal=False,
            unlabeled_icon_count=0,
            screen_w=1080,
            screen_h=2400,
        )
        alts_0based = ir.mine_t3a_gxml_geometric_alts(screen, gt_idx_0based=0, action_type="click")
        self.assertEqual(alts_0based, [{"action_type": "click", "index": 1}])

    def test_ac_forest_cyclic_and_deep_tree_safety(self) -> None:
        # Build a cyclic accessibility tree (0 -> 1 -> 0) that previously could trigger RecursionError
        n0 = _enc_node(x1=0, y1=0, x2=1080, y2=2400, text="Root", clickable=False, child_ids=[1])
        n1 = _enc_node(x1=50, y1=200, x2=500, y2=320, text="Cyclic Child", clickable=True, child_ids=[0])
        cyclic_forest = _enc_forest([n0, n1])
        root, sw, sh, pkg = ir.ac_forest_to_raw_tree(cyclic_forest)
        self.assertIsNotNone(root)
        d = ir.raw_xml_node_to_dict(root)
        self.assertIsNotNone(d)
        pruned = pgx.prune_tree_grouped_xml(ir.dict_to_raw_xml_node(d), screen_w=sw, screen_h=sh, runtime_slim=True)
        self.assertTrue(any("Cyclic Child" in el.label for el in pruned.elements.values()))

    def test_ac_forest_proto3_defaults_for_visible_and_enabled(self) -> None:
        from tests.test_miles_global_dataset import _enc_bounds, _enc_field_bytes, _enc_field_varint

        def _proto3_node(
            x1: int, y1: int, x2: int, y2: int, text: str, *, visible: bool, enabled: bool, clickable: bool = True
        ) -> bytes:
            # Proto3 omits false booleans from wire bytes (field 23=is_visible_to_user, field 16=is_enabled).
            b = _enc_field_bytes(2, _enc_bounds(x1, y1, x2, y2))
            b += _enc_field_bytes(3, b"android.widget.Button")
            b += _enc_field_bytes(6, b"com.demo.app")
            b += _enc_field_bytes(7, text.encode("utf-8"))
            if clickable:
                b += _enc_field_varint(14, 1)
            if enabled:
                b += _enc_field_varint(16, 1)
            if visible:
                b += _enc_field_varint(23, 1)
            return b

        forest = _enc_forest(
            [
                _proto3_node(40, 300, 500, 420, "Visible Enabled", visible=True, enabled=True),
                _proto3_node(40, 460, 500, 580, "Visible Disabled", visible=True, enabled=False),
                _proto3_node(40, 620, 500, 740, "Hidden Offscreen", visible=False, enabled=True),
            ]
        )
        root, sw, sh, pkg = ir.ac_forest_to_raw_tree(forest)
        self.assertIsNotNone(root)
        self.assertEqual(pkg, "com.demo.app")
        pruned = pgx.prune_tree_grouped_xml(root, screen_w=sw, screen_h=sh, runtime_slim=True)
        self.assertIn("]Visible Enabled", pruned.xml_text)
        self.assertIn(":disabled]Visible Disabled", pruned.xml_text)
        self.assertNotIn("Hidden Offscreen", pruned.xml_text)

    def test_ac_forest_multi_window_z_order_and_systemui_pkg_preserved(self) -> None:
        from tests.test_miles_global_dataset import _enc_bounds, _enc_field_bytes, _enc_field_varint

        def _mk_win(layer: int, bounds: tuple[int, int, int, int], nodes: list[bytes]) -> bytes:
            tree = b"".join(_enc_field_bytes(1, nb) for nb in nodes)
            w = _enc_field_bytes(1, _enc_bounds(*bounds))
            if layer:
                w += _enc_field_varint(4, layer)
            w += _enc_field_bytes(11, tree)
            return _enc_field_bytes(1, w)

        # Android getWindows() descending layer order: systemui (layer=3, 2 roots), popup menu (layer=2), main app (layer=0)
        sys_win = _mk_win(
            3,
            (0, 0, 1080, 120),
            [
                _enc_node(x1=20, y1=10, x2=180, y2=90, text="12:00", pkg="com.android.systemui", clickable=False),
                _enc_node(x1=900, y1=10, x2=1060, y2=90, text="100%", pkg="com.android.systemui", clickable=False),
            ],
        )
        popup_win = _mk_win(
            2,
            (658, 265, 1080, 868),
            [
                _enc_node(x1=658, y1=265, x2=1080, y2=868, cls="android.widget.FrameLayout", pkg="com.demo.note", clickable=False, child_ids=[1]),
                _enc_node(x1=680, y1=600, x2=1040, y2=720, text="Share", pkg="com.demo.note", clickable=True),
            ],
        )
        main_win = _mk_win(
            0,
            (0, 0, 1080, 2400),
            [
                _enc_node(x1=0, y1=0, x2=1080, y2=2400, cls="android.widget.FrameLayout", pkg="com.demo.note", clickable=False, child_ids=[1]),
                _enc_node(x1=40, y1=400, x2=1040, y2=1200, cls="android.widget.EditText", text="Grocery", pkg="com.demo.note", clickable=True, editable=True),
            ],
        )
        forest_bytes = sys_win + popup_win + main_win
        root, sw, sh, fg_pkg = ir.ac_forest_to_raw_tree(forest_bytes)
        self.assertIsNotNone(root)
        self.assertEqual(fg_pkg, "com.demo.note")
        # Sorted ascending by layer: [main(0), popup(2), systemui(3)]
        self.assertEqual([ch.window_layer for ch in root.children], [0, 2, 3])
        self.assertEqual(root.children[2].pkg, "com.android.systemui")
        pruned = pgx.prune_tree_grouped_xml(root, screen_w=sw, screen_h=sh, runtime_slim=True)
        # Popup "Share" survives on top (NOT erased by background window!) and non-modal popup does not wipe out "Grocery"
        self.assertIn("]Share", pruned.xml_text)
        self.assertIn(":input]Grocery", pruned.xml_text)
        self.assertNotIn("12:00", pruned.xml_text)

    def test_build_t3a_reason_word_boundary_trim_and_quote_sanitization(self) -> None:
        long_goal = (
            'Open Markor and create a new note titled "Quarterly Planning" containing the full summary of '
            "engineering milestones, delivery schedules, budget allocations, hardware inventory, and follow-up action items for next quarter"
        )
        long_txt = (
            'Please remember to review "Section 4" with Alice, Bob, and Charlie before Friday afternoon '
            "so we can finalize the release checklist cleanly without cutting words"
        )
        r_click, _ = ir.build_t3a_reason_and_summary({"action_type": "click", "index": 2}, long_goal, target_label="Save")
        self.assertEqual(r_click.count('"') % 2, 0, r_click)
        self.assertIn("engineering milestones", r_click)
        self.assertNotIn("next quarter", r_click)  # trimmed <= 180 chars cleanly at word boundary
        self.assertNotIn("allocati\"", r_click)

        r_type, s_type = ir.build_t3a_reason_and_summary(
            {"action_type": "input_text", "index": 1, "text": long_txt}, long_goal, target_label="Note body"
        )
        self.assertEqual(r_type.count('"') % 2, 0, r_type)
        self.assertEqual(s_type.count('"') % 2, 0, s_type)
        self.assertIn("'Section 4'", r_type)
        self.assertNotIn("without cutting words", r_type)


if __name__ == "__main__":
    unittest.main()
