#!/usr/bin/env python3
"""Unit tests for P0 & Grouped XML vNext (`gxml_v2`) in `model_training/pruner_grouped_xml.py`."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CMD_DIR = HERE.parent
if str(CMD_DIR) not in sys.path:
    sys.path.insert(0, str(CMD_DIR))

from pruner_grouped_xml import (  # noqa: E402
    RUNTIME_TOKEN_BUDGET,
    SCHEMA_VERSION,
    GroupedUiElement,
    OcrBox,
    clean_str,
    est_tok,
    fuse_ocr_into_grouped_xml,
    is_developer_id_label,
    matches_excluded_candidate,
    prune_xml_grouped,
    truncate_label,
)


class PrunerP0Test(unittest.TestCase):
    def test_schema_version_and_p0_1_clean_str_strips_supplementary_pua(self) -> None:
        self.assertEqual("gxml_v2", SCHEMA_VERSION)
        self.assertEqual("上海", clean_str("上海 \U000f1a46"))
        self.assertEqual("广州, 深圳, ¥67, 起, $1299.00", clean_str("广州, 深圳, ¥, 67, 起, $ 1,299.00"))
        self.assertEqual("Line 1 Line 2 Line 3", clean_str("Line 1\nLine 2\r\n\tLine 3"))
        self.assertEqual("Line 1\\nLine 2\\n\\nLine 3", clean_str("Line 1\nLine 2\r\n\nLine 3", preserve_newlines=True))
        self.assertEqual("img_0001.jpg", clean_str("img_0001.jpg"))

    def test_p0_2_developer_id_labels_and_prefix_stripping(self) -> None:
        dev_ids = [
            "gs_searchlist_view_contentportal_item",
            "tronplayer_view",
            "icon_daoru@3x",
            "id_train_head_container#20261123114835#AIAgent",
            "view_top_container",
            "touchable_clear",
        ]
        for d in dev_ids:
            self.assertTrue(is_developer_id_label(d), d)
        preserved_user_texts = [
            "depart_city 上海站",
            "Wi-Fi",
            "2023_07_11_fancy_horse.exe",
            "contract_agreement.pdf",
            "note_uHkTL.md",
            "PXL_20230614_075718185.MP.jpg",
            "sdk_gphone_x86_64",
            "amelia.miller2709@gmail.com",
            "user@example.com",
            "@yo_cerebrarese10",
            "#meeting",
        ]
        for u in preserved_user_texts:
            self.assertFalse(is_developer_id_label(u), u)

        xml = """<hierarchy rotation="0">
          <node index="0" package="ctrip.android.view" class="android.widget.FrameLayout" bounds="[0,0][960,2142]">
            <node index="0" package="ctrip.android.view" class="android.widget.TextView" text="id_train_head_container#20261123114835#AIAgent" clickable="false" enabled="true" bounds="[20,40][600,100]" />
            <node index="1" package="ctrip.android.view" class="android.widget.TextView" text="icon_daoru@3x" clickable="false" enabled="true" bounds="[620,40][760,100]" />
            <node index="2" package="ctrip.android.view" class="android.widget.ImageView" content-desc="gs_searchlist_view_contentportal_item" clickable="true" enabled="true" bounds="[20,120][100,200]" />
            <node index="3" package="ctrip.android.view" class="android.widget.View" text="tronplayer_view" clickable="true" enabled="true" bounds="[820,120][920,200]" />
            <node index="4" package="ctrip.android.view" class="android.widget.LinearLayout" content-desc="depart_city" clickable="true" enabled="true" bounds="[40,500][440,620]">
              <node index="0" package="ctrip.android.view" class="android.widget.TextView" text="上海站" clickable="false" enabled="true" bounds="[50,520][240,600]" />
            </node>
            <node index="5" package="ctrip.android.view" class="android.widget.TextView" text="depart_city 上海站" clickable="true" enabled="true" bounds="[480,500][880,620]" />
            <node index="6" package="ctrip.android.view" class="android.widget.TextView" text="gs_searchlist_view_contentportal_item" clickable="false" enabled="true" bounds="[40,1950][500,2040]" />
          </node>
        </hierarchy>"""

        res = prune_xml_grouped(xml)
        for d in dev_ids[:4]:
            self.assertNotIn(d[:20], res.xml_text)
        self.assertNotIn("depart_city", res.xml_text)
        self.assertIn("[1:icon]@TL", res.xml_text)
        self.assertIn("[2:icon]@TR", res.xml_text)
        self.assertIn("[3]上海站|[4]上海站", res.xml_text)
        self.assertEqual(4, len(res.elements))

    def test_preserves_filenames_storage_emails_and_multiline_notes(self) -> None:
        xml = """<hierarchy rotation="0">
          <node index="0" package="com.google.android.documentsui" class="android.widget.FrameLayout" bounds="[0,0][1080,2400]">
            <node index="0" package="com.google.android.documentsui" class="android.widget.LinearLayout" clickable="true" enabled="true" bounds="[0,200][1080,340]">
              <node index="0" package="com.google.android.documentsui" class="android.widget.TextView" text="sdk_gphone_x86_64" clickable="false" enabled="true" bounds="[40,220][600,320]" />
            </node>
            <node index="1" package="com.google.android.documentsui" class="android.widget.LinearLayout" clickable="true" enabled="true" bounds="[0,360][1080,500]">
              <node index="0" package="com.google.android.documentsui" class="android.widget.TextView" text="2023_07_11_fancy_horse.exe" clickable="false" enabled="true" bounds="[40,380][700,440]" />
              <node index="1" package="com.google.android.documentsui" class="android.widget.TextView" text="21 B 15:34" clickable="false" enabled="true" bounds="[40,445][400,490]" />
            </node>
            <node index="2" package="com.google.android.documentsui" class="android.widget.TextView" text="contract_agreement.pdf" clickable="true" enabled="true" bounds="[40,520][700,620]" />
            <node index="3" package="net.gsantner.markor" class="android.widget.TextView" text="note_uHkTL.md" clickable="true" enabled="true" bounds="[40,640][700,740]" />
            <node index="4" package="net.gsantner.markor" class="android.widget.EditText" text="Line 1&#10;Line 2&#10;Monthly budget meeting" clickable="true" enabled="true" bounds="[40,760][1000,1100]" />
            <node index="5" package="com.google.android.gm" class="android.widget.TextView" text="amelia.miller2709@gmail.com" clickable="true" enabled="true" bounds="[40,1120][900,1220]" />
          </node>
        </hierarchy>"""
        res = prune_xml_grouped(xml, screen_w=1080, screen_h=2400)
        for must_keep in (
            "sdk_gphone_x86_64",
            "2023_07_11_fancy_horse.exe",
            "contract_agreement.pdf",
            "note_uHkTL.md",
            "Line 1\\nLine 2\\nMonthly budget meeting",
            "amelia.miller2709@gmail.com",
        ):
            self.assertIn(must_keep, res.xml_text)

    def test_codepoint_truncation_and_est_tok(self) -> None:
        s_num = "🎈🏕📸😨🎉🚀超长露营装备套装户外便携折叠帐篷防雨防晒自动速开四人家庭豪华全套装备限时特惠活动价 ¥299.5"
        tr = truncate_label(s_num, 48)
        self.assertEqual(48, len(tr))
        self.assertIn("…", tr)
        self.assertTrue(tr.endswith("价 ¥299.5"))

        s_plain = "🎈🏕📸😨🎉🚀纯文字无数字超长标题测试代码点截断不要拆断代理对表情符号末尾再补充一段很长的说明文字内容哈哈"
        tr2 = truncate_label(s_plain, 48)
        self.assertEqual(48, len(tr2))
        self.assertTrue(tr2.endswith("…"))
        self.assertGreater(est_tok(tr), 0)

    def test_forced_modal_ime_excluded_and_ocr_fusion(self) -> None:
        self.assertTrue(matches_excluded_candidate("卷纸啊", {"卷纸啊"}))
        self.assertTrue(matches_excluded_candidate("雅沐思本色卷纸特惠装", {"雅沐思本色卷纸"}))
        self.assertFalse(matches_excluded_candidate("ab", {"ab"}))

        xml = (
            '<hierarchy rotation="0">'
            '<node package="com.demo.app" class="android.widget.FrameLayout" bounds="[0,0][960,2142]">'
            '<node package="com.demo.app" class="android.widget.Button" text="顶部可见" clickable="true" enabled="true" bounds="[40,400][300,500]"/>'
            '<node package="com.demo.app" class="android.widget.Button" text="被键盘挡住" clickable="true" enabled="true" bounds="[40,1600][300,1700]"/>'
            "</node></hierarchy>"
        )
        res = prune_xml_grouped(xml, screen_w=960, screen_h=2142, ime_top_px=1300)
        self.assertIn("[1]顶部可见", res.xml_text)
        self.assertNotIn("被键盘挡住", res.xml_text)

        fused = fuse_ocr_into_grouped_xml(
            real_l1_elements=[GroupedUiElement(label="返回", bounds=(20, 120, 100, 200), clickable=True, enabled=True)],
            ocr_boxes=[
                OcrBox("×", (840, 140, 920, 220)),
                OcrBox("立即体验", (240, 1100, 720, 1200)),
            ],
            screen_w=960,
            screen_h=2142,
        )
        self.assertIn("[1]返回", fused.xml_text)
        self.assertIn("[2:icon]关闭", fused.xml_text)
        self.assertIn("[3]立即体验", fused.xml_text)
        self.assertLessEqual(est_tok(fused.xml_text), RUNTIME_TOKEN_BUDGET)

    def test_bilingual_primitives_and_zero_cjk_on_english_screens(self) -> None:
        en_xml = """<hierarchy rotation="0">
          <node package="com.demo.en" class="android.widget.FrameLayout" bounds="[0,0][1080,2400]">
            <node package="com.demo.en" class="android.widget.ImageButton" resource-id="com.demo.en:id/navigate_up" clickable="true" enabled="true" bounds="[20,80][120,180]" />
            <node package="com.demo.en" class="android.widget.ImageButton" resource-id="com.demo.en:id/iv_search" clickable="true" enabled="true" bounds="[700,80][800,180]" />
            <node package="com.demo.en" class="android.widget.ImageButton" resource-id="com.demo.en:id/btn_more" clickable="true" enabled="true" bounds="[920,80][1020,180]" />
            <node package="com.demo.en" class="android.widget.EditText" clickable="true" enabled="true" bounds="[40,260][1040,360]" />
            <node package="com.demo.en" class="android.widget.CheckBox" clickable="true" checkable="true" checked="false" enabled="true" bounds="[40,420][140,520]" />
            <node package="com.demo.en" class="android.widget.Switch" clickable="true" checkable="true" checked="true" enabled="true" bounds="[860,420][1020,520]" />
            <node package="com.demo.en" class="android.widget.ImageButton" resource-id="com.demo.en:id/volume_up" clickable="true" enabled="true" bounds="[40,600][140,700]" />
            <node package="com.demo.en" class="android.widget.ImageButton" resource-id="com.demo.en:id/btn_record" clickable="true" enabled="true" bounds="[200,600][300,700]" />
            <node package="com.demo.en" class="android.widget.ImageButton" resource-id="com.demo.en:id/btn_record_stop" clickable="true" enabled="true" bounds="[360,600][460,700]" />
            <node package="com.demo.en" class="android.widget.ImageButton" resource-id="com.demo.en:id/ivMicSearch" clickable="true" enabled="true" bounds="[520,600][620,700]" />
            <node package="com.demo.en" class="android.widget.ImageButton" resource-id="com.demo.en:id/imvClose" clickable="true" enabled="true" bounds="[680,600][780,700]" />
            <node package="com.demo.en" class="android.widget.ImageButton" resource-id="com.demo.en:id/cartView" clickable="true" enabled="true" bounds="[840,600][940,700]" />
            <node package="com.demo.en" class="android.widget.SeekBar" clickable="true" enabled="true" bounds="[40,780][340,860]" />
          </node>
        </hierarchy>"""
        res = prune_xml_grouped(en_xml, screen_w=1080, screen_h=2400)
        # 0% CJK pollution on English screens
        self.assertFalse(any("\u4e00" <= ch <= "\u9fff" for ch in res.xml_text), res.xml_text)
        for expected in (
            ":icon]Back",
            ":icon]Search",
            ":icon]More",
            ":input]Input",
            ":unchecked]Check",
            ":on]Switch",
            ":icon]volume up",
            ":icon]record",
            ":icon]record stop",
            ":icon]mic search",
            ":icon]Close",
            ":icon]Cart",
            ":icon]Slider",
        ):
            self.assertIn(expected, res.xml_text)
        # Ensure volume_up did NOT map to Back
        self.assertEqual(res.xml_text.count("Back"), 1)

    def test_switch_phrase_preservation_dedup_inheritance_math_symbols_body_text_and_hint(self) -> None:
        xml = """<hierarchy rotation="0">
          <node package="com.android.settings" class="android.widget.FrameLayout" bounds="[0,0][1080,2400]">
            <node package="com.android.settings" class="android.widget.LinearLayout" clickable="true" enabled="true" bounds="[0,300][1080,440]">
              <node package="com.android.settings" class="android.widget.TextView" text="Use Bluetooth" clickable="false" enabled="true" bounds="[40,320][700,375]" />
              <node package="com.android.settings" class="android.widget.TextView" text="Visible as Pixel 9" clickable="false" enabled="true" bounds="[40,380][700,430]" />
              <node package="com.android.settings" class="android.widget.Switch" text="OFF" clickable="true" checkable="true" checked="false" enabled="true" bounds="[860,320][1040,420]" />
            </node>
            <node package="com.android.settings" class="android.widget.LinearLayout" clickable="true" enabled="true" bounds="[0,460][1080,580]">
              <node package="com.android.settings" class="android.widget.TextView" text="All-day" clickable="false" enabled="true" bounds="[40,485][600,555]" />
              <node package="com.android.settings" class="android.widget.Switch" text="" clickable="true" checkable="true" checked="true" enabled="true" bounds="[0,460][1080,580]" />
            </node>
            <node package="com.android.settings" class="android.widget.FrameLayout" clickable="true" enabled="true" bounds="[40,620][1040,740]">
              <node package="com.android.settings" class="android.widget.TextView" text="Note Title" clickable="false" enabled="true" bounds="[60,640][400,720]" />
              <node package="com.android.settings" class="android.widget.EditText" text="" hint="" clickable="true" editable="true" enabled="true" bounds="[40,620][1040,740]" />
            </node>
            <node package="com.android.settings" class="android.widget.EditText" text="" hint="Enter description" clickable="true" editable="true" enabled="true" bounds="[40,780][1040,900]" />
            <node package="com.android.settings" class="android.widget.TextView" text="agents.txt" clickable="false" enabled="true" bounds="[40,960][220,1015]" />
            <node package="com.android.settings" class="android.widget.Button" text="+" clickable="true" enabled="true" bounds="[40,1100][180,1220]" />
            <node package="com.android.settings" class="android.widget.Button" text="-" clickable="true" enabled="true" bounds="[220,1100][360,1220]" />
            <node package="com.android.settings" class="android.widget.Button" text="=" clickable="true" enabled="true" bounds="[400,1100][540,1220]" />
            <node package="com.android.settings" class="android.widget.Button" text="&lt;" clickable="true" enabled="true" bounds="[580,1100][720,1220]" />
            <node package="com.android.settings" class="android.widget.Button" text="&gt;" clickable="true" enabled="true" bounds="[760,1100][900,1220]" />
          </node>
        </hierarchy>"""
        res = prune_xml_grouped(xml, screen_w=1080, screen_h=2400)
        self.assertFalse(any("\u4e00" <= ch <= "\u9fff" for ch in res.xml_text), res.xml_text)
        # Full multi-word English switch label preserved (NOT chopped to "Use开关")
        self.assertIn(":off]Use Bluetooth OFF", res.xml_text)
        # Overlapping full-row Switch inherits wrapper label cleanly
        self.assertIn(":on]All-day", res.xml_text)
        # Overlapping empty EditText inherits wrapper label "Note Title"
        self.assertIn(":input]Note Title", res.xml_text)
        # XML text="" + hint!="" sets is_hint=True -> :hint
        self.assertIn(":hint]Enter description", res.xml_text)
        # Single-line 55px body TextView preserved without 30%x3% drop
        self.assertIn(":text]agents.txt", res.xml_text)
        # Math / stepper / arrow buttons preserved
        for sym in ("]+", "]-", "]=", "]<", "]>"):
            self.assertIn(sym, res.xml_text)

    def test_non_modal_popup_vs_centered_dialog_and_long_ocr_labels(self) -> None:
        # Non-modal Paste/More options toolbar + Maps PiP must NOT wipe out background editor
        popup_xml = """<hierarchy rotation="0">
          <node package="net.gsantner.markor" class="android.widget.FrameLayout" bounds="[0,0][1080,2400]">
            <node package="net.gsantner.markor" class="android.widget.EditText" text="Line 1&#10;Line 2" clickable="true" editable="true" enabled="true" bounds="[40,300][1040,1600]" />
          </node>
          <node package="net.gsantner.markor" class="android.widget.FrameLayout" bounds="[120,220][860,360]">
            <node package="net.gsantner.markor" class="android.widget.Button" text="Paste" clickable="true" enabled="true" bounds="[140,240][440,340]" />
            <node package="net.gsantner.markor" class="android.widget.Button" text="More options" clickable="true" enabled="true" bounds="[480,240][840,340]" />
          </node>
          <node package="com.google.android.apps.maps" class="android.widget.FrameLayout" bounds="[690,1830][1040,2290]">
            <node package="com.google.android.apps.maps" class="android.widget.TextView" text="Head east" clickable="true" enabled="true" bounds="[720,1900][1000,2000]" />
          </node>
        </hierarchy>"""
        res_pop = prune_xml_grouped(popup_xml, screen_w=1080, screen_h=2400)
        self.assertIn(":input]Line 1\\nLine 2", res_pop.xml_text)
        self.assertIn("]Paste", res_pop.xml_text)
        self.assertIn("]More options", res_pop.xml_text)
        self.assertNotIn("<modal>", res_pop.xml_text)

        # True centered modal dialog DOES cast full-screen occlusion and renders in <modal>
        dialog_xml = """<hierarchy rotation="0">
          <node package="com.demo.app" class="android.widget.FrameLayout" bounds="[0,0][1080,2400]">
            <node package="com.demo.app" class="android.widget.Button" text="Behind Button" clickable="true" enabled="true" bounds="[40,300][400,420]" />
          </node>
          <node package="com.demo.app" class="android.widget.FrameLayout" bounds="[80,820][1000,1580]">
            <node package="com.demo.app" class="android.widget.TextView" text="Delete note?" clickable="false" enabled="true" bounds="[140,900][860,980]" />
            <node package="com.demo.app" class="android.widget.Button" text="Confirm" clickable="true" enabled="true" bounds="[560,1400][920,1520]" />
          </node>
        </hierarchy>"""
        res_dlg = prune_xml_grouped(dialog_xml, screen_w=1080, screen_h=2400)
        self.assertIn("<modal>", res_dlg.xml_text)
        self.assertIn("]Confirm", res_dlg.xml_text)
        self.assertNotIn("Behind Button", res_dlg.xml_text)

        # OCR fusion preserves >48-char labels up to 512 and uses English "Close" on EN screen
        long_lbl = "Complete English button label exceeding forty-eight characters cleanly without stale clipping"
        fused_en = fuse_ocr_into_grouped_xml(
            real_l1_elements=[GroupedUiElement(label=long_lbl, bounds=(40, 300, 900, 420), clickable=True, enabled=True)],
            ocr_boxes=[
                OcrBox("×", (840, 140, 920, 220)),
                OcrBox("Second OCR label also well above forty-eight characters to verify 512 cap", (40, 800, 900, 920)),
            ],
            screen_w=960,
            screen_h=2142,
        )
        self.assertIn(long_lbl, fused_en.xml_text)
        self.assertIn("Second OCR label also well above forty-eight characters to verify 512 cap", fused_en.xml_text)
        self.assertIn(":icon]Close", fused_en.xml_text)
        self.assertFalse(any("\u4e00" <= ch <= "\u9fff" for ch in fused_en.xml_text))


if __name__ == "__main__":
    unittest.main()
