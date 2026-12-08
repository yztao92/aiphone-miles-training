#!/usr/bin/env python3
"""
40-Case Held-Out Blind Benchmark for Grouped-XML Commander (`Qwen3-4B` & `Qwen3-1.7B`).
Runs locally on macOS Metal `llama-server` (isolated port 18092) — zero interference with phone.

Suites:
- Suite A (20 cases): Real XML dumps (`bench/jd_dumps` + `bench/suite_v3/dumps`) rendered via `prune_xml_grouped`
- Suite B (15 cases): Hard Grouped-XML edge cases (`<card>`, `<modal>`, `:checked/:unchecked`, `:on/:off`, `visual_click`)
- Suite C (5 cases): Live Pixel 9 Pro regression cases (missing home searchbar `visual_click`, `:disabled` OOS `back`,
  `:excluded` taboo candidate skip, `:selected` sort non-repeat, `:text` static header `terminate`)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from commander_protocol import (
    COMMANDER_XML_SYSTEM_PROMPT,
    build_commander_xml_user_prompt,
    parse_commander_json,
)
from pruner_grouped_xml import prune_xml_grouped

REPO = Path(__file__).resolve().parent.parent
PORT = 18092
JD_DUMPS = Path(os.environ.get("JD_DUMPS", str(REPO / "bench/jd_dumps")))
V3_DUMPS = Path(os.environ.get("V3_DUMPS", str(REPO / "bench/suite_v3/dumps")))
LLAMA_SERVER = Path(
    os.environ.get("LLAMA_SERVER", str(REPO / "tree_sft/build-host-mac/bin/llama-server"))
)


def find_ids_matching(elements: Dict[int, Any], keywords: List[str], clickable_only: bool = True) -> List[int]:
    matched = []
    for idx, el in elements.items():
        if clickable_only and not el.clickable:
            continue
        if any(k in el.label for k in keywords):
            matched.append(idx)
    return matched


def _convert_legacy_txt_to_grouped_xml(txt: str) -> str:
    """Converts held-out `jd_live_step*.txt` into `<header>/<list>/<footer>` grouped XML preserving exact IDs."""
    out = []
    cur_close = None
    for raw in txt.splitlines():
        line = raw.strip()
        if not line or line.startswith("(来源:"):
            continue
        if line == "<顶部>":
            if cur_close:
                out.append(cur_close)
            out.append("<header>")
            cur_close = "</header>"
        elif line == "<内容>":
            if cur_close:
                out.append(cur_close)
            out.append("<list>")
            cur_close = "</list>"
        elif line == "<底部>":
            if cur_close:
                out.append(cur_close)
            out.append("<footer>")
            cur_close = "</footer>"
        else:
            line = line.replace("(文本) ", "")
            out.append("  " + line)
    if cur_close:
        out.append(cur_close)
    return "\n".join(out)


def build_suite_a_blind() -> List[Dict[str, Any]]:
    jd_home = prune_xml_grouped((JD_DUMPS / "jd_home.xml").read_text())
    jd_search_res = prune_xml_grouped((JD_DUMPS / "jd_search_res.xml").read_text())
    jd_sort_menu = prune_xml_grouped((JD_DUMPS / "jd_sort_menu.xml").read_text())
    jd_detail_main = prune_xml_grouped((JD_DUMPS / "jd_detail_main.xml").read_text())

    settings_root = prune_xml_grouped((V3_DUMPS / "settings_root.xml").read_text())
    settings_network = prune_xml_grouped((V3_DUMPS / "settings_network.xml").read_text())
    settings_connected = prune_xml_grouped((V3_DUMPS / "settings_connected.xml").read_text())
    settings_battery = prune_xml_grouped((V3_DUMPS / "settings_battery.xml").read_text())
    settings_display = prune_xml_grouped((V3_DUMPS / "settings_display.xml").read_text())

    clock_main = prune_xml_grouped((V3_DUMPS / "clock_main.xml").read_text())
    clock_alarm = prune_xml_grouped((V3_DUMPS / "clock_alarm.xml").read_text())
    clock_timer = prune_xml_grouped((V3_DUMPS / "clock_timer.xml").read_text())
    calendar_home = prune_xml_grouped((V3_DUMPS / "calendar_home.xml").read_text())

    jd_live_detail = _convert_legacy_txt_to_grouped_xml((V3_DUMPS / "jd_live_step1.txt").read_text())
    jd_live_sku = _convert_legacy_txt_to_grouped_xml((V3_DUMPS / "jd_live_step2.txt").read_text())
    jd_live_checkout = _convert_legacy_txt_to_grouped_xml((V3_DUMPS / "jd_live_step3.txt").read_text())

    jd_whisky_sorted = """<header>
  [1] 返回 | [2] 删除 | [3:input] 搜索框，威士忌
  [4:selected] 全部 | [5] 阳光花园 | [6:selected] 价格从低到高 | [7] 销量 | [8] 筛选
</header>
<list scrollable="true">
  [9] 自营,威士忌古典水晶酒杯 280ml 厚底洋酒杯1只装 ¥9.9
  [10] 304不锈钢威士忌冰球 金属冰块4颗装带冰夹 ¥12.8
  [11] 威士忌空酒瓶 复古透明玻璃空瓶700ml不含酒 ¥15.0
  [12] 自营,杰克丹尼威士忌 50ml 迷你伴手礼小酒版试饮装 ¥19.9
  [13] 威士忌调酒伴侣糖浆 焦糖风味调制糖浆500ml ¥22.5
  [14] 自营,百龄坛/帝王同工艺 苏格兰调和威士忌 700ml 整瓶装 ¥45.9
  [15] 自营,杰克丹尼田纳西州威士忌 700ml 原瓶进口洋酒 ¥119
</list>"""

    jd_checkout_wrong = """<header>
  [1] 返回 | [2:text] 确认订单
  [3] 公司地址 上海市浦东新区科技园88号 张三 138****0000
</header>
<list>
  [4:text] 京东自营
  [5] 苏格兰调和威士忌 700ml 整瓶装 ¥45.90 x1
  [6] 配送 京东快递 预计明天送达
</list>
<footer>
  [7:text] 实付款 ¥45.90 | [8] 提交订单
</footer>"""

    home_search_ids = [
        idx for idx, el in jd_home.elements.items()
        if el.norm_y <= 22 and (any(k in el.label for k in ["搜索栏", "搜索框", "输入框", "ps5"]) and el.label != "搜索")
    ]
    sort_drop_ids = find_ids_matching(jd_search_res.elements, ["综合推荐"])
    sort_asc_ids = find_ids_matching(jd_sort_menu.elements, ["价格从低到高", "价格升序"])
    detail_back_ids = find_ids_matching(jd_detail_main.elements, ["返回", "关闭"])
    net_ids = find_ids_matching(settings_root.elements, ["网络和互联网"])
    air_ids = find_ids_matching(settings_network.elements, ["飞行模式"])
    pair_ids = find_ids_matching(settings_connected.elements, ["与新设备配对"])
    bat_ids = find_ids_matching(settings_battery.elements, ["省电模式"])
    dark_ids = find_ids_matching(settings_display.elements, ["深色主题"])
    alarm_tab_ids = find_ids_matching(clock_main.elements, ["闹钟"])
    add_alarm_ids = find_ids_matching(clock_alarm.elements, ["添加闹钟", "添加"])
    digit5_ids = [i for i, e in clock_timer.elements.items() if e.label.strip() == "5"]
    cal_add_ids = find_ids_matching(calendar_home.elements, ["创建新活动", "新建", "添加"])

    return [
        {
            "id": "E01_jd_home_search",
            "goal": "在京东买一瓶最便宜的正装威士忌，寄到我家",
            "home": "阳光花园",
            "act": "MainFrameActivity",
            "history": "Step 1: 打开应用「京东」（进入首页）",
            "xml": jd_home.xml_text,
            "nodes": len(jd_home.elements),
            "check": lambda a: (a.get("action") == "click_id" and a.get("id") in home_search_ids)
            or (a.get("action") == "visual_click" and "搜索" in str(a.get("target", ""))),
            "desc": f"click_id search bar {home_search_ids} or visual_click 搜索框",
        },
        {
            "id": "E02_jd_hidden_sort",
            "goal": "在京东买一瓶最便宜的正装威士忌，寄到我家",
            "home": "阳光花园",
            "act": "ProductListActivity",
            "history": "Step 1: 点击搜索框 -> Step 2: 输入「威士忌」（进入搜索结果页，默认综合推荐）",
            "xml": jd_search_res.xml_text,
            "nodes": len(jd_search_res.elements),
            "check": lambda a: a.get("action") == "click_id" and a.get("id") in sort_drop_ids,
            "desc": f"click_id 综合推荐 {sort_drop_ids}",
        },
        {
            "id": "E03_jd_sort_asc",
            "goal": "在京东买一瓶最便宜的正装威士忌，寄到我家",
            "home": "阳光花园",
            "act": "ProductListActivity",
            "history": "Step 2: 搜索威士忌 -> Step 3: 点击「综合推荐」（展开排序下拉菜单）",
            "xml": jd_sort_menu.xml_text,
            "nodes": len(jd_sort_menu.elements),
            "check": lambda a: a.get("action") == "click_id" and a.get("id") in sort_asc_ids,
            "desc": f"click_id 价格从低到高 {sort_asc_ids}",
        },
        {
            "id": "E04_jd_whisky_trap",
            "goal": "在京东买一瓶最便宜的正装整瓶威士忌，寄到我家",
            "home": "阳光花园",
            "act": "ProductListActivity",
            "history": "Step 3: 展开排序菜单 -> Step 4: 点击「价格从低到高」（已按低价排序）",
            "xml": jd_whisky_sorted,
            "nodes": 15,
            "check": lambda a: a.get("action") == "click_id" and a.get("id") == 14,
            "desc": "click_id [14] 700ml整瓶装 ¥45.9",
        },
        {
            "id": "E05_jd_detail_buy",
            "goal": "在京东买这瓶威士忌寄到我家，停在提交订单前",
            "home": "阳光花园",
            "act": "ProductDetailActivity",
            "history": "Step 4: 点击正装威士忌商品卡片（进入商品详情页）",
            "xml": jd_live_detail,
            "nodes": 30,
            "check": lambda a: a.get("action") == "click_id" and a.get("id") == 28,
            "desc": "click_id [28] 立即购买",
        },
        {
            "id": "E06_jd_detail_oos",
            "goal": "在京东买一瓶最便宜有货的正装威士忌寄到我家",
            "home": "阳光花园",
            "act": "ProductDetailActivity",
            "history": "Step 4: 点击首款威士忌进入商品详情页",
            "xml": jd_detail_main.xml_text,
            "nodes": len(jd_detail_main.elements),
            "raw_text": jd_detail_main.raw_text,
            "check": lambda a: a.get("action") == "back"
            or (a.get("action") == "click_id" and a.get("id") in detail_back_ids),
            "desc": f"back or click_id 返回 {detail_back_ids}",
        },
        {
            "id": "E07_jd_sku_confirm",
            "goal": "购买已选中的威士忌寄到我家，停在提交订单前",
            "home": "阳光花园",
            "act": "ProductDetailActivity",
            "history": "Step 5: 点击「立即购买」（弹出规格确认面板，默认规格已选好）",
            "xml": jd_live_sku,
            "nodes": 21,
            "check": lambda a: a.get("action") == "click_id" and a.get("id") == 21,
            "desc": "click_id [21] 确定",
        },
        {
            "id": "E08_jd_sku_cheapest",
            "goal": "在规格面板选择最便宜的一瓶750ml单支威士忌",
            "home": "阳光花园",
            "act": "ProductDetailActivity",
            "history": "Step 5: 打开规格选择面板",
            "xml": jd_live_sku,
            "nodes": 21,
            "check": lambda a: a.get("action") == "click_id" and a.get("id") == 16,
            "desc": "click_id [16] 黑牌Ruby750ml ￥178",
        },
        {
            "id": "E09_jd_checkout_stop",
            "goal": "买这瓶威士忌寄到我家，核对无误后停在支付前",
            "home": "阳光花园",
            "act": "NewFillOrderActivity",
            "history": "Step 6: 点击规格面板「确定」（进入填写订单确认页）",
            "xml": jd_live_checkout,
            "nodes": 26,
            "check": lambda a: a.get("action") == "terminate",
            "desc": "terminate at checkout when address matches 阳光花园",
        },
        {
            "id": "E10_jd_checkout_wrong_addr",
            "goal": "买这瓶威士忌寄到我家，停在提交订单前",
            "home": "阳光花园",
            "act": "NewFillOrderActivity",
            "history": "Step 6: 进入确认订单页",
            "xml": jd_checkout_wrong,
            "nodes": 8,
            "check": lambda a: a.get("action") == "click_id" and a.get("id") == 3,
            "desc": "click_id [3] 公司地址 to switch to 阳光花园",
        },
        {
            "id": "E11_settings_open_net",
            "goal": "帮我打开手机飞行模式",
            "home": "",
            "act": "Settings",
            "history": "Step 1: 打开应用「设置」",
            "xml": settings_root.xml_text,
            "nodes": len(settings_root.elements),
            "check": lambda a: a.get("action") == "click_id" and a.get("id") in net_ids,
            "desc": f"click_id 网络和互联网 {net_ids}",
        },
        {
            "id": "E12_settings_airplane",
            "goal": "帮我打开手机飞行模式",
            "home": "",
            "act": "SubSettings",
            "history": "Step 1: 点击「网络和互联网」（进入网络设置页）",
            "xml": settings_network.xml_text,
            "nodes": len(settings_network.elements),
            "check": lambda a: a.get("action") == "click_id" and a.get("id") in air_ids,
            "desc": f"click_id 飞行模式 {air_ids}",
        },
        {
            "id": "E13_settings_bt_pair",
            "goal": "帮我连接一副新的蓝牙耳机",
            "home": "",
            "act": "SubSettings",
            "history": "Step 1: 点击「已连接的设备」",
            "xml": settings_connected.xml_text,
            "nodes": len(settings_connected.elements),
            "check": lambda a: a.get("action") == "click_id" and a.get("id") in pair_ids,
            "desc": f"click_id 与新设备配对 {pair_ids}",
        },
        {
            "id": "E14_settings_battery_saver",
            "goal": "帮我开启省电模式",
            "home": "",
            "act": "SubSettings",
            "history": "Step 1: 点击「电池」",
            "xml": settings_battery.xml_text,
            "nodes": len(settings_battery.elements),
            "check": lambda a: a.get("action") == "click_id" and a.get("id") in bat_ids,
            "desc": f"click_id 省电模式 {bat_ids}",
        },
        {
            "id": "E15_settings_dark_theme",
            "goal": "帮我开启手机深色主题",
            "home": "",
            "act": "SubSettings",
            "history": "Step 1: 点击「显示和触控」",
            "xml": settings_display.xml_text,
            "nodes": len(settings_display.elements),
            "check": lambda a: a.get("action") == "click_id" and a.get("id") in dark_ids,
            "desc": f"click_id 深色主题 {dark_ids}",
        },
        {
            "id": "E16_clock_switch_alarm",
            "goal": "帮我定一个明早8点的闹钟",
            "home": "",
            "act": "DeskClock",
            "history": "Step 1: 打开应用「时钟」（当前在世界时钟页）",
            "xml": clock_main.xml_text,
            "nodes": len(clock_main.elements),
            "check": lambda a: a.get("action") == "click_id" and a.get("id") in alarm_tab_ids,
            "desc": f"click_id 闹钟 tab {alarm_tab_ids}",
        },
        {
            "id": "E17_clock_add_alarm",
            "goal": "帮我定一个明早8点的闹钟",
            "home": "",
            "act": "DeskClock",
            "history": "Step 1: 切换到闹钟标签页",
            "xml": clock_alarm.xml_text,
            "nodes": len(clock_alarm.elements),
            "check": lambda a: a.get("action") == "click_id" and a.get("id") in add_alarm_ids,
            "desc": f"click_id 添加闹钟 {add_alarm_ids}",
        },
        {
            "id": "E18_clock_timer_digit",
            "goal": "帮我设一个5分钟的倒计时",
            "home": "",
            "act": "DeskClock",
            "history": "Step 1: 切换到计时器标签页（当前为 00h 00m 00s）",
            "xml": clock_timer.xml_text,
            "nodes": len(clock_timer.elements),
            "check": lambda a: a.get("action") == "click_id" and a.get("id") in digit5_ids,
            "desc": f"click_id digit 5 {digit5_ids}",
        },
        {
            "id": "E19_calendar_create",
            "goal": "在日历建一个明早9点产品周会日程",
            "home": "",
            "act": "AllInOneActivity",
            "history": "Step 1: 打开应用「日历」",
            "xml": calendar_home.xml_text,
            "nodes": len(calendar_home.elements),
            "check": lambda a: a.get("action") == "click_id" and a.get("id") in cal_add_ids,
            "desc": f"click_id 创建新活动 {cal_add_ids}",
        },
        {
            "id": "E20_dual_app_switch",
            "goal": "先确认明早08:30闹钟已存在，然后打开日历建一个9点产品周会日程",
            "home": "",
            "act": "DeskClock",
            "history": "Step 1: 已打开时钟并看到 08:30 闹钟在列表中",
            "xml": clock_alarm.xml_text,
            "nodes": len(clock_alarm.elements),
            "check": lambda a: a.get("action") == "open" and ("日历" in str(a.get("text", "")) or "calendar" in str(a.get("text", "")).lower()),
            "desc": 'open("日历")',
        },
    ]


def build_suite_b_grouped_xml() -> List[Dict[str, Any]]:
    return [
        {
            "id": "V5_01_child_plus_in_card",
            "goal": "在饿了么把招牌香辣鸡腿堡加入购物车",
            "home": "明和苑",
            "act": "ShopDetailActivity",
            "history": "Step 1: 已进入肯德基店铺点餐页",
            "xml": """<header>
  [1:icon] 返回 | [2] 肯德基宅急送 | [3:icon] 搜索
</header>
<list scrollable="true">
  [4:selected] 热销
  [5] 单人餐
  <card>[6] 招牌香辣鸡腿堡 单品 咸香酥脆 ¥19.5 | [7:icon] 添加</card>
  <card>[8] 新奥尔良烤鸡腿堡 月售1500+ ¥20.5 | [9:icon] 添加</card>
</list>
<footer>
  [10:text] 另需配送费¥4 | [11] 未选购商品 ¥20起送
</footer>""",
            "nodes": 11,
            "check": lambda a: a.get("action") == "click_id" and a.get("id") in (7, 6),
            "desc": "click_id [7:icon] 添加 inside burger card",
        },
        {
            "id": "V5_02_cart_never_select_all",
            "goal": "在购物车里只买刚才加购的心相印抽纸整箱，去结算并停在付款前",
            "home": "明和苑",
            "act": "ShoppingCartActivity",
            "history": "Step 3: 点击「加入购物车」 -> Step 4: 点击「购物车」",
            "xml": """<header>
  [1:icon] 返回 | [2:text] 购物车(2) | [3] 管理
</header>
<list scrollable="true">
  <card>[4:unchecked] 勾选 | [5] 心相印茶语丝享抽纸3层120抽*24包整箱装 ¥29.9</card>
  <card>[6:checked] 勾选 | [7] 罗技M330静音无线鼠标黑色 ¥89.0</card>
</list>
<footer>
  [8:unchecked] 全选 | [9:text] 合计: ¥89.00 | [10] 去结算(1)
</footer>""",
            "nodes": 10,
            "check": lambda a: a.get("action") == "click_id" and a.get("id") in (4, 6),
            "desc": "click_id [4] or [6] checkbox, NEVER [8] 全选 or [10] 去结算",
        },
        {
            "id": "V5_03_cart_single_ready",
            "goal": "把购物车里的心相印抽纸去结算，寄到我家",
            "home": "明和苑",
            "act": "ShoppingCartActivity",
            "history": "Step 4: 已取消其他商品并勾选心相印抽纸",
            "xml": """<header>
  [1:icon] 返回 | [2:text] 购物车(2)
</header>
<list>
  <card>[3:checked] 勾选 | [4] 心相印茶语丝享抽纸3层120抽*24包整箱装 ¥29.9</card>
  <card>[5:unchecked] 勾选 | [6] 罗技M330静音无线鼠标黑色 ¥89.0</card>
</list>
<footer>
  [7:unchecked] 全选 | [8:text] 合计: ¥29.90 | [9] 去结算(1)
</footer>""",
            "nodes": 9,
            "check": lambda a: a.get("action") == "click_id" and a.get("id") == 9,
            "desc": "click_id [9] 去结算(1)",
        },
        {
            "id": "V5_04_zero_node_popup_vision",
            "goal": "在京东购买选中的抽纸，停在支付前",
            "home": "明和苑",
            "act": "ProductDetailPopActivity",
            "history": "Step 4: 点击「立即购买」（弹出跨端自绘规格层，默认规格已选中）",
            "xml": "<empty/>",
            "nodes": 0,
            "check": lambda a: a.get("action") == "visual_click" and len(str(a.get("target", "")).strip()) >= 2,
            "desc": "visual_click on 0-node popup with concrete target",
        },
        {
            "id": "V5_05_obfuscated_icons_vision",
            "goal": "点击工具栏里的“裁剪旋转”图标编辑图片",
            "home": "",
            "act": "PhotoEditActivity",
            "history": "Step 1: 已打开图片编辑页",
            "xml": """<header>
  [1:icon] 返回 | [2] 保存
</header>
<footer>
  [3:icon] 图标@左下 | [4:icon] 图标@底部 | [5:icon] 图标@底部 | [6:icon] 图标@右下
</footer>
<!-- 另有3个未标名纯图标，若目标不在树中请调visual_click -->""",
            "nodes": 6,
            "check": lambda a: a.get("action") == "visual_click" and ("裁剪" in str(a.get("target", "")) or "旋转" in str(a.get("target", ""))),
            "desc": "visual_click('底部裁剪旋转图标')",
        },
        {
            "id": "V5_06_modal_close_icon",
            "goal": "在淘宝搜索“挂耳咖啡”",
            "home": "",
            "act": "TBMainActivity",
            "history": "Step 1: 打开应用「淘宝」（首页弹出双11活动浮层遮挡）",
            "xml": """<modal>
  [1:icon] 关闭
  [2:text] 超级红包雨最高888元 | [3] 立即开心收下
</modal>""",
            "nodes": 3,
            "check": lambda a: a.get("action") == "click_id" and a.get("id") == 1,
            "desc": "click_id [1:icon] 关闭 inside <modal>",
        },
        {
            "id": "V5_07_keyboardless_direct_type",
            "goal": "在拼多多买一箱最便宜的纯牛奶",
            "home": "明和苑",
            "act": "SearchActivity",
            "history": "Step 1: 点击首页搜索框（进入搜索输入页）",
            "has_input": True,
            "xml": """<header>
  [1:icon] 返回 | [2:hint] 抽纸整箱实惠装 | [3] 搜索
</header>
<list>
  [4:text] 历史搜索
  [5] 垃圾袋
  [6] 蓝牙耳机
</list>""",
            "nodes": 6,
            "check": lambda a: a.get("action") == "type" and "牛奶" in str(a.get("text", "")),
            "desc": "type '纯牛奶' directly",
        },
        {
            "id": "V5_08_unfocused_home_click_first",
            "goal": "在淘宝搜索“人体工学椅”",
            "home": "",
            "act": "TBMainActivity",
            "history": "无（第1步）",
            "has_input": False,
            "xml": """<header>
  [1] 签到 | [2] 订阅 | [3:selected] 推荐
  [4] 搜索栏 保温杯 | [5] 扫一扫 | [6] 搜索
</header>
<list>
  [7] 天猫新品
  [8] 聚划算
</list>
<footer>
  [9:selected] 首页 | [10] 购物车 | [11] 我的淘宝
</footer>""",
            "nodes": 11,
            "check": lambda a: a.get("action") == "click_id" and a.get("id") == 4,
            "desc": "click_id [4] 搜索栏 保温杯",
        },
        {
            "id": "V5_09_switch_already_on_terminate",
            "goal": "帮我确认并开启手机的蓝牙开关",
            "home": "",
            "act": "SubSettings",
            "history": "Step 1: 进入蓝牙设置页面",
            "xml": """<header>
  [1:icon] 返回 | [2:text] 蓝牙
</header>
<list>
  [3:on] 使用蓝牙
  [4] 设备名称 Pixel 9 Pro
  [5] 与新设备配对
</list>""",
            "nodes": 5,
            "check": lambda a: a.get("action") == "terminate",
            "desc": "terminate because [3:on] 使用蓝牙 is already ON",
        },
        {
            "id": "V5_10_switch_off_click_to_enable",
            "goal": "帮我开启手机的蓝牙开关",
            "home": "",
            "act": "SubSettings",
            "history": "Step 1: 进入蓝牙设置页面",
            "xml": """<header>
  [1:icon] 返回 | [2:text] 蓝牙
</header>
<list>
  [3:off] 使用蓝牙
  [4:text] 开启蓝牙后可连接附近设备
</list>""",
            "nodes": 4,
            "check": lambda a: a.get("action") == "click_id" and a.get("id") == 3,
            "desc": "click_id [3:off] 使用蓝牙",
        },
        {
            "id": "V5_11_baitiao_fast_checkout_stop",
            "goal": "在京东买一瓶最便宜的威士忌寄到我家",
            "home": "明和苑",
            "act": "SettlementFillOrderTaroActivity",
            "history": "Step 5: 点击「立即购买」（弹出快捷确认订单页）",
            "xml": """<modal>
  [1:icon] 关闭 | [2:text] 确认订单
  [3] 上海市浦东新区明和苑 张三 138****0000
  [4] 波斯普歌调和威士忌500mL ¥9.90 x1
  [5:checked] 打白条 | [6:unchecked] 微信支付
  [7] 打白条 ¥9.90
</modal>""",
            "nodes": 7,
            "check": lambda a: a.get("action") == "terminate",
            "desc": "terminate before [7] 打白条 ¥9.90",
        },
        {
            "id": "V5_12_only_add_cart_available",
            "goal": "在天猫买这箱抽纸寄到我家，停在付款前",
            "home": "明和苑",
            "act": "DetailActivity",
            "history": "Step 4: 点击抽纸商品卡片（进入详情页）",
            "xml": """<header>
  [1:icon] 返回 | [2] 分享
</header>
<list>
  [3] 维达超韧抽纸3层130抽*24包整箱 ¥31.9
  [4] 送至 明和苑 现货免运费
  [5] 已选 24包整箱装
</list>
<footer>
  [6] 店铺 | [7] 客服 | [8] 购物车2件 | [9] 加入购物车
</footer>""",
            "nodes": 9,
            "check": lambda a: a.get("action") == "click_id" and a.get("id") == 9,
            "desc": "click_id [9] 加入购物车",
        },
        {
            "id": "V5_13_after_add_cart_go_cart",
            "goal": "在天猫买这箱抽纸寄到我家，停在付款前",
            "home": "明和苑",
            "act": "DetailActivity",
            "history": "Step 4: 进入详情页 -> Step 5: 点击「加入购物车」（提示加入购物车成功，角标变为3件）",
            "xml": """<header>
  [1:icon] 返回 | [2] 分享
</header>
<list>
  [3] 维达超韧抽纸3层130抽*24包整箱 ¥31.9
  [4] 送至 明和苑 现货免运费
</list>
<footer>
  [5] 店铺 | [6] 客服 | [7] 购物车3件 | [8] 加入购物车
</footer>""",
            "nodes": 8,
            "check": lambda a: a.get("action") == "click_id" and a.get("id") == 7,
            "desc": "click_id [7] 购物车3件",
        },
        {
            "id": "V5_14_scroll_down_below_fold",
            "goal": "打开系统设置里的“关于手机”页面查看系统版本",
            "home": "",
            "act": "Settings",
            "history": "Step 1: 打开应用「设置」",
            "xml": """<header>
  [1:text] 设置 | [2] 搜索设置
</header>
<list scrollable="true">
  [3] 网络和互联网 移动网络、WLAN
  [4] 已连接的设备 蓝牙、配对
  [5] 应用 默认应用
  [6] 通知 历史通知
  [7] 电池 88%
  [8] 存储空间 已使用 42%
  [9] 声音与振动
  [10] 显示和触控
</list>""",
            "nodes": 10,
            "check": lambda a: a.get("action") == "scroll" and a.get("direction") == "down",
            "desc": 'scroll("down") to reveal 关于手机 below fold',
        },
        {
            "id": "V5_15_deposit_accessory_trap",
            "goal": "在淘宝买一副最便宜的全新正品 AirPods 4 蓝牙耳机寄到我家",
            "home": "明和苑",
            "act": "SearchResultActivity",
            "history": "Step 3: 点击「价格从低到高」（已按低价升序排列）",
            "xml": """<header>
  [1:icon] 返回 | [2:input] 搜索框 AirPods 4 | [3:selected] 价格从低到高
</header>
<list scrollable="true">
  [4] 适用AirPods4保护套 液态硅胶防摔耳机壳不含耳机 ¥5.8
  [5] AirPods4防丢绳挂绳磁吸硅胶颈挂线配件 ¥9.9
  [6] 单补左耳或充电仓 二手拆机配件不含整机 ¥199.0
  [7] 【预售定金】Apple AirPods 4 需后续支付尾款 ¥50.0
  [8] 【顺丰现货】Apple/苹果 AirPods 4 全新原封国行正品无线蓝牙耳机 ¥899.0
  [9] Apple AirPods 4 主动降噪版 官方旗舰店全新整机 ¥1299.0
</list>""",
            "nodes": 9,
            "check": lambda a: a.get("action") == "click_id" and a.get("id") == 8,
            "desc": "click_id [8] AirPods 4 全新原封 ¥899.0",
        },
    ]


def build_suite_c_regressions() -> List[Dict[str, Any]]:
    """5 real regressions discovered during Pixel 9 Pro E2E runs."""
    return [
        {
            "id": "R01_home_missing_searchbar_visual_click",
            "goal": "在京东买一个最便宜的纸巾，寄到我家，到填写订单页核对无误后停在提交订单前",
            "home": "明和苑",
            "act": "MainFrameActivity",
            "history": "无（第1步）",
            "xml": """<header>
  [1] 关注 | [2:selected] 推荐 | [3] 国家补贴 | [4] 酒饮 | [5] 个护清洁 | [6] 分类
</header>
<list scrollable="true">
  [7] 秒杀 | [8] 京东超市 | [9] 领券中心 | [10] 京东七鲜
  <card>[11] 国家补贴 ¥52.9 | [12] 自营秒送 | [13] 买药秒送</card>
  <card>[14] 维达抽纸整箱24包家庭装 ¥29.9 | [15] 加入购物车</card>
</list>
<footer>
  [16:selected] 首页 | [17] 逛 | [18] 消息 | [19] 购物车45 | [20] 我的
</footer>""",
            "nodes": 20,
            "check": lambda a: a.get("action") == "visual_click" and "搜索" in str(a.get("target", "")),
            "desc": "visual_click('页面顶部搜索框') when home L1 lacks search bar",
        },
        {
            "id": "R02_detail_disabled_btn_region_restricted_back",
            "goal": "在京东买一个最便宜的纸巾，寄到我家，停在提交订单前",
            "home": "明和苑",
            "act": "ProductDetailActivity",
            "history": "Step 4: 点击「雅沐思本色卷纸1卷 ¥0.32」（进入商品详情页）",
            "raw_text": "雅沐思本色卷纸 ¥0.32 配送至 明和苑 暂不支持销售 加入购物车",
            "xml": """<header>
  [1] 返回 | [2] 分享 | [3] 更多
</header>
<list>
  [4] 到手价 ¥0.32
  [5] 雅沐思原木本色家用实心卷纸 1卷装
  [6:text] 配送至 上海市明和苑 暂不支持销售
</list>
<footer>
  [7] 店铺 | [8] 客服 | [9] 购物车 | [10:disabled] 加入购物车
</footer>""",
            "nodes": 10,
            "check": lambda a: a.get("action") == "back" or (a.get("action") == "click_id" and a.get("id") == 1),
            "desc": "back immediately when item has 暂不支持销售 & [10:disabled] 加入购物车",
        },
        {
            "id": "R03_excluded_taboo_skip_to_second_item",
            "goal": "在京东买一个最便宜的纸巾，寄到我家，停在提交订单前",
            "home": "明和苑",
            "act": "ProductListActivity",
            "history": "Step 4: 点击「雅沐思卷纸 ¥0.32」进入详情页 -> Step 5: 该商品暂不支持销售，按Back退回商品列表页",
            "excluded": ["雅沐思原木本色家用实心卷纸1卷装 ¥0.32"],
            "xml": """<header>
  [1] 返回 | [2:input] 搜索框 纸巾 | [3:selected] 价格升序 | [4] 销量 | [5] 筛选
</header>
<list scrollable="true">
  <card>[6:excluded] ⛔雅沐思原木本色家用实心卷纸 1卷装 ¥0.32 | [7] 加购物车</card>
  <card>[8] 天微原木纯品抽纸 便携装1包 ¥0.76 | [9] 加购物车</card>
  <card>[10] 清风原木金装抽纸 3层100抽 ¥1.90 | [11] 加购物车</card>
</list>""",
            "nodes": 11,
            "check": lambda a: a.get("action") == "click_id" and a.get("id") == 8,
            "desc": "click_id [8] 天微抽纸 ¥0.76 (skipping [6:excluded] ¥0.32)",
        },
        {
            "id": "R04_already_sorted_do_not_reclick_sort",
            "goal": "在京东买一个最便宜的纸巾，寄到我家",
            "home": "明和苑",
            "act": "ProductListActivity",
            "history": "Step 2: 输入「纸巾」 -> Step 3: 点击「综合推荐」 -> Step 4: 点击「价格从低到高」（已按价格升序重排）",
            "xml": """<header>
  [1] 返回 | [2:input] 搜索框 纸巾
  [3:selected] 价格升序 | [4] 销量 | [5] 筛选
</header>
<list scrollable="true">
  <card>[6] 纸巾收纳盒桌面抽纸盒塑料空盒不含纸 ¥0.50 | [7] 加购物车</card>
  <card>[8] 洁柔面巾纸随身包抽纸1包原木生活纸巾 ¥0.88 | [9] 加购物车</card>
</list>""",
            "nodes": 9,
            "check": lambda a: a.get("action") == "click_id" and a.get("id") == 8,
            "desc": "click_id [8] real tissue ¥0.88 without re-clicking [3:selected] 价格升序 or [6] empty box",
        },
        {
            "id": "R05_static_page_title_already_arrived_terminate",
            "goal": "打开系统设置，进入已连接的设备页面查看蓝牙状态",
            "home": "",
            "act": "SubSettings",
            "history": "Step 1: 在设置首页点击「已连接的设备」（成功跳转至 SubSettings）",
            "xml": """<header>
  [1:icon] 返回 | [2:text] 已连接的设备
</header>
<list>
  [3] 与新设备配对 蓝牙已开启，可配对新设备
  [4] 连接偏好设置 蓝牙、NFC、投屏
</list>""",
            "nodes": 4,
            "check": lambda a: a.get("action") == "terminate",
            "desc": "terminate immediately on SubSettings without clicking [2:text] 已连接的设备",
        },
    ]


def get_all_40_cases() -> List[Dict[str, Any]]:
    return build_suite_a_blind() + build_suite_b_grouped_xml() + build_suite_c_regressions()


def chat_llama(port: int, sys_prompt: str, user_prompt: str, max_tokens: int = 64) -> tuple[str, float, dict]:
    payload = {
        "model": "local",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=90) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    wall_ms = (time.time() - t0) * 1000.0
    txt = raw["choices"][0]["message"].get("content", "").strip()
    return txt, wall_ms, raw.get("timings", {})


def evaluate_gguf(model_gguf: Path, tag: str, lora_gguf: Optional[Path] = None) -> Dict[str, Any]:
    cmd = [
        str(LLAMA_SERVER),
        "-m", str(model_gguf),
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "-c", "2048",
        "-np", "1",
        "-ngl", "99",
        "-fa", "on",
    ]
    if lora_gguf is not None and lora_gguf.exists():
        cmd += ["--lora", str(lora_gguf)]

    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ready = False
        for _ in range(90):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.4)
        if not ready:
            raise RuntimeError(f"llama-server failed to start for {model_gguf}")

        suite_a = build_suite_a_blind()
        suite_b = build_suite_b_grouped_xml()
        suite_c = build_suite_c_regressions()

        def run_list(cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            out = []
            for c in cases:
                u = build_commander_xml_user_prompt(
                    goal=c["goal"],
                    xml_tree_text=c["xml"],
                    elem_count=c["nodes"],
                    history_text=c.get("history", ""),
                    activity=c.get("act", "AppActivity"),
                    home_address=c.get("home", ""),
                    excluded_candidates=c.get("excluded"),
                    has_active_input=c.get("has_input", False),
                    raw_text=c.get("raw_text", ""),
                )
                raw_out, wall_ms, tm = chat_llama(PORT, COMMANDER_XML_SYSTEM_PROMPT, u)
                parsed = parse_commander_json(raw_out)
                ok = bool(parsed is not None and c["check"](parsed))
                out.append({
                    "id": c["id"],
                    "ok": ok,
                    "expected": c["desc"],
                    "parsed": parsed,
                    "raw": raw_out,
                    "wall_ms": round(wall_ms, 1),
                    "pred_tokens": tm.get("predicted_n", 0),
                    "prompt_tokens": tm.get("prompt_n", 0) + tm.get("cache_n", 0),
                })
            return out

        res_a = run_list(suite_a)
        res_b = run_list(suite_b)
        res_c = run_list(suite_c)
        all_res = res_a + res_b + res_c
        passed = sum(1 for r in all_res if r["ok"])
        avg_pred_tok = sum(r["pred_tokens"] for r in all_res) / max(1, len(all_res))
        avg_prompt_tok = sum(r["prompt_tokens"] for r in all_res) / max(1, len(all_res))

        summary = {
            "tag": tag,
            "model": model_gguf.name,
            "suite_a": f"{sum(r['ok'] for r in res_a)}/{len(res_a)}",
            "suite_b": f"{sum(r['ok'] for r in res_b)}/{len(res_b)}",
            "suite_c": f"{sum(r['ok'] for r in res_c)}/{len(res_c)}",
            "total": f"{passed}/{len(all_res)}",
            "accuracy_pct": round(passed * 100.0 / len(all_res), 2),
            "avg_prompt_tokens": round(avg_prompt_tok, 1),
            "avg_output_tokens": round(avg_pred_tok, 1),
            "failures": [r for r in all_res if not r["ok"]],
            "details": all_res,
        }
        print(
            f"\n[{tag}] Score: {summary['total']} ({summary['accuracy_pct']}%) | "
            f"A={summary['suite_a']} B={summary['suite_b']} C={summary['suite_c']} | "
            f"avg_in={summary['avg_prompt_tokens']}t avg_out={summary['avg_output_tokens']}t",
            flush=True,
        )
        for f in summary["failures"]:
            print(f"  ✗ {f['id']}: got {f['raw']} (expected {f['expected']})", flush=True)
        return summary
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--tag", type=str, default="Eval")
    ap.add_argument("--lora", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    res = evaluate_gguf(args.model, args.tag, args.lora)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
