"""Generate the fixed Lv.15+ outpost production schedule pipeline.

The table is encoded as (material ordinal, consecutive count).  Every material
uses the two-hour card.  Keep this file as the readable source of truth; the
generated JSON is loaded by MaaFramework at runtime.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "resource" / "base" / "pipeline" / "daily" / "production_schedule.json"

# Left-to-right order from the supplied Lv.15 outpost table.
PRODUCTION = [
    ("农场", [(1, 2), (3, 1), (2, 1), (4, 2), (3, 1), (2, 1)]),
    ("牧场", [(1, 1), (2, 3), (3, 1), (4, 1), (5, 2)]),
    ("矿产物流公司", [(1, 1), (2, 2), (3, 2), (4, 1), (5, 2)]),
    ("宝石物流公司", [(1, 2), (2, 1), (3, 1), (4, 1), (2, 1), (3, 1), (4, 1)]),
]

PROCESSING = [
    ("素食加工厂", [(1, 2), (2, 1), (3, 2), (4, 2)]),
    ("肉食加工厂", [(1, 1), (2, 3), (3, 1), (4, 1), (5, 2)]),
    ("零件加工厂", [(1, 1), (2, 2), (3, 2), (4, 1), (5, 2)]),
    ("宝石打磨工坊", [(1, 2), (2, 1), (3, 1), (4, 1), (2, 1), (1, 1)]),
    ("餐厅", [(1, 2), (2, 1), (3, 2), (4, 1), (5, 2)]),
    ("甜品屋", [(1, 2), (2, 1), (3, 2), (4, 1), (5, 2)]),
    ("武器加工厂", [(1, 1), (2, 1), (3, 2), (4, 2), (5, 2)]),
    ("首饰定制店", [(1, 4), (2, 2), (3, 1), (4, 1)]),
]

ALL_BUILDINGS = PRODUCTION + PROCESSING
TOP_ITEM_Y = {1: 199, 2: 321, 3: 443}
BOTTOM_ITEM_Y = {4: 265, 5: 388}


def click(target: list[int], next_name: str | None = None, **extra: object) -> dict:
    node: dict = {
        "action": {"type": "Click", "param": {"target": [*target, 1, 1]}},
        **extra,
    }
    if next_name:
        node["next"] = [next_name]
    return node


def swipe(begin: list[int], end: list[int], next_name: str, repeat: int = 1) -> dict:
    node = {
        "action": {
            "type": "Swipe",
            "param": {
                "begin": begin,
                "end": [end],
                "end_hold": [200],
                "duration": [500],
            },
        },
        "post_delay": 400,
        "next": [next_name],
    }
    if repeat > 1:
        node["repeat"] = repeat
        node["repeat_delay"] = 250
    return node


def add_building(nodes: OrderedDict, name: str, plan: list[tuple[int, int]], after: str) -> None:
    prefix = f"据点排产_{name}"
    first = f"{prefix}_进入编辑"
    nodes[f"{prefix}_进入"] = {
        "recognition": {
            "type": "OCR",
            "param": {"roi": [273, 178, 206, 427], "expected": [name]},
        },
        "action": {
            "type": "Click",
            "param": {"target_offset": [776, 11, -70, 6]},
        },
        "post_delay": 900,
        "next": [first],
    }
    clear = f"{prefix}_清空未完成"
    nodes[first] = click([400, 560], clear, post_delay=300)

    reset = f"{prefix}_材料归顶"
    nodes[clear] = {"next": [f"[JumpBack]{prefix}_取消一个", reset]}
    nodes[f"{prefix}_取消一个"] = {
        "max_hit": 8,
        "recognition": {
            "type": "TemplateMatch",
            "param": {
                "roi": [175, 500, 490, 55],
                "template": ["据点排产取消.png"],
                "threshold": 0.75,
            },
        },
        "action": {"type": "Click"},
        "post_delay": 250,
        "next": ["据点排产_确认撤回"],
    }

    step_names: list[str] = []
    current_view = "top"
    for index, (item, count) in enumerate(plan, 1):
        wanted_view = "top" if item <= 3 else "bottom"
        if wanted_view != current_view:
            step_names.append(f"{prefix}_第{index}组_翻到{wanted_view}")
            current_view = wanted_view
        step_names.extend([f"{prefix}_第{index}组_选材料{item}", f"{prefix}_第{index}组_制作"])
    finish = f"{prefix}_返回列表"
    step_names.append(finish)

    nodes[reset] = swipe([1000, 200], [1000, 500], step_names[0], repeat=2)
    cursor = 0
    current_view = "top"
    for index, (item, count) in enumerate(plan, 1):
        wanted_view = "top" if item <= 3 else "bottom"
        if wanted_view != current_view:
            scroll_name = step_names[cursor]
            cursor += 1
            if wanted_view == "bottom":
                nodes[scroll_name] = swipe([1000, 430], [1000, 200], step_names[cursor])
            else:
                nodes[scroll_name] = swipe([1000, 200], [1000, 500], step_names[cursor], repeat=2)
            current_view = wanted_view

        select_name = step_names[cursor]
        make_name = step_names[cursor + 1]
        cursor += 2
        y = TOP_ITEM_Y[item] if item <= 3 else BOTTOM_ITEM_Y[item]
        nodes[select_name] = click([1133, y], make_name, post_delay=200)
        make = click([1010, 620], step_names[cursor], post_delay=250)
        if count > 1:
            make["repeat"] = count
            make["repeat_delay"] = 550
        nodes[make_name] = make

    nodes[finish] = click([53, 40], after, post_delay=900)


def build() -> OrderedDict:
    nodes: OrderedDict[str, dict] = OrderedDict()
    nodes["据点排产_收菜点确认"] = {
        "recognition": {
            "type": "OCR",
            "param": {"roi": [380, 570, 220, 80], "expected": ["确认"]},
        },
        "action": {"type": "Click"},
        "post_delay": 1200,
        "focus": {"Node.Action.Succeeded": "据点收菜：不再次生产，改为按表格重排"},
        "next": ["据点好感弹窗"],
    }
    nodes["据点排产_进入管理"] = {
        "max_hit": 1,
        "recognition": {
            "type": "TemplateMatch",
            "param": {"roi": [23, 561, 124, 119], "template": ["据点的花.png"]},
        },
        "action": {"type": "Click", "param": {"target": [80, 438, 1, 1]}},
        "post_delay": 1200,
        "next": ["据点排产_打开生产页"],
    }
    nodes["据点排产_打开生产页"] = click(
        [260, 140], "据点排产_生产列表归顶", post_delay=700
    )
    nodes["据点排产_生产列表归顶"] = swipe(
        [650, 200], [650, 560], "据点排产_农场_进入", repeat=2
    )

    for index, (name, plan) in enumerate(ALL_BUILDINGS):
        if index + 1 < len(PRODUCTION):
            after = f"据点排产_{PRODUCTION[index + 1][0]}_进入"
        elif index + 1 == len(PRODUCTION):
            after = "据点排产_切换加工页"
        elif index + 1 < len(PRODUCTION) + 4:
            after = f"据点排产_{ALL_BUILDINGS[index + 1][0]}_进入"
        elif index + 1 == len(PRODUCTION) + 4:
            after = "据点排产_加工列表到底"
        elif index + 1 < len(ALL_BUILDINGS):
            after = f"据点排产_{ALL_BUILDINGS[index + 1][0]}_进入"
        else:
            after = "据点排产_关闭管理"
        add_building(nodes, name, plan, after)

    nodes["据点排产_切换加工页"] = click(
        [460, 140], "据点排产_加工列表归顶", post_delay=700
    )
    nodes["据点排产_加工列表归顶"] = swipe(
        [650, 200], [650, 560], "据点排产_素食加工厂_进入", repeat=3
    )
    nodes["据点排产_加工列表到底"] = swipe(
        [650, 560], [650, 200], "据点排产_餐厅_进入", repeat=3
    )
    nodes["据点排产_关闭管理"] = click(
        [1115, 125], "据点排产_确认回到据点", post_delay=1200
    )
    nodes["据点排产_确认回到据点"] = {
        "recognition": {
            "type": "TemplateMatch",
            "param": {"roi": [23, 561, 124, 119], "template": ["据点的花.png"]},
        },
        "focus": "✅15级表格排产完成",
        "next": ["据点零件加速_进入加工入口", "据点收取完成"],
    }
    nodes["据点排产_确认撤回"] = {
        "recognition": {
            "type": "OCR",
            "param": {"roi": [790, 450, 220, 100], "expected": ["确定"]},
        },
        "action": {"type": "Click"},
        "post_delay": 700,
        "next": ["据点排产_关闭返还物品"],
    }
    nodes["据点排产_关闭返还物品"] = click([640, 600], post_delay=650)
    return nodes


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(build(), ensure_ascii=False, indent=4) + "\n", encoding="utf-8")
    print(f"generated {OUTPUT}")
