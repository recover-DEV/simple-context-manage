"""生成视觉实验的 8 道用例与 800×600 PNG 通知卡片。"""

import argparse
import json
import os
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@dataclass(frozen=True)
class Card:
    card_id: str
    field_a: str
    field_b: str


@dataclass(frozen=True)
class Case:
    case_id: str
    category: str
    title: str
    field_a_label: str
    field_b_label: str
    cards: tuple[Card, ...]


CASES = (
    Case(
        "S1", "short", "摄影社开放体验", "教室", "开始时间",
        (Card("A17", "艺文楼302", "14:20"),),
    ),
    Case(
        "S2", "short", "校园定向赛说明会", "签到地点", "签到时间",
        (
            Card("D64", "体育馆东门", "08:20"),
            Card("N28", "体育馆北门", "08:45"),
        ),
    ),
    Case(
        "L_dep_1", "long_dep", "机器人入门讲座", "教室", "开始时间",
        (
            Card("K37", "创新楼214", "09:10"),
            Card("C82", "机电楼105", "09:35"),
            Card("H56", "实验楼309", "10:05"),
            Card("Q19", "科教楼402", "10:40"),
        ),
    ),
    Case(
        "L_dep_2", "long_dep", "校园阅读周", "物料预算", "申请截止日期",
        (
            Card("B42", "2400 元", "2026-12-03"),
            Card("U75", "2750 元", "2026-12-05"),
            Card("F66", "3100 元", "2026-12-07"),
            Card("R31", "2950 元", "2026-12-09"),
            Card("M87", "3280 元", "2026-12-12"),
        ),
    ),
    Case(
        "L_dep_3", "long_dep", "志愿者培训", "活动负责人", "集合地点",
        (
            Card("V23", "陈雨桐", "图书馆南门"),
            Card("J68", "沈乐宁", "行政楼前厅"),
            Card("W16", "周以安", "学生活动中心西侧"),
            Card("E91", "林晓晴", "田径场北门"),
            Card("S53", "顾文清", "综合楼一层大厅"),
        ),
    ),
    Case(
        "L_end_1", "long_end", "传感器入门讲座", "教室", "开始时间",
        (
            Card("P43", "工程楼203", "13:10"),
            Card("G29", "实训楼115", "13:35"),
            Card("X74", "教学楼418", "14:05"),
            Card("L62", "科学楼206", "14:40"),
        ),
    ),
    Case(
        "L_end_2", "long_end", "校园写作周", "物料预算", "申请截止日期",
        (
            Card("T84", "2150 元", "2026-12-04"),
            Card("Z36", "2680 元", "2026-12-06"),
            Card("Y52", "2820 元", "2026-12-08"),
            Card("A69", "3150 元", "2026-12-10"),
            Card("I47", "3520 元", "2026-12-14"),
        ),
    ),
    Case(
        "L_end_3", "long_end", "志愿者实训", "活动负责人", "集合地点",
        (
            Card("C35", "梁可欣", "教学楼西门"),
            Card("N73", "宋嘉树", "报告厅外廊"),
            Card("F27", "苏明悦", "校园服务中心东门"),
            Card("Q58", "蒋亦然", "大学生活动广场"),
            Card("H93", "许之遥", "志愿服务站一层大厅"),
        ),
    ),
)


def case_config(case: Case) -> dict:
    first, final = case.cards[0], case.cards[-1]
    use_initial = case.category == "long_dep"
    field_a_version = "初始版" if use_initial else "最终版"
    return {
        "case_id": case.case_id,
        "category": case.category,
        "question": (
            f"核对「{case.title}」的通知。从卡片 {first.card_id} 开始，"
            "看到页面底部的后续卡片编号时按编号继续查阅，直到最终版。"
            f"用 submit_answer 提交两个字符串：field_a 填{field_a_version}的"
            f"{case.field_a_label}，field_b 填最终版的{case.field_b_label}。"
            "请按图片原文填写，保留空格、单位和格式。"
        ),
        "start_card_id": first.card_id,
        "expected_answer": {
            "field_a": first.field_a if use_initial else final.field_a,
            "field_b": final.field_b,
        },
    }


def find_font(override: Path | None) -> Path:
    windows_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidates = (override,) if override is not None else (
        windows_fonts / "msyh.ttc",
        windows_fonts / "Deng.ttf",
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("找不到中文字体，请用 --font 指定支持中文的字体文件。")


def render_card(case: Case, index: int, fonts: dict[int, ImageFont.FreeTypeFont]) -> Image.Image:
    card = case.cards[index]
    is_final = index == len(case.cards) - 1
    if is_final:
        version = "最终版"
        next_label, next_value = "流转状态", "已定稿"
    else:
        version = "初始版" if index == 0 else "变更版"
        next_label, next_value = "后续卡片编号", case.cards[index + 1].card_id

    image = Image.new("RGB", (800, 600), "#F0F4F8")
    draw = ImageDraw.Draw(image)
    ink = "#182D42"
    muted = "#43596F"

    draw.rectangle((0, 0, 799, 137), fill="#193752")
    draw.text((48, 28), "校务活动管理 · 通知中心", font=fonts[18], fill="#D5E5F3")
    draw.text((48, 94), case.title, font=fonts[36], fill="white", anchor="lm")
    draw.text((752, 94), f"卡片 {card.card_id}", font=fonts[24], fill="white", anchor="rm")

    draw.rounded_rectangle((48, 154, 752, 197), radius=8, fill="#DCE9F3")
    draw.text((68, 176), f"第 {index + 1} 版 · {version}", font=fonts[24], fill=ink, anchor="lm")

    rows = (
        (case.field_a_label, card.field_a),
        (case.field_b_label, card.field_b),
        ("预计参与人数", f"{28 + index * 3} 人"),
        ("资料附件", f"{2 + index % 3} 页"),
    )
    draw.rectangle((48, 218, 752, 254), fill="#DCE9F3")
    draw.text((68, 236), "登记项目", font=fonts[18], fill=muted, anchor="lm")
    draw.text((338, 236), "本版内容", font=fonts[18], fill=muted, anchor="lm")
    for row_index, (label, value) in enumerate(rows):
        top = 254 + row_index * 44
        background = "white" if row_index % 2 == 0 else "#F8FAFC"
        draw.rectangle((48, top, 752, top + 43), fill=background)
        draw.text((68, top + 22), label, font=fonts[24], fill=ink, anchor="lm")
        draw.text((338, top + 22), value, font=fonts[24], fill=ink, anchor="lm")

    draw.text((48, 461), "备注", font=fonts[18], fill=ink, anchor="lm")
    draw.text(
        (108, 461), "活动资料由工作组统一发放，请携带校园卡。",
        font=fonts[18], fill=muted, anchor="lm",
    )

    draw.rounded_rectangle((48, 504, 752, 563), radius=8, fill="#193752")
    draw.text((68, 534), next_label, font=fonts[24], fill="white", anchor="lm")
    draw.text((732, 534), next_value, font=fonts[24], fill="white", anchor="rm")
    return image


def stage_file(directory: Path, cleanup: ExitStack) -> Path:
    # 在目标目录内创建文件，让它继承该目录的 Windows 访问权限。
    path = directory / f".dataset-{uuid4().hex}.tmp"
    with path.open("xb"):
        cleanup.callback(path.unlink, missing_ok=True)
    return path


def generate_dataset(output_dir: Path, font_path: Path) -> int:
    cases = [case_config(case) for case in CASES]
    card_ids = [card.card_id for case in CASES for card in case.cards]
    if len(card_ids) != len(set(card_ids)):
        raise ValueError("每张卡片的编号必须全局唯一。")

    fonts = {size: ImageFont.truetype(str(font_path), size=size) for size in (18, 24, 36)}
    cards_dir = output_dir / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as cleanup:
        staged_cards = []
        for case in CASES:
            for index, card in enumerate(case.cards):
                image = render_card(case, index, fonts)
                staged_card = stage_file(cards_dir, cleanup)
                image.save(staged_card, format="PNG")
                staged_cards.append((staged_card, cards_dir / f"{card.card_id}.png"))

        manifest = stage_file(output_dir, cleanup)
        manifest.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        for staged_card, destination in staged_cards:
            staged_card.replace(destination)
        manifest.replace(output_dir / "cases.json")
    return len(card_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, help="支持中文的 TTF 或 TTC 字体文件")
    args = parser.parse_args()
    try:
        font_path = find_font(args.font)
        card_count = generate_dataset(DATA_DIR, font_path)
    except OSError as exc:
        parser.exit(1, f"生成失败：{exc}\n")
    print(f"已在 {DATA_DIR} 生成 {len(CASES)} 道用例和 {card_count} 张 PNG 卡片。")


if __name__ == "__main__":
    main()
