"""从完整交互历史构造本次请求的上下文。"""

from dataclasses import dataclass, field
from pathlib import Path


STRATEGIES = ("full", "window_2", "obs_compress")

# 读到的卡片信息
@dataclass
class Observation:
    card_id: str    # 编号
    path: Path      # 路径
    image_url: str  # 可访问的 URL


# 模型一轮的交互信息
@dataclass
class Turn:
    assistant: dict                                                 # 模型的回复
    tool_results: list[dict] = field(default_factory=list)          # 模型调用工具的结果
    observations: list[Observation] = field(default_factory=list)   # 模型读到的卡片信息
    reminder: str | None = None                                     # 模型的提醒信息

# 根据策略决定哪些历史轮次对本次请求可见
def visible_turns(trace: list[Turn], strategy: str):
    if strategy not in STRATEGIES:
        raise ValueError(f"未知策略 {strategy!r}")
    cutoff = max(0, len(trace) - 2)                                     # 使用滑动窗口策略，窗口大小为 2
    start = cutoff if strategy == "window_2" else 0
    for index in range(start, len(trace)):
        show_images = ( strategy != "obs_compress" or index >= cutoff ) # 使用工具输出压缩，仅在最后两轮显示图片
        yield trace[index], show_images

# 构造本次请求的 messages 列表
def build_messages(system_prompt: str, user_question: str, trace: list[Turn], strategy: str) -> list[dict]:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_question},
    ]
    for turn, show_images in visible_turns(trace, strategy):                                            # 根据策略决定显示哪些历史轮次
        messages.append(turn.assistant)                                                                 # 模型的回复
        messages.extend(turn.tool_results)                                                              # 模型调用工具的结果
        for observation in turn.observations:                                                           # 模型读到的卡片信息
            card_id = observation.card_id
            if show_images:
                content = [
                    {"type": "text", "text": f"[卡片 {card_id} 截图]"},
                    {"type": "image_url", "image_url": {"url": observation.image_url}},
                ]
            else:
                content = f"[卡片 {card_id} 的原图已省略，如需核对请重新调用 read_card('{card_id}')]"       # 不显示图片
            messages.append({"role": "user", "content": content})
        if turn.reminder:
            messages.append({"role": "user", "content": turn.reminder})                                 # 模型的提醒信息
    return messages

# 构造本次请求的上下文摘要
def context_summary(trace: list[Turn], strategy: str, messages: list[dict]) -> dict:
    card_ids, image_ids = [], []
    for turn, show_images in visible_turns(trace, strategy):
        ids = [observation.card_id for observation in turn.observations]    # 记录本轮读到的卡片编号
        card_ids.extend(ids)
        if show_images:
            image_ids.extend(ids)
    return {
        "roles": [message["role"] for message in messages],
        "visible_card_ids": card_ids,
        "visible_image_ids": image_ids,
    }
