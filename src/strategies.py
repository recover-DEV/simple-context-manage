"""阶段 1B：上下文管理策略实现。

提供统一入口 build_messages(system_prompt, user_question, trace, strategy)，支持：
- full：完整历史（保留全部原子轮次及原始图片）
- window_2：滑动窗口（仅保留最近 2 个完整原子轮次）
- obs_compress：早期视觉观测压缩（保留全部推理与动作链，仅将 2 轮以前的图片替换为占位文本）
"""
