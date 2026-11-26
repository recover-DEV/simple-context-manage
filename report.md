# 多模态 Agent 上下文管理策略实验与 Harness 调研报告

> **当前进度**：已完成阶段 0（API 冒烟测试）、阶段 1A（8 题 / 31 张视觉卡片数据集生成）与阶段 1B（三种上下文管理策略、Agent Harness 实现与离线/联调验证）；阶段 2~3 的正式对照实验数据、轨迹剖析与主流 Harness 调研待后续步骤完成后继续填充。

---

## 1. 实验背景与研究问题

在多步工具调用的 Agent 运行过程中，历史交互（尤其是视觉截图、长工具输出）会随轮次不断累积，使每一步的输入上下文呈近似二次方增长。上下文过长不仅推高 Token 消耗与延迟，还可能引发注意力分散；而过于激进地裁剪历史，又可能导致早期关键证据丢失、触发模型反复回读或任务失败，甚至破坏前缀 KV Cache 命中率。

**核心研究问题**：  
在多步视觉查证 Agent 任务中，**完整历史（`full`）**、**滑动窗口（`window_2`）** 与 **早期视觉观测压缩（`obs_compress`）** 三种上下文管理策略，对任务完成率、累计 Token 消耗、模型调用次数以及 KV Cache 命中率分别有何影响？

---

## 2. 实验设计

### 2.1 视觉任务与 8 道分层用例（已完成）
通过 [src/generate_dataset.py](src/generate_dataset.py) 批量生成 `data/cases.json` 与 **31 张** `800×600` RGB PNG 校务活动通知卡片（全局编号唯一）。每张卡片包含统一版头、活动标题、卡片编号、版本标签（`初始版` / `变更版` / `最终版`）、4 行登记表格（2 个目标核查字段 +「预计参与人数」「资料附件」两项干扰字段）、统一备注栏，以及底部流转栏（`后续卡片编号` 或 `流转状态：已定稿`）。

8 道用例按**是否跨越 `window = 2` 阈值**以及**早期信息依赖结构**分为 3 组，且 `long_dep` 与 `long_end` 在长度、题材和字段类型上严格镜像配对：

| 分组 (`category`) | 题号 | 卡片数 | 信息依赖结构 | 对照目的 |
|---|---|---:|---|---|
| **短题 (`short`)** | `S1`, `S2` | 1, 2 | 历史轮次 $\le 2$，不触发裁剪 | **基线校验**：检验未触发窗口裁剪时三策略表现一致性 |
| **长题 · 首尾强依赖 (`long_dep`)** | `L_dep_1`~`L_dep_3` | 4, 5, 5 | `field_a` 取**第 1 张（初始版）**，`field_b` 取**最后 1 张（最终版）** | **代价面压力测试**：第 1 张图移出窗口/压缩后，检验失败率、CoT 复述留存与回读代价 |
| **长题 · 仅末尾依赖 (`long_end`)** | `L_end_1`~`L_end_3` | 4, 5, 5 | `field_a` 与 `field_b` 均取**最后 1 张（最终版）** | **收益面对照**：路径同样为 4~5 张但旧图已冗余，测算最大 Token 节省率 |

### 2.2 三种上下文管理策略与原子轮次封装（已完成）
在 [src/strategies.py](src/strategies.py) 与 [src/agent.py](src/agent.py) 中，程序始终维护完整交互轨迹 `trace: list[Turn]`，每次发起模型请求前统一通过 `build_messages(system_prompt, user_question, trace, strategy)` 构造本次可见上下文，做到**运行日志与模型可见内容完全解耦**：

- **原子轮次封装（`Turn`）**：每轮交互由 `assistant`（含 `tool_calls`）+ 对应的 `tool`（纯文本返回结果）+ `user`（对应每张已读卡片的多模态 `image_url` 附件，或无工具调用时的 `reminder`）组成。裁剪或压缩始终以 `Turn` 为边界，严格保证 `assistant(tool_calls)` 与 `tool(tool_call_id)` 成对出现。
- **日志轻量化与防错校验**：JSONL 轨迹日志仅记录 `card_id`、`image_path`、`visible_card_ids`、`visible_image_ids` 与 `roles`，不落盘 Base64 图像字节；通过预扫描 `cards_dir` 建表防路径穿越，校验工具调用 ID 唯一性与 JSON 参数结构，并对提交的 `field_a`、`field_b` 执行精确匹配判分。
- **三种策略定义**（窗口大小固定为 `2` 轮，`cutoff = max(0, len(trace) - 2)`）：
  1. **`full`（基线）**：保留全部历史 `Turn` 及全部原始图片。
  2. **`window_2`（滑动窗口）**：固定保留 `system` + `初始问题` + 最近 `2` 个完整 `Turn`，移除更早轮次。
  3. **`obs_compress`（早期视觉观测压缩）**：保留全部 `Turn` 的 `assistant` 文本/工具调用与 `tool` 返回记录，仅将 `index < cutoff` 轮次中的图片替换为占位文本：`[卡片 {card_id} 的原图已省略，如需核对请重新调用 read_card('{card_id}')]`。

### 2.3 控制变量与运行配置

| 配置项 | 设定值 | 说明 |
|---|---|---|
| 模型 ID | `deepseek-flash` | DeepSeek 官方原生多模态 Flash 模型 |
| 服务端指纹 (`system_fingerprint`) | `bc19ba97cbe016479903222bb1578db6` | 2026-11-26 冒烟测试与联调实测记录 |
| API 端点 | `https://api.deepseek.com` | OpenAI Python SDK 兼容协议 |
| `temperature` | `0` | 尽量消除采样随机性 |
| `max_tokens` | `512` | 统一单步输出上限 |
| `thinking` 模式 | `{"type": "disabled"}` | 关闭深度思考，避免长 CoT 长度波动干扰对照 |
| `max_steps` | `12` | 正式实验统一最大调用步数 |
| 可用工具 | `read_card(card_id)`、`submit_answer(field_a, field_b)` | 静态工具 Schema，不随轮次变更 |
| 会话隔离 | 无隐式会话续接 | 每次运行显式构造完整 `messages` 列表 |

### 2.4 阶段 0：冒烟测试验证结果（已完成）

在正式构建数据集与 Agent 循环前，已编写并执行 [src/smoke_test.py](src/smoke_test.py)（通过 `uv run python src/smoke_test.py` 运行），用单次真实 API 请求完成了以下前置验证：

1. **测试方法**：
   - 使用 `Pillow` 动态生成一张 `440×160` RGB PNG 验证码图片（随机生成含前导零可能性的 6 位数字，本次测试生成 `983032`），以 `data:image/png;base64,...` 形式传入 `image_url`。
   - 同时声明工具 `submit_code(code: str)`（`tool_choice="auto"`），要求模型读取图片中的 6 位数字并直接调用该工具提交。
   - 校验工具调用名称、JSON 参数与随机验证码完全一致，并校验 `usage` 返回的全部四项 Token 计量字段均为非负整数。

2. **实测结果（2026-11-26）**：
   - **视觉识别 + 工具调用**：`[PASS]`。模型返回 `finish_reason="tool_calls"`，精准调用 `submit_code({"code": "983032"})`，且 `message.content` 为空字符串（说明 `thinking: disabled` 生效，无额外思考文本开销）。
   - **Token 与缓存用量实测**：`[PASS]`，全部目标字段完整返回：

| `usage` 字段 | 实测值（Tokens） | 说明 |
|---|---:|---|
| `prompt_tokens` | `490` | 单张 `440×160` PNG + 指令文本 + 单个工具 Schema 的输入总量 |
| `completion_tokens` | `38` | 单次 `submit_code` 工具调用输出消耗 |
| `total_tokens` | `528` | 本次单步总消耗 |
| `prompt_cache_hit_tokens` | `128` | 自动前缀缓存命中量（与 `prompt_tokens_details.cached_tokens` 一致） |
| `prompt_cache_miss_tokens` | `362` | 未命中缓存的输入量（含动态生成的验证码图片部分） |

3. **对后续实验设计的关键验证结论**：
   - **视觉 Token 占比显著**：仅一张 `440×160` 的纯数字小图 + 极短提示词就消耗了 `490` 输入 Tokens；正式实验采用多张 `800×600` 图文通知卡片时，完整历史与裁剪策略的 Token 差异将具有很高的信噪比。
   - **KV Cache 指标可直接实测**：`deepseek-flash` 原生返回 `prompt_cache_hit_tokens` 和 `prompt_cache_miss_tokens`，且实测中即使更换了随机图片，公共工具定义前缀仍自动命中了 `128` Tokens 缓存。后续正式实验将直接记录并对比三种策略的缓存命中率，量化“滑动窗口/压缩省下的总 Token”与“前缀变动导致的缓存失效”之间的工程权衡。

### 2.5 阶段 1B：Harness 离线单测与联调验证（已完成）

1. **离线单元测试（[tests/test_agent.py](tests/test_agent.py)）**：
   通过 `uv run python -m unittest discover -s tests -v` 执行 6 项离线 Mock 测试，全部通过（`6/6 OK`）：
   - 验证第 4 步（已完成 3 轮读卡后）三种策略发给 SDK 的实际 `messages` 列表：前 3 步三策略完全一致；第 4 步 `full` 保留全部 3 张图，`window_2` 仅保留后 2 轮且工具调用与结果严格成对，`obs_compress` 保留第 1 轮文本骨架但将 `K37` 原图替换为占位提示。
   - 验证单步并行读卡与回读计数（`tool_reads`、`reread_count`）、答错/非法编号/超步/API 报错等失败路径、缺失 `usage` 时累计值置 `None`（不污染统计）、重复工具 ID 异常保留已消耗 `usage`、最后一步恰好提交答案正常判为成功，以及轨迹文件不含 Base64 字符串。

2. **在线联调观察（试跑，不计入正式统计）**：
   - **`L_dep_1`（`full` 策略，4 张图）**：5 次模型调用全部准确完成（`submitted_correct`），总耗时 `5.0s`。逐轮 `prompt_tokens` 呈现稳定的线性单步增长（`473 → 862 → 1272 → 1675 → 2078`，每新增一张 `800×600` PNG 卡片及对应交互约增加 **~400 输入 Tokens**），累计输入 `6360` Tokens、输出 `342` Tokens、总计 `6702` Tokens，累计前缀缓存命中率达 **`68.43%`**（`4352 / 6360`）。
   - **值得关注的早期现象**：① 模型在 `L_dep_1` 第 2 步的 `assistant_text` 中主动写出了 `"K37 是第 1 版（初始版），教室为「创新楼214」"`，这意味着 `obs_compress` 在压缩旧图后仍可能借助模型自身的推理笔记保留早期事实，而 `window_2` 会一并丢弃该段笔记；② 在 `S1` 短题联调中，即便固定 `temperature=0`，`S1_window_2` 仍在第 2 步误猜不存在的卡片 `A18`（多耗 1 步），`S1_obs_compress` 切换为英文回复——提示在阶段 2A 正式锁定配置前，有必要通过 System Prompt 明确「中文回复」与「见『已定稿』即停止猜测后续编号」。

---

## 3. 量化实验结果与可视化

> 待阶段 2 全量实验（`8 题 × 3 策略 = 24 次运行`）完成后填充。

### 3.1 分组汇总表（短题 / 长题·首尾依赖 / 长题·仅末尾依赖）
### 3.2 逐轮 Token 增长与 KV Cache 命中率分析

---

## 4. 典型轨迹深度剖析

> 待阶段 2 轨迹分析完成后填充。

### 4.1 首尾强依赖长题案例
### 4.2 仅末尾依赖长题案例

---

## 5. 主流 Harness 上下文管理机制调研

> 待阶段 3 调研完成后按统一 5 维框架填充。

- Claude Code
- OpenHands
- Manus
- SWE-agent

---

## 6. 综合结论与工程选型建议

> 待实验与调研完成后汇总撰写。

---

## 7. 实验局限与后续改进

> 待实验完成后总结补充。
