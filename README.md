# 多模态 Agent 上下文管理策略对照实验

本项目用于完成第三次课后作业（见 [任务.txt](任务.txt) 与 [上下文管理实验完成路线.md](上下文管理实验完成路线.md)），基于 `deepseek-flash` 原生视觉多模态能力，对照评估三种上下文管理策略对任务完成率、Token 消耗、模型调用次数及 KV Cache 命中率的影响，并附主流 Agent Harness 上下文管理调研（完整结论见 [report.md](report.md)）：

1. `full`：完整历史（基线）
2. `window_2`：滑动窗口（仅保留最近 2 轮完整交互）
3. `obs_compress`：早期视觉观测压缩（保留对话与动作链，将 2 轮以前的图片替换为占位文本）

## 目录结构

```text
w3/
├── 任务.txt                        # 作业原始要求
├── 上下文管理实验完成路线.md         # 针对 deepseek-flash 优化的完整执行路线
├── pyproject.toml                  # uv / Python 依赖配置
├── .env.example                    # API 环境变量模板（复制为 .env 使用）
├── README.md                       # 项目说明与复现运行指引
├── report.md                       # 最终实验分析与主流 Harness 调研报告
├── src/
│   ├── __init__.py
│   ├── generate_dataset.py         # 阶段 1A：批量生成 8 道用例与 31 张 PNG 视觉卡片
│   ├── strategies.py               # 阶段 1B：full / window_2 / obs_compress 消息构造
│   ├── agent.py                    # 阶段 1B：Agent 工具循环、精简日志与精确评分（支持 --max-steps）
│   ├── run_experiments.py          # 阶段 2B：批量执行 8 题 × 3 策略对照实验（支持续跑与补跑）
│   └── analyze.py                  # 阶段 2C：生成分组统计表与 2 张对比分析图
├── tests/
│   ├── test_agent.py               # Agent、三策略与精简日志离线单元测试（8 项）
│   └── test_experiments.py         # 批跑续跑、补跑与统计口径离线测试（4 项）
├── data/
│   ├── cases.json                  # 自动生成的 8 道分层用例与标准答案
│   └── cards/                      # 自动生成的 31 张 800×600 PNG 视觉卡片
└── results/
    ├── summary.csv                 # 24 次正式运行的逐条汇总表
    ├── group_summary.csv           # 按题型 × 策略分组统计表
    ├── traces/                     # 每次运行的精简逐轮 JSONL 轨迹日志
    └── figures/                    # 生成的对比分析图（strategy_comparison.png、step_tokens_L_dep_1.png）
```

## 环境搭建（使用 `uv`）

```powershell
# 1. 创建虚拟环境并安装 pyproject.toml 中的全部依赖
uv sync

# 2. 复制环境变量模板并填入你的 DeepSeek API Key
Copy-Item .env.example .env
```

如需手动分步创建虚拟环境：

```powershell
uv venv --python 3.12
uv pip install openai pillow python-dotenv pandas matplotlib
```

## 复现与运行步骤

```powershell
# 1. 生成 8 道分层用例与 31 张 800×600 PNG 视觉卡片
uv run python src/generate_dataset.py

# 2. 运行全部离线单元测试（共 12 项，不消耗 API 额度）
uv run python -m unittest discover -s tests -v

# 3. 单题运行（支持 --max-steps 指定步数上限，--compare-step 打印同一步三策略摘要）
uv run python src/agent.py --case L_dep_1 --strategy full --max-steps 12 --compare-step 4 --trace-dir results/traces/validation

# 4. 批量运行全部 8 题 × 3 策略 = 24 次正式对照实验（默认断点续跑，加 --retry-api-errors 仅补跑接口报错）
uv run python src/run_experiments.py

# 5. 根据 results/summary.csv 与轨迹重新生成分组统计表与两张可视化图
uv run python src/analyze.py
```

> 若希望在不覆盖当前正式结果的情况下重新复跑，可通过 `--results-dir results_repro` 指定新的输出目录：
> `uv run python src/run_experiments.py --case L_dep_1 --results-dir results_repro`
