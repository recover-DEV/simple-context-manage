# 多模态 Agent 上下文管理策略对照实验

本项目用于完成第三次课后作业（见 [任务.txt](任务.txt) 与 [docs/上下文管理实验完成路线.md](docs/上下文管理实验完成路线.md)），基于 `deepseek-flash` 原生视觉多模态能力，对照评估以下三种上下文管理策略对任务完成率、Token 消耗、模型调用次数及 KV Cache 命中率的影响：

1. `full`：完整历史（基线）
2. `window_2`：滑动窗口（仅保留最近 2 轮完整交互）
3. `obs_compress`：早期视觉观测压缩（保留对话与动作链，将 2 轮以前的图片替换为占位文本）

## 目录结构

```text
w3/
├── 任务.txt                        # 作业原始要求
├── pyproject.toml                  # uv / Python 依赖配置
├── .env.example                    # API 环境变量模板（复制为 .env 使用）
├── README.md                       # 项目说明与运行指引
├── report.md                       # 最终实验与主流 Harness 调研报告
├── docs/
│   ├── 三天学习与完成路线.md         # 原参考路线文档
│   └── 上下文管理实验完成路线.md     # 针对 deepseek-flash 优化的完整路线
├── src/
│   ├── __init__.py
│   ├── smoke_test.py               # 阶段 0：验证 deepseek-flash 看图、工具调用与 usage 缓存字段
│   ├── generate_dataset.py         # 阶段 1A：批量生成 8 道用例与 31 张 PNG 视觉卡片
│   ├── strategies.py               # 阶段 1B：full / window_2 / obs_compress 消息构造
│   ├── agent.py                    # 阶段 1B：Agent 工具循环、逐轮日志与自动评分
│   ├── run_experiments.py          # 阶段 2：批量执行 8 题 × 3 策略对照实验
│   └── analyze.py                  # 阶段 2：生成统计汇总表与 2 张对比分析图
├── tests/
│   └── test_agent.py               # 离线单元测试（消息构造、工具配对、边界与失败路径）
├── data/
│   ├── cases.json                  # 自动生成的 8 道用例与标准答案
│   └── cards/                      # 自动生成的 31 张 800×600 PNG 视觉卡片
└── results/
    ├── traces/                     # 每次运行的逐轮 JSONL 轨迹日志
    └── figures/                    # 生成的对比分析图表
```

## 使用 `uv` 创建环境

```powershell
# 1. 创建虚拟环境并安装 pyproject.toml 中的全部依赖（推荐，一步完成）
uv sync

# 2. 复制环境变量模板并填入你的 DeepSeek API Key
Copy-Item .env.example .env
```

如需手动分步创建虚拟环境：

```powershell
uv venv --python 3.12
uv pip install openai pillow python-dotenv pandas matplotlib
```

## 常用运行命令

```powershell
# 阶段 0：API 冒烟测试（看图 + 工具调用 + usage 缓存字段）
uv run python src/smoke_test.py

# 阶段 1A：生成 8 道用例与 31 张 PNG 视觉卡片
uv run python src/generate_dataset.py

# 阶段 1B：运行离线单元测试
uv run python -m unittest discover -s tests -v

# 阶段 1B：单题联调运行（支持 --compare-step 打印同一步三策略消息摘要）
uv run python src/agent.py --case L_dep_1 --strategy full --compare-step 4 --trace-dir results/traces/validation
```
