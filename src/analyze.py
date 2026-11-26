"""按题型与策略统计正式运行结果，并绘制分组对照图和单题逐轮用量图。"""
import argparse
import json
from pathlib import Path

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

if __package__:
    from .strategies import STRATEGIES
else:
    from strategies import STRATEGIES


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
CATEGORIES = {"short": "Short", "long_dep": "Long: first + last", "long_end": "Long: final only"}
COLORS = {"full": "#0072B2", "window_2": "#B34D00", "obs_compress": "#00785D"}
MARKERS = {"full": "o", "window_2": "s", "obs_compress": "^"}
HATCHES = {"full": "", "window_2": "//", "obs_compress": ".."}
MEAN_COLUMNS = (
    "model_calls", "tool_reads", "reread_count", "input_tokens", "output_tokens",
    "total_tokens", "cache_hit_tokens", "cache_miss_tokens", "latency_s",
)
STEP_METRICS = {
    "prompt_tokens": "Total input",
    "prompt_cache_hit_tokens": "Cache hits",
    "prompt_cache_miss_tokens": "Cache misses",
}


def read_summary(path: Path) -> pd.DataFrame:
    runs = pd.read_csv(path, encoding="utf-8-sig", dtype={"case_id": str, "success": "boolean"})
    required = {"case_id", "category", "strategy", "success", "stop_reason", "trace_path", *MEAN_COLUMNS}
    missing = required.difference(runs.columns)
    if missing:
        raise ValueError(f"{path.name} 缺少列 {', '.join(sorted(missing))}")
    if runs.empty or runs.duplicated(["case_id", "strategy"]).any():
        raise ValueError(f"{path.name} 为空或含有重复的题号与策略组合")
    if runs[["case_id", "success", "stop_reason", "trace_path"]].isna().any().any():
        raise ValueError(f"{path.name} 有运行记录缺少标识、结果或轨迹路径")
    if not runs["category"].isin(CATEGORIES).all() or not runs["strategy"].isin(STRATEGIES).all():
        raise ValueError(f"{path.name} 含有未知题型或策略")
    runs[list(MEAN_COLUMNS)] = runs[list(MEAN_COLUMNS)].apply(pd.to_numeric, errors="raise")
    return runs


def paired_savings(group: pd.DataFrame, baseline: pd.Series) -> tuple[int, float]:
    """只比较同题且双方都有用量的记录，节省率以配对 full 用量之和为分母。"""
    current = group.set_index("case_id")["total_tokens"]
    pairs = pd.concat([current, baseline.reindex(current.index)], axis=1).dropna()
    total = pairs["full_tokens"].sum()
    rate = 1 - pairs["total_tokens"].sum() / total if total > 0 else float("nan")
    return len(pairs), rate


def summarize_group(group: pd.DataFrame, baseline: pd.Series) -> dict:
    """全部终态进入完成率；用量缺失时保留空值，缓存命中率按 Token 数加权。"""
    cache = group[["cache_hit_tokens", "cache_miss_tokens"]].dropna()
    hits = cache["cache_hit_tokens"].sum()
    misses = cache["cache_miss_tokens"].sum()
    pair_count, savings = paired_savings(group, baseline)
    return {
        "runs": len(group),
        "successes": int(group["success"].sum()),
        "success_rate": group["success"].mean(),
        "api_errors": int(group["stop_reason"].eq("api_error").sum()),
        "token_runs": group["total_tokens"].count(),
        **group[list(MEAN_COLUMNS)].mean().add_prefix("mean_").to_dict(),
        "cache_runs": len(cache),
        "cache_hit_rate": hits / (hits + misses) if hits + misses > 0 else float("nan"),
        "paired_runs": pair_count,
        "token_saving_rate": savings,
    }


def group_statistics(runs: pd.DataFrame) -> pd.DataFrame:
    full = runs.loc[runs["strategy"] == "full"].set_index("case_id")
    baseline = full["total_tokens"].rename("full_tokens")
    rows = []
    for (category, strategy), group in runs.groupby(["category", "strategy"], sort=False):
        stats = summarize_group(group, baseline)
        rows.append({"category": category, "strategy": strategy, **stats})
    return pd.DataFrame(rows)


def choose_case(runs: pd.DataFrame, requested: str | None) -> str:
    if requested is not None:
        if requested not in set(runs["case_id"]):
            raise ValueError(f"汇总表中找不到用例 {requested}")
        return requested
    # 优先选择策略记录最全的长题；同样完整时按题号排序，避免根据成绩挑题。
    long_runs = runs.loc[runs["category"] != "short"]
    candidates = runs if long_runs.empty else long_runs
    return candidates.groupby("case_id").size().idxmax()


def read_steps(path: Path, case_id: str, strategy: str, calls: int) -> pd.DataFrame:
    steps = []
    with path.open(encoding="utf-8") as log:
        for number, line in enumerate(log, start=1):
            record = json.loads(line)
            if (record["case_id"], record["strategy"], record["step"]) != (case_id, strategy, number):
                raise ValueError(f"{path} 第 {number} 行的题号、策略或步数与汇总不符")
            usage = record.get("step_usage") or {}
            steps.append({key: usage.get(key) for key in STEP_METRICS})
    if len(steps) != calls or not steps:
        raise ValueError(f"{path} 的轨迹行数与 model_calls 不符")
    return pd.DataFrame(steps, index=range(1, calls + 1), dtype=float)


def load_case_steps(runs: pd.DataFrame, directory: Path, case_id: str) -> dict[str, pd.DataFrame]:
    selected = runs.loc[runs["case_id"] == case_id].set_index("strategy")
    traces = {}
    for strategy in STRATEGIES:
        if strategy in selected.index:
            row = selected.loc[strategy]
            traces[strategy] = read_steps(directory / row["trace_path"], case_id, strategy, row["model_calls"])
    return traces


def plot_steps(traces: dict[str, pd.DataFrame], case_id: str) -> Figure:
    figure = Figure(figsize=(10, 3.7), layout="constrained")
    axes = figure.subplots(1, 3, sharex=True, sharey=True)
    for strategy, steps in traces.items():
        for axis, metric in zip(axes, STEP_METRICS):
            axis.plot(steps.index, steps[metric], color=COLORS[strategy],
                      marker=MARKERS[strategy], label=strategy)
    max_step = max(len(steps) for steps in traces.values())
    for axis, title in zip(axes, STEP_METRICS.values()):
        axis.set(title=title, xlabel="Model call", ylim=(0, None))
        axis.set_xticks(range(1, max_step + 1))
        axis.grid(axis="y", alpha=0.2)
        if not any(pd.notna(line.get_ydata()).any() for line in axis.lines):
            axis.text(0.5, 0.5, "Usage unavailable", ha="center", transform=axis.transAxes)
    axes[0].set_ylabel("Tokens per call")
    figure.suptitle(f"{case_id}  |  Input tokens by call")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
                  ncols=len(STRATEGIES), frameon=False)
    return figure


def plot_group_metric(axis: Axes, stats: pd.DataFrame, metric: str, title: str) -> None:
    values = stats.pivot(index="category", columns="strategy", values=metric)
    values = values.reindex(index=list(CATEGORIES), columns=STRATEGIES)
    width = 0.24
    for index, strategy in enumerate(STRATEGIES):
        positions = [i + (index - 1) * width for i in range(len(values))]
        axis.bar(positions, values[strategy], width, label=strategy, hatch=HATCHES[strategy],
                 color=COLORS[strategy], edgecolor="white")
        # 零高度柱和缺失柱外观相同，显式标出区别。
        for x, value in zip(positions, values[strategy]):
            if pd.isna(value) or value == 0:
                label = "n/a" if pd.isna(value) else "0"
                axis.text(x, 0, label, ha="center", va="bottom", fontsize=8)
    axis.set(title=title, xticks=range(len(CATEGORIES)), xticklabels=list(CATEGORIES.values()),
             xlim=(-0.5, len(CATEGORIES) - 0.5))
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.2)


def plot_groups(stats: pd.DataFrame) -> Figure:
    figure = Figure(figsize=(10, 3.8), layout="constrained")
    cost, quality = figure.subplots(1, 2)
    plot_group_metric(cost, stats, "mean_total_tokens", "Mean total tokens per run")
    plot_group_metric(quality, stats, "success_rate", "Task completion rate")
    cost.set_ylim(bottom=0)
    quality.set_ylim(0, 1.05)
    quality.yaxis.set_major_formatter(PercentFormatter(1))
    figure.legend(*cost.get_legend_handles_labels(), loc="outside lower center",
                  ncols=len(STRATEGIES), frameon=False)
    return figure


def analyze(directory: Path, requested_case: str | None = None) -> None:
    runs = read_summary(directory / "summary.csv")
    stats = group_statistics(runs)
    case_id = choose_case(runs, requested_case)
    traces = load_case_steps(runs, directory, case_id)
    figures = directory / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plot_steps(traces, case_id).savefig(figures / f"step_tokens_{case_id}.png", dpi=170)
    plot_groups(stats).savefig(figures / "strategy_comparison.png", dpi=170)
    table = directory / "group_summary.csv"
    stats.to_csv(table, index=False, encoding="utf-8-sig")
    print(f"已汇总 {len(runs)} 次运行。分组统计见 {table}，两张图见 {figures}。")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="含 summary.csv 的目录")
    parser.add_argument("--case", help="逐轮图使用的题号，默认优先选择策略最全的长题")
    args = parser.parse_args()
    try:
        analyze(args.results_dir, args.case)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"分析失败，{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
