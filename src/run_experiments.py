"""逐题运行三种上下文策略。默认续跑，使用 --retry-api-errors 补跑接口错误。"""

import argparse
import csv
import json
import os
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

if __package__:
    from . import agent
else:
    import agent


MAX_STEPS = 12
RESULTS_DIR = agent.ROOT / "results"
RunKey = tuple[str, str]


def parse_args(cases: dict) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", choices=list(cases), default=list(cases),
                        help="要运行的题号，默认全部")
    parser.add_argument("--strategy", nargs="+", choices=agent.STRATEGIES, default=agent.STRATEGIES,
                        help="要运行的策略，默认全部")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                        help="汇总表与 traces/ 所在目录")
    parser.add_argument("--retry-api-errors", action="store_true",
                        help="重试上次以 api_error 结束的组合，原始轨迹会保留")
    return parser.parse_args()


@contextmanager
def batch_lock(directory: Path):
    """同一结果目录只允许一个批跑进程写入。进程退出时系统自动释放文件锁。"""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".batch.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"无法锁定结果目录，请检查是否有批跑进程正在写入 {directory}") from exc
        yield


def completed_trace(path: Path) -> tuple[dict, dict] | None:
    """Agent 在末行写入 summary。中断产生的半行或无终态轨迹留在原处。"""
    lines = path.read_bytes().splitlines(keepends=True)
    if not lines or not lines[-1].endswith(b"\n"):
        return None
    try:
        summary = json.loads(lines[-1]).get("summary")
        if summary is None:
            return None
        return json.loads(lines[0])["request_config"], summary
    except (KeyError, ValueError) as exc:
        raise ValueError(f"无法读取已记录的轨迹 {path}") from exc


def check_config(path: Path, config: dict, case: dict, model: str) -> None:
    expected = agent.build_request_config(model, case, MAX_STEPS)
    changed = [key for key, value in expected.items() if config.get(key) != value]
    if changed:
        raise ValueError(f"{path.name} 的 {', '.join(changed)} 与当前配置不同，请另选 --results-dir")


def record_result(rows: dict, result: dict, path: Path) -> None:
    key = (result["case_id"], result["strategy"])
    previous = rows.get(key)
    attempts = previous["attempts"] + 1 if previous else 1
    # 补跑只针对接口错误。即使复制文件改变了修改时间，也保留已经交卷的结果。
    if previous and previous["stop_reason"] != "api_error" and result["stop_reason"] == "api_error":
        previous["attempts"] = attempts
        return
    rows[key] = {
        **result,
        "trace_path": f"traces/{path.name}",
        "attempts": attempts,
    }


def restore_results(directory: Path, cases: dict, model: str) -> dict:
    """只扫描正式目录的直接子文件。即使上次在写 CSV 前退出，也能恢复末行汇总。"""
    rows = {}
    paths = (directory / "traces").glob("*.jsonl")
    for path in sorted(paths, key=lambda p: (p.stat().st_mtime_ns, p.name)):
        entry = completed_trace(path)
        if entry is None:
            print(f"保留中断轨迹 {path.name}，该次尝试不计入汇总。")
            continue
        config, summary = entry
        case = cases.get(summary["case_id"])
        if case is None or summary["strategy"] not in agent.STRATEGIES:
            raise ValueError(f"{path.name} 的题号或策略与当前实验不匹配")
        check_config(path, config, case, model)
        record_result(rows, summary, path)
    return rows


def check_existing_summary(path: Path, rows: dict) -> None:
    """防止轨迹被移走后，续跑覆盖仅存的 CSV。"""
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key = (row["case_id"], row["strategy"])
                if key not in rows or not (path.parent / row["trace_path"]).is_file():
                    raise ValueError(f"{path} 中的轨迹缺失或不完整，请恢复 {row['trace_path']}")


def write_summary(path: Path, rows: dict) -> None:
    """先写同目录临时文件，再原子替换；读取者始终看到完整的 CSV。"""
    if not rows:
        return
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=next(iter(rows.values())).keys())
        writer.writeheader()
        writer.writerows(rows.values())
    temporary.replace(path)


def open_client() -> OpenAI:
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key or key == "your_deepseek_api_key_here":
        raise ValueError("请在 .env 中设置 DEEPSEEK_API_KEY")
    return OpenAI(api_key=key, base_url=os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com",
                  max_retries=0, timeout=60.0)


def selected_pairs(cases: dict, case_ids: list[str], strategies: list[str]) -> list[RunKey]:
    """按题号轮换策略起始位置，使某一策略不会总在其他策略预热缓存后运行。"""
    pairs = []
    for index, case_id in enumerate(cases):
        if case_id in case_ids:
            offset = index % len(agent.STRATEGIES)
            order = agent.STRATEGIES[offset:] + agent.STRATEGIES[:offset]
            pairs.extend((case_id, strategy) for strategy in order if strategy in strategies)
    return pairs


def run_pending(jobs: list[RunKey], cases: dict, rows: dict, directory: Path, model: str) -> None:
    with open_client() as client:
        for index, (case_id, strategy) in enumerate(jobs, start=1):
            print(f"[{index}/{len(jobs)}] {case_id} / {strategy}", flush=True)
            result = agent.run_case(client, cases[case_id], strategy, model=model,
                                    trace_dir=directory / "traces", max_steps=MAX_STEPS)
            record_result(rows, result, Path(result["trace_path"]))
            write_summary(directory / "summary.csv", rows)
            print(
                f"  {result['stop_reason']}，调用 {result['model_calls']} 次，"
                f"field_a={result['submitted_field_a']!r} (期望 {result['expected_field_a']!r})，"
                f"field_b={result['submitted_field_b']!r} (期望 {result['expected_field_b']!r})",
                flush=True,
            )


def run_batch(args: argparse.Namespace, cases: dict, model: str) -> int:
    directory = args.results_dir.resolve()
    keys = selected_pairs(cases, args.case, args.strategy)
    with batch_lock(directory):
        rows = restore_results(directory, cases, model)
        summary_path = directory / "summary.csv"
        check_existing_summary(summary_path, rows)
        write_summary(summary_path, rows)
        jobs = [key for key in keys if key not in rows
                or (args.retry_api_errors and rows[key]["stop_reason"] == "api_error")]
        print(f"选中 {len(keys)} 个组合，本次需运行 {len(jobs)} 个。")
        if jobs:
            run_pending(jobs, cases, rows, directory, model)
    print(f"汇总表 {summary_path}（共 {len(rows)} 个组合）")
    return int(any(rows[key]["stop_reason"] == "api_error" for key in keys))


def main() -> int:
    dataset = json.loads((agent.ROOT / "data/cases.json").read_text(encoding="utf-8"))
    cases = {case["case_id"]: case for case in dataset}
    args = parse_args(cases)
    load_dotenv(agent.ROOT / ".env")
    try:
        return run_batch(args, cases, os.getenv("DEEPSEEK_MODEL") or "deepseek-flash")
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    raise SystemExit(main())
