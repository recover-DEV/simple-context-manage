"""运行一道视觉查证题，记录每次模型调用并对提交的两个字段精确评分。"""

import argparse
import base64
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from dotenv import load_dotenv
from openai import APIError, OpenAI

if __package__:
    from .strategies import STRATEGIES, Observation, Turn, build_messages, context_summary
else:
    from strategies import STRATEGIES, Observation, Turn, build_messages, context_summary


ROOT = Path(__file__).resolve().parents[1]
SYSTEM_PROMPT = (
    "你是校务通知查证助手，请用中文简短回复。用 read_card 查看指定编号的卡片，可以回读。"
    "若卡片底部显示「流转状态：已定稿」，说明已是最终版，不要猜测不存在的卡片编号。"
    "根据题目的版本要求核实字段，最后调用 submit_answer 提交原文。"
)
PARAMS = {
    "temperature": 0,
    "max_tokens": 512,
    "tool_choice": "auto",
    "extra_body": {"thinking": {"type": "disabled"}},
}
METRICS = {
    "input_tokens": "prompt_tokens",                    # 计量请求的 tokens 数
    "output_tokens": "completion_tokens",               # 计量模型输出的 tokens 数
    "total_tokens": "total_tokens",                     # 计量请求 + 输出的 tokens 数
    "cache_hit_tokens": "prompt_cache_hit_tokens",      # 计量缓存命中的 tokens 数
    "cache_miss_tokens": "prompt_cache_miss_tokens",    # 计量缓存未命中的 tokens 数
}

# 定义工具的 JSON Schema
def function_tool(name: str, description: str, fields: dict[str, str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name, "description": description,
            "parameters": {
                "type": "object",
                "properties": {key: {"type": "string", "description": text} for key, text in fields.items()},
                "required": list(fields),
                "additionalProperties": False,
            },
        },
    }

# 定义可用的工具
TOOLS = [
    function_tool("read_card", "读取通知卡片的截图。", {"card_id": "卡片编号"}),
    function_tool("submit_answer", "提交最终答案并结束本题。", {
        "field_a": "题目要求的第一个字段原文", "field_b": "题目要求的第二个字段原文",
    }),
]

# 执行工具调用（读取图片/提交答案），并返回模型的下一轮交互信息
def handle_reply(message: dict, cards: dict[str, Path]) -> tuple[Turn, dict | None]:
    turn = Turn({"role": "assistant", "content": message.get("content") or ""})
    calls = message.get("tool_calls") or []
    if not calls:
        turn.reminder = "请使用 read_card 查阅卡片，或使用 submit_answer 提交最终答案。"
        return turn, None

    ids = [call.get("id") for call in calls]
    if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("响应中的工具调用 ID 缺失或重复。")

    turn.assistant["tool_calls"] = []
    submission = None
    for call in calls:
        function = call.get("function") or {}
        name, raw = function.get("name"), function.get("arguments")
        if call.get("type") != "function" or not isinstance(name, str) or not isinstance(raw, str):
            raise ValueError("响应中的工具调用结构无效。")
        turn.assistant["tool_calls"].append({
            "id": call["id"], "type": "function", "function": {"name": name, "arguments": raw},
        })
        try:
            args = json.loads(raw)
        except json.JSONDecodeError:
            args = None

        if submission is not None:
            result = "本题已提交。"
        elif not isinstance(args, dict) or not all(isinstance(value, str) for value in args.values()):
            result = "参数须为 JSON 对象，字段值须为字符串。"
        elif name == "read_card" and args.keys() == {"card_id"}:
            card_id = args["card_id"]
            path = cards.get(card_id)
            if path is None:
                result = "找不到该编号的卡片，请核对编号。"
            else:
                try:
                    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
                except OSError:
                    result = "卡片文件读取失败。"
                else:
                    turn.observations.append(Observation(card_id, path, f"data:image/png;base64,{encoded}"))
                    result = f"已加载卡片 {card_id}，请查看附件。"
        elif name == "submit_answer" and args.keys() == {"field_a", "field_b"}:
            submission = args
            result = "已收到提交。"
        else:
            result = "工具名或参数字段不符合工具定义，请核对后重试。"
        turn.tool_results.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    return turn, submission


def compact_usage(usage) -> dict | None:
    if usage is None:
        return None
    raw = usage.model_dump(mode="json", exclude_unset=True)
    return {key: raw[key] for key in METRICS.values() if key in raw}



def compact_call(call: dict) -> dict:
    function = call.get("function") or {}
    name, raw_args = function.get("name"), function.get("arguments")
    args = raw_args
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            pass
    return {"tool": name, "args": args}



def compact_actions(turn: Turn) -> list[dict]:
    loaded_ids = {observation.card_id for observation in turn.observations}
    result_by_id = {item["tool_call_id"]: item["content"] for item in turn.tool_results}
    actions = []
    for call in turn.assistant.get("tool_calls", []):
        entry = compact_call(call)
        result = result_by_id.get(call["id"])
        if entry["tool"] == "read_card" and isinstance(entry["args"], dict):
            loaded = entry["args"].get("card_id") in loaded_ids
            entry["loaded"] = loaded
            if not loaded and result:
                entry["result"] = result
        elif entry["tool"] == "submit_answer":
            if result != "已收到提交。":
                entry["result"] = result
        elif result:
            entry["result"] = result
        actions.append(entry)
    return actions



def build_request_config(model: str, case: dict, max_steps: int,
                         system_fingerprint: str | None = None) -> dict:
    canonical = {
        "model": model, **PARAMS, "tools": TOOLS, "max_steps": max_steps,
        "system_prompt": SYSTEM_PROMPT, "question": case["question"],
    }
    digest = hashlib.sha256(
        json.dumps(canonical, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    config = {
        "model": model,
        "temperature": PARAMS["temperature"],
        "max_tokens": PARAMS["max_tokens"],
        "thinking": PARAMS["extra_body"]["thinking"]["type"],
        "tools": [tool["function"]["name"] for tool in TOOLS],
        "max_steps": max_steps,
        "config_hash": digest,
    }
    if system_fingerprint:
        config["system_fingerprint"] = system_fingerprint
    return config


# 调用模型执行一步，并返回本轮交互信息和精简后的实验记录
def execute_step(client: OpenAI, model: str, messages: list[dict],
                 cards: dict[str, Path]) -> tuple[Turn | None, dict]:
    record: dict = {"step_usage": None}
    try:
        response = client.chat.completions.create(model=model, messages=messages, tools=TOOLS, **PARAMS)
        if response.system_fingerprint:
            record["_system_fingerprint"] = response.system_fingerprint
        record["step_usage"] = compact_usage(response.usage)
        if not response.choices:
            raise ValueError("响应缺少 choices。")

        choice = response.choices[0]
        message = choice.message.model_dump(mode="json", exclude_none=True)
        assistant_text = (message.get("content") or "").strip()
        if assistant_text:
            record["assistant_text"] = assistant_text
        raw_calls = message.get("tool_calls") or []
        if raw_calls:
            record["actions"] = [compact_call(item) for item in raw_calls]

        turn, submission = handle_reply(message, cards)     # 执行工具调用，返回本轮交互信息和提交结果
        actions = compact_actions(turn)
        if actions:
            record["actions"] = actions
        if turn.reminder:
            record["reminder"] = turn.reminder
        if submission is not None:
            record["submission"] = submission
        return turn, record
    except (APIError, ValueError) as exc:
        record["error"] = type(exc).__name__
        if isinstance(exc, APIError):
            status_code = getattr(exc, "status_code", None)
            if status_code is not None:
                record["http_status"] = status_code
        else:
            record["error_detail"] = str(exc)
        return None, record

# 根据本轮记录判断是否结束本题，并返回结束原因
def get_stop_reason(record: dict, expected_answer: dict, step: int, max_steps: int) -> str | None:
    if "error" in record:
        return "api_error"
    if "submission" in record:
        if record["submission"] == expected_answer:
            return "submitted_correct"
        return "submitted_wrong"
    if step == max_steps:
        return "max_steps_reached"
    return None

# 计算累计的 tokens 使用量
def accumulate_usage(totals: dict, usage: dict | None) -> None:
    for metric, usage_key in METRICS.items():
        value = (usage or {}).get(usage_key)
        if type(value) is int and value >= 0 and totals[metric] is not None:
            totals[metric] += value
        else:
            totals[metric] = None

# 汇总运行结果
def summarize_run(case: dict, record: dict, reads: Counter, totals: dict,
                  trace_path: Path, elapsed_s: float) -> dict:
    hits = totals["cache_hit_tokens"]
    misses = totals["cache_miss_tokens"]
    cache_hit_rate = None
    if hits is not None and misses is not None and hits + misses > 0:
        cache_hit_rate = hits / (hits + misses)
    tool_reads = reads.total()
    expected = case["expected_answer"]
    submission = record.get("submission") or {}
    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "strategy": record["strategy"],
        "success": record["stop_reason"] == "submitted_correct",
        "stop_reason": record["stop_reason"],
        "expected_field_a": expected["field_a"],
        "expected_field_b": expected["field_b"],
        "submitted_field_a": submission.get("field_a"),
        "submitted_field_b": submission.get("field_b"),
        "model_calls": record["step"],
        "tool_reads": tool_reads,
        "reread_count": tool_reads - len(reads),
        **totals,
        "cache_hit_rate": cache_hit_rate,
        "latency_s": round(elapsed_s, 3),
        "trace_path": str(trace_path),
    }

# 打印可见的上下文
def print_context_comparison(question: str, trace: list[Turn], step: int) -> None:
    for strategy in STRATEGIES:
        messages = build_messages(SYSTEM_PROMPT, question, trace, strategy)
        print(f"step={step} {strategy}", json.dumps(context_summary(trace, strategy, messages)))

# 运行测试案例
def run_case(client: OpenAI, case: dict, strategy: str, *, model: str = "deepseek-flash",
             cards_dir: Path = ROOT / "data/cards", trace_dir: Path = ROOT / "results/traces",
             max_steps: int = 12, compare_step: int | None = None) -> dict:
    if strategy not in STRATEGIES or max_steps < 1:
        raise ValueError("请指定有效的策略和正整数步数上限。")
    trace: list[Turn] = []
    cards = {path.stem: path for path in cards_dir.glob("*.png")}
    reads = Counter()
    totals = dict.fromkeys(METRICS, 0)
    trace_dir.mkdir(parents=True, exist_ok=True)
    path = trace_dir / f"{case['case_id']}_{strategy}_{uuid4().hex}.jsonl"
    started = perf_counter()
    with path.open("x", encoding="utf-8") as log:
        for step in range(1, max_steps + 1):
            messages = build_messages(SYSTEM_PROMPT, case["question"], trace, strategy)
            context = context_summary(trace, strategy, messages)
            if step == compare_step:
                print_context_comparison(case["question"], trace, step)

            turn, step_record = execute_step(client, model, messages, cards)
            fingerprint = step_record.pop("_system_fingerprint", None)
            record: dict = {
                "case_id": case["case_id"],
                "strategy": strategy,
                "step": step,
            }
            if step == 1:
                record["request_config"] = build_request_config(model, case, max_steps, fingerprint)
            record["visible_card_ids"] = context["visible_card_ids"]
            record["visible_image_ids"] = context["visible_image_ids"]
            for key in ("assistant_text", "actions", "reminder", "submission",
                        "error", "http_status", "error_detail"):
                if key in step_record and step_record[key] is not None:
                    record[key] = step_record[key]
            record["step_usage"] = step_record["step_usage"]

            if turn is not None:
                trace.append(turn)
                reads.update(observation.card_id for observation in turn.observations)

            accumulate_usage(totals, record["step_usage"])
            stop_reason = get_stop_reason(record, case["expected_answer"], step, max_steps)
            if stop_reason:
                record["stop_reason"] = stop_reason
                record["summary"] = summarize_run(case, record, reads, totals, path, perf_counter() - started)
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.flush()
            if "summary" in record:
                return record["summary"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, help="data/cases.json 中的 case_id")
    parser.add_argument("--strategy", choices=STRATEGIES, default="full")
    parser.add_argument("--max-steps", "--max_steps", dest="max_steps", type=int, default=12,
                        help="最大模型调用步数，默认 12")
    parser.add_argument("--compare-step", type=int, help="打印同一历史在本次请求下的三种消息摘要")
    parser.add_argument("--trace-dir", type=Path, default=ROOT / "results/traces")
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps 须为正整数")
    cases = json.loads((ROOT / "data/cases.json").read_text(encoding="utf-8"))
    case = next((item for item in cases if item["case_id"] == args.case), None)
    if case is None:
        parser.error(f"未知用例 {args.case}")
    load_dotenv(ROOT / ".env")
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key or key == "your_deepseek_api_key_here":
        parser.error("请设置 DEEPSEEK_API_KEY")
    with OpenAI(api_key=key, base_url=os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com",
                max_retries=0, timeout=60.0) as client:
        result = run_case(client, case, args.strategy, model=os.getenv("DEEPSEEK_MODEL") or "deepseek-flash",
                          max_steps=args.max_steps, compare_step=args.compare_step, trace_dir=args.trace_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
