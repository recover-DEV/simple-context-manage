"""用一次 API 请求验证 DeepSeek 的图文输入、工具调用和用量字段。"""

import base64
import json
import os
import secrets
import sys
from io import BytesIO
from pathlib import Path

from dotenv import load_dotenv
from openai import APIError, APIStatusError, OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionToolParam
from PIL import Image, ImageDraw, ImageFont


SUBMIT_TOOL: ChatCompletionToolParam = {
    "type": "function",
    "function": {
        "name": "submit_code",
        "description": "提交从图片中读到的六位验证码。",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "图片中的六位数字。"}
            },
            "required": ["code"],
            "additionalProperties": False,
        },
    },
}
USAGE_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "prompt_cache_hit_tokens",
    "prompt_cache_miss_tokens",
)


def make_image_url(code: str) -> str:
    image = Image.new("RGB", (440, 160), "white")
    ImageDraw.Draw(image).text(
        (220, 80), code, font=ImageFont.load_default(size=80), fill="black", anchor="mm"
    )
    with BytesIO() as buffer:
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def check_tool_call(response: ChatCompletion, expected_code: str) -> str | None:
    calls = response.choices[0].message.tool_calls if response.choices else None
    if not calls or len(calls) != 1:
        return "预期收到一次 submit_code 工具调用。"

    call = calls[0]
    if call.type != "function" or call.function.name != "submit_code":
        return "工具调用的类型或名称与 submit_code 定义不符。"

    try:
        arguments = json.loads(call.function.arguments)
    except (TypeError, json.JSONDecodeError):
        return "submit_code 的参数不是有效的 JSON。"

    if arguments != {"code": expected_code}:
        return f"工具参数与图片不符，预期收到 {{\"code\": \"{expected_code}\"}}。"
    return None


def main() -> int:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key or api_key == "your_deepseek_api_key_here":
        print("[FAIL] 请在项目根目录的 .env 或环境变量中设置 DEEPSEEK_API_KEY。", file=sys.stderr)
        return 1

    model = os.getenv("DEEPSEEK_MODEL") or "deepseek-flash"
    base_url = os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
    code = f"{secrets.randbelow(1_000_000):06d}"
    try:
        with OpenAI(api_key=api_key, base_url=base_url, timeout=30.0, max_retries=0) as client:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "读取图片中的六位数字（包括开头的零），调用 submit_code 提交原始字符串。",
                            },
                            {"type": "image_url", "image_url": {"url": make_image_url(code)}},
                        ],
                    }
                ],
                tools=[SUBMIT_TOOL],
                tool_choice="auto",
                temperature=0,
                max_tokens=512,
                extra_body={"thinking": {"type": "disabled"}},
            )
    except APIError as exc:
        status = f" HTTP {exc.status_code}" if isinstance(exc, APIStatusError) else ""
        print(f"[FAIL] DeepSeek 请求失败（{type(exc).__name__}{status}）。", file=sys.stderr)
        return 1

    payload = response.model_dump(mode="json", exclude_unset=True)
    usage = payload.get("usage")
    print("完整响应", json.dumps(payload, ensure_ascii=False, indent=2), sep="\n")
    print("usage", json.dumps(usage, ensure_ascii=False, indent=2), sep="\n")

    tool_error = check_tool_call(response, code)
    if tool_error:
        print(f"[FAIL] {tool_error}")
    else:
        print("[PASS] 模型读取了图片中的验证码并正确调用 submit_code。")

    usage_values = usage or {}
    invalid_fields = []
    for field in USAGE_FIELDS:
        value = usage_values.get(field)
        if type(value) is not int or value < 0:
            invalid_fields.append(field)
    if invalid_fields:
        print(f"[FAIL] usage 中缺失或无效的字段为 {', '.join(invalid_fields)}。")
    else:
        print("[PASS] usage 返回了全部四项用量字段。")

    return 1 if tool_error or invalid_fields else 0


if __name__ == "__main__":
    raise SystemExit(main())
