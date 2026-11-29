"""离线检查实际传给 SDK 的消息、工具配对和终止条件。"""

import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from openai import APIError
from openai.types.chat import ChatCompletion
from PIL import Image

from src.agent import run_case
from src.generate_dataset import CASES, case_config
from src.strategies import STRATEGIES


def call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def reply(*calls):
    return ChatCompletion.model_validate({
        "id": "offline", "object": "chat.completion", "created": 1, "model": "offline",
        "choices": [{"index": 0, "finish_reason": "tool_calls" if calls else "stop",
                     "message": {"role": "assistant", "content": "核对通知。", "tool_calls": list(calls)}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12,
                  "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 10},
    })


class AgentTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.case = case_config(next(case for case in CASES if case.case_id == "L_dep_1"))
        self.ids = ["K37", "C82", "H56", "Q19"]
        for index, card_id in enumerate(self.ids):
            Image.new("RGB", (8, 8), (index * 50, 0, 0)).save(self.root / f"{card_id}.png")
        self.submit = call("answer", "submit_answer", self.case["expected_answer"])

    def simulate(self, replies, strategy="full", max_steps=12):
        client = Mock()
        create = client.chat.completions.create
        create.side_effect = replies
        result = run_case(client, self.case, strategy, cards_dir=self.root,
                          trace_dir=self.root / "logs", max_steps=max_steps)
        requests = [item.kwargs["messages"] for item in create.call_args_list]
        log_text = Path(result["trace_path"]).read_text(encoding="utf-8")
        self.assertNotIn("data:image/png;base64,", log_text)
        records = [json.loads(line) for line in log_text.splitlines()]
        self.assertEqual(records[-1]["summary"], result)
        self.assertEqual(len(records), result["model_calls"])
        return result, requests, records

    def test_fourth_request(self):
        replies = [reply(call(card_id, "read_card", {"card_id": card_id})) for card_id in self.ids]
        requests = {}
        for strategy in STRATEGIES:
            result, requests[strategy], records = self.simulate([*replies, reply(self.submit)], strategy)
            self.assertEqual(result["stop_reason"], "submitted_correct")
            self.assertEqual((result["tool_reads"], result["reread_count"], result["total_tokens"]), (4, 0, 60))
            expected_images = self.ids[:3] if strategy == "full" else self.ids[1:3]
            self.assertEqual(records[3]["visible_image_ids"], expected_images)
            self.assertEqual(records[3]["visible_card_ids"], self.ids[1:3] if strategy == "window_2" else self.ids[:3])
        full = requests["full"][3]
        self.assertEqual(len(full), 11)
        for offset, card_id in enumerate(self.ids[:3]):
            assistant, tool, image = full[2 + 3 * offset : 5 + 3 * offset]
            self.assertEqual(assistant["tool_calls"][0]["id"], tool["tool_call_id"])
            url = image["content"][1]["image_url"]["url"]
            self.assertEqual(base64.b64decode(url.split(",")[1]), (self.root / f"{card_id}.png").read_bytes())
        self.assertEqual(requests["window_2"][3], full[:2] + full[5:])
        compressed = requests["obs_compress"][3]
        self.assertEqual(compressed[:4] + compressed[5:], full[:4] + full[5:])
        self.assertIn("read_card('K37')", compressed[4]["content"])
        for strategy in STRATEGIES:
            self.assertEqual(requests[strategy][:3], requests["full"][:3])

    def test_parallel_reads_and_reread(self):
        first = reply(call("one", "read_card", {"card_id": "K37"}), call("two", "read_card", {"card_id": "C82"}))
        again = reply(call("three", "read_card", {"card_id": "K37"}))
        result, requests, _ = self.simulate([first, again, reply(self.submit)])
        self.assertEqual([m["role"] for m in requests[1][2:]], ["assistant", "tool", "tool", "user", "user"])
        self.assertEqual([m["tool_call_id"] for m in requests[1][3:5]], ["one", "two"])
        self.assertEqual((result["tool_reads"], result["reread_count"]), (3, 1))

    def test_failure_paths(self):
        wrong = call("wrong", "submit_answer", {"field_a": "其他教室", "field_b": "10:40"})
        wrong_result = self.simulate([reply(wrong)])[0]
        self.assertEqual(wrong_result["stop_reason"], "submitted_wrong")
        self.assertEqual(
            (wrong_result["expected_field_a"], wrong_result["submitted_field_a"], wrong_result["submitted_field_b"]),
            ("创新楼214", "其他教室", "10:40"),
        )
        invalid = call("bad", "read_card", {"card_id": "../secret"})
        result, requests, _ = self.simulate([reply(invalid), reply()], max_steps=2)
        self.assertEqual(requests[1][-1]["tool_call_id"], "bad")
        self.assertEqual((result["stop_reason"], result["tool_reads"]), ("max_steps_reached", 0))
        self.assertIsNone(result["submitted_field_a"])
        self.assertIsNone(result["submitted_field_b"])
        result, _, _ = self.simulate([APIError("offline", Mock(headers={}), body=None)])
        self.assertEqual(result["stop_reason"], "api_error")
        self.assertIsNone(result["total_tokens"])

    def test_missing_usage_stays_unknown(self):
        first = reply(call("read", "read_card", {"card_id": "K37"}))
        first.usage = None
        result, _, records = self.simulate([first, reply(self.submit)])
        self.assertEqual(result["stop_reason"], "submitted_correct")
        self.assertIsNone(records[0]["step_usage"])
        self.assertIsNotNone(records[1]["step_usage"])
        self.assertIsNone(result["total_tokens"])
        self.assertIsNone(result["cache_hit_rate"])

    def test_response_error_preserves_usage(self):
        duplicate = call("same", "read_card", {"card_id": "K37"})
        result, _, records = self.simulate([reply(duplicate, duplicate)])
        self.assertEqual(result["stop_reason"], "api_error")
        self.assertEqual(result["total_tokens"], 12)
        self.assertEqual(result["tool_reads"], 0)
        self.assertEqual(records[0]["actions"], [{"tool": "read_card", "args": {"card_id": "K37"}}] * 2)
        self.assertIn("ID 缺失或重复", records[0]["error_detail"])
        self.assertIn("request_config", records[0])

    def test_submit_on_last_step(self):
        result, requests, records = self.simulate([reply(), reply(self.submit)], max_steps=2)
        self.assertEqual(result["stop_reason"], "submitted_correct")
        self.assertNotIn("stop_reason", records[0])
        self.assertEqual(requests[1][-1], {"role": "user", "content": records[0]["reminder"]})
        self.assertNotIn("request_config", records[1])

    def test_none_content_with_tool_calls_normalized(self):
        first = reply(call("read", "read_card", {"card_id": "K37"}))
        first.choices[0].message.content = None
        result, requests, records = self.simulate([first, reply(self.submit)])
        self.assertEqual(result["stop_reason"], "submitted_correct")
        self.assertEqual(requests[1][2]["content"], "")
        self.assertNotIn("assistant_text", records[0])

    def test_trace_keeps_only_experiment_fields(self):
        first = reply(call("read", "read_card", {"card_id": "K37"}))
        first.usage = first.usage.__class__.model_validate({
            **first.usage.model_dump(),
            "prompt_tokens_details": {"cached_tokens": 0},
        })
        _, _, records = self.simulate([first, reply(self.submit)])
        for forbidden in ("roles", "finish_reason", "tool_results", "observations", "model", "reminder"):
            self.assertNotIn(forbidden, records[0])
        self.assertEqual(records[0]["actions"], [{"tool": "read_card", "args": {"card_id": "K37"}, "loaded": True}])
        self.assertEqual(records[0]["request_config"]["tools"], ["read_card", "submit_answer"])
        self.assertNotIn("prompt_tokens_details", records[0]["step_usage"])
        self.assertNotIn("stop_reason", records[0])
        self.assertEqual(records[1]["stop_reason"], "submitted_correct")
