"""离线验证正式实验的续跑、补跑与统计口径。"""

import argparse
import csv
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from PIL import Image

from src import analyze, run_experiments as batch


class BatchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.cases = {"S1": {"case_id": "S1", "category": "short", "question": "核对通知",
                             "expected_answer": {"field_a": "甲", "field_b": "乙"}}}
        self.args = argparse.Namespace(results_dir=self.directory, case=["S1"],
                                       strategy=["full", "window_2"], retry_api_errors=False)

    def batch_with_replies(self, *records):
        replies = [(None, {"step_usage": None, **record}) for record in records]
        with patch.object(batch, "open_client") as client, redirect_stdout(StringIO()):
            with patch.object(batch.agent, "execute_step", side_effect=replies) as step:
                status = batch.run_batch(self.args, self.cases, "offline")
        self.assertEqual(step.call_count, len(records))
        self.assertEqual(client.call_count, int(bool(records)))
        return status

    def summary(self):
        with (self.directory / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
            return {row["strategy"]: row for row in csv.DictReader(stream)}

    def test_resume_and_retry_only_api_errors(self):
        wrong = {"submission": {"field_a": "丙", "field_b": "丁"}}
        self.assertEqual(self.batch_with_replies(wrong, {"error": "Timeout"}), 1)
        original = self.summary()
        self.assertEqual(self.batch_with_replies(), 1)
        self.args.retry_api_errors = True
        self.assertEqual(self.batch_with_replies({"submission": self.cases["S1"]["expected_answer"]}), 0)
        final = self.summary()
        self.assertEqual(final["full"], original["full"])
        self.assertEqual(final["window_2"]["attempts"], "2")
        self.assertEqual(final["window_2"]["stop_reason"], "submitted_correct")
        self.assertTrue((self.directory / original["window_2"]["trace_path"]).is_file())
        self.assertEqual(self.batch_with_replies(), 0)

    def test_recover_csv_from_complete_formal_traces_only(self):
        self.args.strategy = ["full"]
        self.batch_with_replies({"submission": self.cases["S1"]["expected_answer"]})
        original = self.summary()
        (self.directory / "summary.csv").unlink()
        traces = self.directory / "traces"
        (traces / "incomplete.jsonl").write_bytes(b'{"step":')
        validation = traces / "validation"
        validation.mkdir()
        data = (self.directory / original["full"]["trace_path"]).read_bytes()
        (validation / "trial.jsonl").write_bytes(data)
        self.assertEqual(self.batch_with_replies(), 0)
        self.assertEqual(self.summary(), original)
        with self.assertRaisesRegex(ValueError, "model"):
            batch.restore_results(self.directory, self.cases, "another-model")

    def test_analysis_with_partial_strategy_and_missing_usage(self):
        self.args.strategy = ["window_2"]
        self.batch_with_replies({"error": "Timeout"})
        with redirect_stdout(StringIO()):
            analyze.analyze(self.directory)
        stats = pd.read_csv(self.directory / "group_summary.csv").iloc[0]
        self.assertEqual((stats.runs, stats.success_rate, stats.paired_runs), (1, 0, 0))
        self.assertTrue(pd.isna(stats.mean_total_tokens))
        for filename in ("step_tokens_S1.png", "strategy_comparison.png"):
            with Image.open(self.directory / "figures" / filename) as image:
                image.verify()


class StatisticsTests(unittest.TestCase):
    def test_pair_by_case_and_weight_cache_by_tokens(self):
        def run(case_id, strategy, tokens, hits, misses, success):
            row = dict.fromkeys(analyze.MEAN_COLUMNS, 1)
            return {**row, "category": "short", "case_id": case_id, "strategy": strategy,
                    "total_tokens": tokens, "cache_hit_tokens": hits, "cache_miss_tokens": misses,
                    "success": success, "stop_reason": "submitted_correct" if success else "submitted_wrong"}

        runs = pd.DataFrame([
            run("S1", "full", 100, 10, 80, True),
            run("S2", "full", 900, 100, 700, True),
            run("S1", "window_2", 120, 10, 90, False),
            run("S2", "window_2", None, 300, 100, True),
            run("S3", "window_2", 240, 60, None, True),
        ])
        stats = analyze.group_statistics(runs).set_index("strategy").loc["window_2"]
        self.assertEqual((stats.runs, stats.token_runs, stats.cache_runs, stats.paired_runs), (3, 2, 2, 1))
        self.assertEqual(stats.mean_total_tokens, 180)
        self.assertAlmostEqual(stats.token_saving_rate, -0.2)
        self.assertAlmostEqual(stats.cache_hit_rate, 310 / 500)
        self.assertAlmostEqual(stats.success_rate, 2 / 3)


if __name__ == "__main__":
    unittest.main()
