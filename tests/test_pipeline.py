"""Contract checks for real backend output shapes, without loading a model."""

import csv
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from calconf.__main__ import demo, main
from calconf.data import load_questions
from calconf.pipeline import Config, completion_record, run, topk_mean_logprobs


def completion(ids, means, reason="stop"):
    return SimpleNamespace(
        token_ids=ids,
        logprobs=[
            {
                1: SimpleNamespace(logprob=mean),
                2: SimpleNamespace(logprob=mean),
                9: SimpleNamespace(logprob=-100),  # sampled token outside top-K
            }
            for mean in means
        ],
        finish_reason=reason,
        text="test",
    )


class PipelineTests(unittest.TestCase):
    def test_dry_run_loads_questions_once_without_creating_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data, output, config = root / "data.jsonl", root / "output", root / "config.json"
            data.write_text('{"qid":"q","prompt":"2+2?","answer":"4"}\n', encoding="utf-8")
            config.write_text(
                json.dumps({"model": "unused", "input": str(data), "output": str(output)}),
                encoding="utf-8",
            )
            stdout = StringIO()
            with (
                patch("calconf.data.load_questions", wraps=load_questions) as load,
                redirect_stdout(stdout),
            ):
                self.assertEqual(main(["run", "--config", str(config), "--dry-run"]), 0)
            load.assert_called_once_with(str(data))
            self.assertFalse(output.exists())
            self.assertEqual(
                json.loads(stdout.getvalue()),
                {
                    "questions": 1,
                    "warmup_rollouts": 3,
                    "evaluation_rollouts_all_methods": 90,
                    "maximum_completion_tokens_all_methods": 93 * 32768,
                },
            )

    def test_topk_excludes_extra_sampled_entry(self):
        self.assertEqual(topk_mean_logprobs(completion([9], [-2]), 2), [-2])

    def test_missing_logprobs_cannot_shift_alignment(self):
        output = completion([1, 2], [-2, -3])
        output.logprobs[0] = None
        with self.assertRaises(ValueError):
            topk_mean_logprobs(output, 2)

    def test_eos_is_not_automatically_early_stop(self):
        calibration = {
            "window_size": 2,
            "threshold": 1,
            "token_weights": {},
            "statistic": "min_window",
        }
        record = completion_record(
            completion([1, 0], [-2, -0.1]),
            qid="q",
            sample_id=0,
            topk=2,
            eos_token_id=0,
            calibration=calibration,
        )
        self.assertEqual(record["finish_reason"], "stop")

    def test_trigger_on_previous_token_forces_eos(self):
        calibration = {
            "window_size": 2,
            "threshold": 2,
            "token_weights": {},
            "statistic": "min_window",
        }
        record = completion_record(
            completion([1, 2, 0], [-1, -1, -3]),
            qid="q",
            sample_id=0,
            topk=2,
            eos_token_id=0,
            calibration=calibration,
        )
        self.assertEqual(record["finish_reason"], "early_stop")
        self.assertEqual(record["completion_tokens"], 3)

    def test_threshold_equality_does_not_classify_completion_as_early_stop(self):
        calibration = {
            "window_size": 2,
            "threshold": 1,
            "token_weights": {},
            "statistic": "min_window",
        }
        record = completion_record(
            completion([1, 2, 0], [-1, -1, -3]),
            qid="q",
            sample_id=0,
            topk=2,
            eos_token_id=0,
            calibration=calibration,
        )
        self.assertEqual(record["finish_reason"], "stop")

    def test_replay_mismatch_rejects_run(self):
        calibration = {
            "window_size": 1,
            "threshold": 2,
            "token_weights": {},
            "statistic": "min_window",
        }
        with self.assertRaises(RuntimeError):
            completion_record(
                completion([1, 2, 0], [-1, -1, -3]),
                qid="q",
                sample_id=0,
                topk=2,
                eos_token_id=0,
                calibration=calibration,
            )

    def test_invalid_config_fails_before_loading_model(self):
        for values in (
            {"rollouts": 0},
            {"seed": True},
            {"temperature": float("nan")},
            {"methods": ["calconf", "calconf"]},
            {"top_p": 0},
        ):
            with self.assertRaises(ValueError):
                Config("model", "input", "output", **values)
        for quantile in (True, "0.35", -0.1, 0, 1, 1.1, float("nan"), float("inf")):
            with self.subTest(quantile=quantile), self.assertRaises(ValueError):
                Config("model", "input", "output", quantile=quantile)

    def test_cli_reports_invalid_config_without_traceback(self):
        cases = [
            ({}, "missing configuration keys: input, model, output"),
            (
                {"model": "m", "input": "i", "output": "o", "methods": [{}]},
                "methods must contain unique full/unweighted/calconf entries",
            ),
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for values, message in cases:
                path.write_text(json.dumps(values), encoding="utf-8")
                for debug in (False, True):
                    argv = (["--traceback"] if debug else []) + ["run", "--config", str(path)]
                    stderr = StringIO()
                    with self.subTest(values=values, debug=debug), redirect_stderr(stderr):
                        if debug:
                            with self.assertRaisesRegex(ValueError, message):
                                main(argv)
                        else:
                            with self.assertRaises(SystemExit) as caught:
                                main(argv)
                            self.assertEqual(caught.exception.code, 1)
                            self.assertEqual(stderr.getvalue(), f"calconf: {message}\n")

    def test_preflight_failure_leaves_output_available_for_retry(self):
        backend = SimpleNamespace(LLM=Mock(), SamplingParams=Mock())
        processor = SimpleNamespace(CalConfLogitsProcessor=Mock())
        with (
            TemporaryDirectory() as directory,
            patch.dict("sys.modules", {"vllm": backend, "calconf.processor": processor}),
            patch("calconf.pipeline.version", return_value="0.13.0"),
        ):
            root = Path(directory)
            data, model, output = root / "data.jsonl", root / "model", root / "output"
            data.write_text('{"qid":"q","prompt":"2+2?","answer":"4"}\n', encoding="utf-8")
            model.mkdir()
            config = Config(str(model), str(data), str(output))
            sidecar = data.with_suffix(".metadata.json")
            for contents in ("[", '{"sha256":"wrong"}'):
                sidecar.write_text(contents, encoding="utf-8")
                for attempt in range(2):
                    with (
                        self.subTest(contents=contents, attempt=attempt),
                        self.assertRaises(ValueError),
                    ):
                        run(config)
                    self.assertFalse(output.exists())
            sidecar.unlink()
            # A directory cannot be read as the local model's config file.
            (model / "config.json").mkdir()
            with self.assertRaises(OSError):
                run(config)
            self.assertFalse(output.exists())
            backend.LLM.assert_not_called()

    def test_cli_traceback_preserves_backend_error(self):
        for debug in (False, True):
            argv = (["--traceback"] if debug else []) + ["demo"]
            stderr = StringIO()
            with (
                patch("calconf.__main__.demo", side_effect=RuntimeError("backend failed")),
                redirect_stderr(stderr),
            ):
                if debug:
                    with self.assertRaisesRegex(RuntimeError, "backend failed"):
                        main(argv)
                else:
                    with self.assertRaises(SystemExit) as caught:
                        main(argv)
                    self.assertEqual(caught.exception.code, 1)
                    self.assertEqual(stderr.getvalue(), "calconf: backend failed\n")

    def test_demo_has_explicit_denominators_and_costs(self):
        result = demo()
        self.assertTrue(result["synthetic_example"])
        self.assertEqual(result["metrics"]["retained_accuracy"], 1 / 3)
        self.assertEqual(result["metrics"]["mean_question_retained_accuracy"], 0.5)
        self.assertEqual(result["metrics"]["all_rollout_accuracy"], 0.25)
        self.assertEqual(result["metrics"]["coverage"], 0.5)
        self.assertEqual(result["metrics"]["overall_voting"], 0.5)
        self.assertEqual(result["metrics"]["conditional_voting"], 1)
        self.assertEqual(
            result["metrics"]["completion_tokens"], {"online": 16, "warmup": 16, "total": 32}
        )

    def test_evaluate_and_csv_report_both_ra_variants(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data, records = root / "data.jsonl", root / "records.jsonl"
            data.write_text(
                json.dumps([{"qid": qid, "prompt": "2+2?", "answer": "4"} for qid in ("a", "b")]),
                encoding="utf-8",
            )
            rows = [
                {"qid": "a", "sample_id": 0, "text": "Final Answer: 4", "finish_reason": "length"},
                {
                    "qid": "a",
                    "sample_id": 1,
                    "text": "Final Answer: 4",
                    "finish_reason": "early_stop",
                },
                {"qid": "b", "sample_id": 0, "text": "Final Answer: 5", "finish_reason": "stop"},
                {"qid": "b", "sample_id": 1, "text": "unfinished", "finish_reason": "stop"},
            ]
            records.write_text(
                "\n".join(
                    json.dumps(
                        {**row, "completion_tokens": 10, "prediction": None, "correct": False}
                    )
                    for row in rows
                ),
                encoding="utf-8",
            )
            output = StringIO()
            with redirect_stdout(output):
                self.assertEqual(
                    main(
                        [
                            "evaluate",
                            "--input",
                            str(records),
                            "--dataset",
                            str(data),
                            "--rollouts",
                            "2",
                            "--warmup-tokens",
                            "6",
                        ]
                    ),
                    0,
                )
            metrics = json.loads(output.getvalue())
            self.assertEqual(metrics["retained_accuracy"], 1 / 3)
            self.assertEqual(metrics["mean_question_retained_accuracy"], 0.5)
            self.assertEqual(metrics["all_rollout_accuracy"], 0.25)
            self.assertEqual(metrics["per_question"][0]["valid_votes"], 1)
            self.assertEqual(metrics["coverage"], 1)
            self.assertEqual(metrics["conditional_voting"], 0.5)
            self.assertEqual(metrics["overall_voting"], 0.5)
            (root / "metrics.json").write_text(json.dumps({"calconf": metrics}), encoding="utf-8")
            output = StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(["summarize", "--run", str(root)]), 0)
            (row,) = csv.DictReader(StringIO(output.getvalue()))
            self.assertEqual(float(row["retained_accuracy"]), 1 / 3)
            self.assertEqual(float(row["mean_question_retained_accuracy"]), 0.5)
            self.assertEqual(float(row["all_rollout_accuracy"]), 0.25)
            self.assertEqual(int(row["total_tokens"]), 46)


if __name__ == "__main__":
    unittest.main()
