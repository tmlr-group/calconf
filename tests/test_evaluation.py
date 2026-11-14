import unittest

from calconf.evaluation import evaluate, grade


def record(qid, sample_id, prediction=None, correct=False, finish_reason="stop", tokens=10):
    return {
        "qid": qid,
        "sample_id": sample_id,
        "text": "",
        "prediction": prediction,
        "correct": correct,
        "finish_reason": finish_reason,
        "completion_tokens": tokens,
    }


class EvaluationTests(unittest.TestCase):
    def test_denominators_no_vote_and_costs(self):
        rows = [
            record("a", 0, "42", True),
            record("a", 1, "42", True),
            record("a", 2, "7"),
            record("b", 0, finish_reason="early_stop", tokens=4),
            record("b", 1, finish_reason="length", tokens=20),
            record("b", 2),
        ]
        result = evaluate(rows, qids=["a", "b"], rollouts_per_question=3, warmup_tokens=12)
        self.assertEqual(result["retained_rollouts"], 5)
        self.assertEqual(result["retained_accuracy"], 2 / 5)
        self.assertEqual(result["mean_question_retained_accuracy"], 1 / 3)
        self.assertEqual(result["all_rollout_accuracy"], 2 / 6)
        self.assertEqual(result["conditional_voting"], 1)
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["overall_voting"], 0.5)
        self.assertEqual(result["no_vote_questions"], 1)
        self.assertEqual(result["es_rate"], 1 / 6)
        self.assertEqual(result["completion_tokens"], {"online": 64, "warmup": 12, "total": 76})
        self.assertEqual(result["avg_completion_tokens"]["total"], 76 / 6)
        self.assertEqual(result["per_question"][1]["valid_votes"], 0)

    def test_no_coverage_is_null_not_nan(self):
        result = evaluate([record("a", 0)], qids=["a"], rollouts_per_question=1)
        self.assertIsNone(result["conditional_voting"])
        self.assertEqual(result["overall_voting"], 0)
        self.assertEqual(result["retained_accuracy"], 0)

    def test_pooled_and_question_ra_with_empty_retained_set(self):
        rows = [
            record("a", 0, "42", True),
            record("a", 1, finish_reason="early_stop"),
            record("a", 2, finish_reason="early_stop"),
            record("b", 0, "42", True),
            record("b", 1, "7"),
            record("b", 2),
            *[record("c", i, finish_reason="early_stop") for i in range(3)],
        ]
        result = evaluate(rows, qids=["a", "b", "c"], rollouts_per_question=3)
        self.assertEqual(result["retained_rollouts"], 4)
        self.assertEqual(result["retained_accuracy"], 0.5)
        self.assertAlmostEqual(result["mean_question_retained_accuracy"], 2 / 3)
        self.assertEqual(result["all_rollout_accuracy"], 2 / 9)
        self.assertEqual([q["retained_rollouts"] for q in result["per_question"]], [1, 3, 0])
        self.assertIsNone(result["per_question"][2]["retained_accuracy"])

    def test_all_early_stopped_ra_is_null(self):
        result = evaluate(
            [record("a", 0, finish_reason="early_stop")], qids=["a"], rollouts_per_question=1
        )
        self.assertEqual(result["retained_rollouts"], 0)
        self.assertIsNone(result["retained_accuracy"])
        self.assertIsNone(result["mean_question_retained_accuracy"])
        self.assertIsNone(result["per_question"][0]["retained_accuracy"])
        self.assertEqual(result["all_rollout_accuracy"], 0)

    def test_parseable_token_cap_answer_counts_for_ra_and_voting(self):
        rows = [
            record("a", 0, "42", True, finish_reason="length"),
            record("a", 1, finish_reason="length"),
            record("a", 2, finish_reason="early_stop"),
        ]
        result = evaluate(rows, qids=["a"], rollouts_per_question=3)
        self.assertEqual(result["retained_accuracy"], 0.5)
        self.assertEqual(result["all_rollout_accuracy"], 1 / 3)
        self.assertEqual(result["per_question"][0]["valid_votes"], 1)
        self.assertEqual(result["conditional_voting"], 1)
        self.assertEqual(result["coverage"], 1)
        self.assertEqual(result["overall_voting"], 1)

    def test_tie_uses_first_input_occurrence(self):
        rows = [record("a", 8, "7"), record("a", 2, "42", True)]
        result = evaluate(rows, qids=["a"], rollouts_per_question=2)
        self.assertEqual(result["per_question"][0]["prediction"], "7")
        self.assertEqual(result["overall_voting"], 0)

    def test_variable_budget_uses_actual_counts(self):
        rows = [record("a", 0, "42", True), record("b", 0), record("b", 1)]
        result = evaluate(rows, qids=["a", "b"], protocol="coverage_completion", warmup_tokens=6)
        self.assertEqual(result["total_rollouts"], 3)
        self.assertEqual(result["all_rollout_accuracy"], 1 / 3)
        self.assertEqual(result["retained_accuracy"], 1 / 3)
        self.assertEqual(result["mean_question_retained_accuracy"], 0.5)
        self.assertEqual(result["avg_completion_tokens"]["total"], 12)

    def test_mixed_or_unknown_record_protocol_is_rejected(self):
        for protocol in ("coverage_completion", "unknown"):
            rows = [record("a", 0), {**record("a", 1), "protocol": protocol}]
            with self.subTest(protocol=protocol), self.assertRaises(ValueError):
                evaluate(rows, qids=["a"], rollouts_per_question=2)

    def test_missing_or_extra_samples_are_not_silently_dropped(self):
        for rows in ([], [record("a", 0)], [record("a", i) for i in range(3)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                evaluate(rows, qids=["a"], rollouts_per_question=2)
        with self.assertRaises(ValueError):
            evaluate([record("a", 0)], qids=["a", "b"], protocol="coverage_completion")

    def test_reject_bad_record_metadata(self):
        base = record("a", 0)
        for change in (
            {"qid": "unknown"},
            {"completion_tokens": -1},
            {"completion_tokens": 1.5},
            {"sample_id": -1},
            {"sample_id": True},
            {"correct": "false"},
            {"finish_reason": "unknown"},
            {"prediction": ""},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                evaluate([{**base, **change}], qids=["a"], rollouts_per_question=1)
        with self.assertRaises(ValueError):
            evaluate([base, base], qids=["a"], rollouts_per_question=2)

    def test_reject_invalid_question_lists_and_protocols(self):
        for qids in ([], ["a", "a"], "a", [1]):
            with self.subTest(qids=qids), self.assertRaises(ValueError):
                evaluate([], qids=qids)
        for options in ({"protocol": "mixed"}, {"warmup_tokens": -1}, {"rollouts_per_question": 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                evaluate([], qids=["a"], **options)

    def test_early_stopped_or_invalid_answers_cannot_be_correct(self):
        rows = [
            record("a", 0, "42", True, finish_reason="early_stop"),
            record("a", 0, correct=True),
        ]
        for row in rows:
            with self.subTest(row=row), self.assertRaises(ValueError):
                evaluate([row], qids=["a"], rollouts_per_question=1)

    def test_only_retained_parseable_predictions_vote(self):
        rows = [
            record("a", 0, "42", finish_reason="early_stop"),
            record("a", 1, "7", finish_reason="length"),
            record("a", 2, finish_reason="length"),
        ]
        result = evaluate(rows, qids=["a"], rollouts_per_question=3)
        question = result["per_question"][0]
        self.assertEqual(question["valid_votes"], 1)
        self.assertEqual(question["prediction"], "7")
        self.assertEqual(result["coverage"], 1)
        self.assertEqual(result["conditional_voting"], 0)

    def test_same_answer_requires_consistent_judgment(self):
        with self.assertRaises(ValueError):
            evaluate(
                [record("a", 0, "42", True), record("a", 1, "42")],
                qids=["a"],
                rollouts_per_question=2,
            )


class GradingTests(unittest.TestCase):
    def test_last_box_and_exact_fraction(self):
        row = {**record("a", 0), "text": r"First \boxed{7}, finally \boxed{\frac{1}{2}}"}
        result = grade(row, "0.5")
        self.assertEqual(result["prediction"], "1/2")
        self.assertTrue(result["correct"])
        self.assertIsNone(row["prediction"])

    def test_explicit_final_answers(self):
        self.assertTrue(grade({**record("a", 0), "text": "Final Answer: 042."}, "42")["correct"])
        self.assertTrue(
            grade({**record("a", 0), "text": "Final answer: (b)."}, "B", "choice")["correct"]
        )
        self.assertTrue(grade({**record("a", 0), "text": r"\boxed{D}"}, "D", "choice")["correct"])

    def test_no_loose_number_or_letter_guess(self):
        cases = [
            ("We calculated 42", "42", "math"),
            ("A looks plausible; B also does.", "B", "choice"),
            (r"\boxed{42", "42", "math"),
            (r"\boxed{\sqrt{2}}", "2", "math"),
            (r"\boxed{1/0}", "2", "math"),
        ]
        for text, answer, task in cases:
            with self.subTest(text=text):
                result = grade({**record("a", 0), "text": text}, answer, task)
                self.assertIsNone(result["prediction"])
                self.assertFalse(result["correct"])

    def test_early_stopped_answer_is_excluded(self):
        result = grade({**record("a", 0, finish_reason="early_stop"), "text": r"\boxed{42}"}, "42")
        self.assertIsNone(result["prediction"])
        self.assertFalse(result["correct"])

    def test_token_cap_answers_are_graded_normally(self):
        for text, answer, task, prediction, correct in (
            (r"\boxed{42}", "42", "math", "42", True),
            ("Final Answer: 7", "42", "math", "7", False),
            ("unfinished 42", "42", "math", None, False),
            ("Final Answer: B", "B", "choice", "B", True),
        ):
            with self.subTest(text=text):
                result = grade(
                    {**record("a", 0, finish_reason="length"), "text": text}, answer, task
                )
                self.assertEqual(result["prediction"], prediction)
                self.assertEqual(result["correct"], correct)

    def test_external_judgments_are_explicit(self):
        row = {**record("a", 0, "external-answer-key", True), "text": "untrusted program"}
        self.assertEqual(grade(row, task="scored"), row)
        capped = {**row, "finish_reason": "length"}
        self.assertEqual(grade(capped, task="scored"), capped)
        with self.assertRaises(ValueError):
            grade({**row, "finish_reason": "early_stop"}, task="scored")
        with self.assertRaises(ValueError):
            grade({"finish_reason": "stop", "text": "untrusted program"}, task="scored")
        with self.assertRaises(ValueError):
            grade(record("a", 0), r"\sqrt{2}")


if __name__ == "__main__":
    unittest.main()
