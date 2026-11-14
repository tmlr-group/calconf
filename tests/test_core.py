import copy
import importlib.util
import math
import unittest

from calconf.core import SlidingWindow, fit_calibration, score_record


def record(sample_id, ids, confidences):
    return {
        "qid": "q",
        "sample_id": sample_id,
        "token_ids": ids,
        "mean_logprobs": [-value for value in confidences],
    }


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            record(0, [1, 1, 2], [2, 3, 4]),
            record(1, [2], [5]),
            record(2, [1, 2], [2, 6]),
            record(3, [1, 3], [7, 9]),
        ]

    def test_hand_computed_weights_and_quantile(self):
        fitted = fit_calibration(self.records, seed=42, quantile=0.35, statistic="mean")
        # random.Random(42).sample(range(4), 2) selects [0, 3].
        a, b = 1 + 1 / math.log(4), 1 + 1 / math.log(3)
        weights = {1: (2 * a + b) / 3, 2: a, 3: b}
        self.assertEqual(fitted["weight_indices"], [0, 3])
        self.assertEqual(fitted["threshold_indices"], [1, 2])
        self.assertEqual(fitted["token_weights"].keys(), weights.keys())
        for token, expected in weights.items():
            self.assertAlmostEqual(fitted["token_weights"][token], expected)
        low, high = sorted([5 * a, (2 * weights[1] + 6 * a) / 2])
        self.assertAlmostEqual(fitted["threshold"], 0.65 * low + 0.35 * high)
        self.assertEqual(fitted["warmup_tokens"], 8)

    def test_labels_are_ignored_and_split_is_reproducible(self):
        fitted = fit_calibration(self.records)
        changed = copy.deepcopy(self.records)
        for item in changed:
            item.update(answer="wrong", correct=False, label=1)
        self.assertEqual(fitted, fit_calibration(changed))
        self.assertEqual(fitted, fit_calibration(self.records))
        self.assertFalse(set(fitted["weight_indices"]) & set(fitted["threshold_indices"]))
        self.assertEqual(
            sorted(fitted["weight_indices"] + fitted["threshold_indices"]),
            list(range(len(self.records))),
        )

    def test_unweighted_and_smallest_split(self):
        fitted = fit_calibration(self.records[:2], weighted=False)
        self.assertEqual(fitted["token_weights"], {})
        self.assertEqual(fitted["threshold"], 5)
        self.assertEqual(len(fitted["weight_indices"]), 1)
        self.assertEqual(len(fitted["threshold_indices"]), 1)

    def test_mean_and_window_scores(self):
        item = record(0, [1, 2, 1, 2], [4, 6, 2, 8])
        self.assertEqual(score_record(item, {1: 2}, statistic="mean"), 6.5)
        self.assertEqual(score_record(item, {1: 2}, window_size=2, statistic="min_window"), 5)
        self.assertEqual(score_record(item, {}, window_size=8, statistic="min_window"), 5)
        self.assertEqual(score_record(item, {}, window_size=1, statistic="min_window"), 2)

    def test_default_uses_minimum_window_and_occurrence_weights(self):
        records = [record(i, [1, 1, 2, 3], [1, 1, 9, 9]) for i in range(4)]
        fitted = fit_calibration(records, window_size=2)
        self.assertEqual(fitted["statistic"], "min_window")
        self.assertEqual(fitted, fit_calibration(records, window_size=2, statistic="min_window"))
        self.assertLess(
            fitted["threshold"],
            fit_calibration(records, window_size=2, statistic="mean")["threshold"],
        )
        self.assertEqual(score_record(records[0], {}, window_size=2), 1)

    def test_invalid_records_fail_instead_of_misaligning_tokens(self):
        for key, value in [
            ("token_ids", []),
            ("token_ids", [1]),
            ("token_ids", [1, 1, -2]),
            ("mean_logprobs", [-1, float("nan"), -3]),
            ("mean_logprobs", [-1, float("inf"), -3]),
            ("mean_logprobs", [-1, 1, -3]),
            ("qid", ""),
            ("sample_id", True),
        ]:
            with self.subTest(key=key, value=value):
                bad = copy.deepcopy(self.records)
                bad[0][key] = value
                with self.assertRaises(ValueError):
                    fit_calibration(bad)
                with self.assertRaises(ValueError):
                    score_record(bad[0], {})
        for records in [[], self.records[:1], [self.records[0], self.records[0]]]:
            with self.assertRaises(ValueError):
                fit_calibration(records)

    def test_invalid_settings(self):
        for kwargs in [
            {"quantile": 0},
            {"quantile": 1},
            {"quantile": float("nan")},
            {"window_size": 0},
            {"topk": True},
            {"seed": -1},
            {"statistic": "unknown"},
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                fit_calibration(self.records, **kwargs)


class WindowTests(unittest.TestCase):
    def test_complete_window_and_sampled_token_weight(self):
        window = SlidingWindow(2, 3, {7: 2})
        self.assertFalse(window.update(7, 2))  # weighted value 4
        self.assertFalse(window.update(8, 2))  # mean 3; strict <
        self.assertTrue(window.update(8, 2))  # mean 2
        self.assertTrue(window.update(8, 100))  # stopping is sticky

    def test_window_one_and_strict_threshold(self):
        window = SlidingWindow(1, 2)
        self.assertFalse(window.update(0, 3))
        self.assertFalse(window.update(0, 2))
        self.assertTrue(window.update(0, 1))

    def test_no_stop_on_short_prefix_or_future_token(self):
        window = SlidingWindow(3, 100)
        self.assertFalse(window.update(0, 1))
        self.assertFalse(window.update(0, 1))
        self.assertTrue(window.update(0, 1))

    def test_invalid_window_settings(self):
        for args in [(0, 1), (1, float("nan")), (1, -1), (1, 1, {0: -1})]:
            with self.assertRaises(ValueError):
                SlidingWindow(*args)


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("vllm"),
    "requires the optional torch/vLLM runtime",
)
class ProcessorTests(unittest.TestCase):
    def setUp(self):
        import torch
        from vllm import SamplingParams
        from vllm.v1.sample.logits_processor import BatchUpdate, MoveDirectionality

        from calconf.processor import CalConfLogitsProcessor

        self.torch, self.Params = torch, SamplingParams
        self.Update, self.Move = BatchUpdate, MoveDirectionality
        self.processor = CalConfLogitsProcessor(None, torch.device("cpu"), False)

    def add(self, index, output_ids, window_size=2, threshold=100):
        params = self.Params(
            extra_args={
                "conf_threshold": threshold,
                "eos_token_id": 0,
                "conf_group_size": window_size,
                "conf_topk": 2,
            }
        )
        self.processor.update_state(
            self.Update(index + 1, [], [(index, params, [], output_ids)], [])
        )
        return params

    def test_alignment_and_complete_window(self):
        ids = []
        self.add(0, ids)
        logits = self.torch.tensor([[1.0, 2.0, 3.0]])
        for token_count in range(3):
            result = self.processor.apply(logits.clone())
            if token_count < 2:
                self.assertTrue(self.torch.equal(result, logits))
                ids.append(1)
            else:
                self.assertEqual(result[0, 0].item(), 0.0)
                self.assertTrue(self.torch.isneginf(result[0, 1:]).all())

    def test_window_one_and_log_softmax_underflow(self):
        ids = []
        self.add(0, ids, window_size=1, threshold=1e9)
        logits = self.torch.tensor([[10000.0, -10000.0, -20000.0]])
        self.processor.apply(logits.clone())
        self.assertEqual(self.processor.requests[0]["previous_confidence"], 10000.0)
        ids.append(1)
        result = self.processor.apply(logits.clone())
        self.assertTrue(self.torch.isneginf(result[0, 1:]).all())

    def test_remove_then_add_reuses_row(self):
        ids = []
        params = self.add(0, ids)
        self.processor.apply(self.torch.zeros(1, 3))
        replacement = []
        self.processor.update_state(self.Update(1, [0], [(0, params, [], replacement)], []))
        self.assertIs(self.processor.requests[0]["output_ids"], replacement)
        self.assertIsNone(self.processor.requests[0]["previous_confidence"])

    def test_swap_and_one_way_move_preserve_state(self):
        self.add(0, [])
        self.add(1, [])
        first, second = self.processor.requests[0], self.processor.requests[1]
        self.processor.update_state(self.Update(2, [], [], [(0, 1, self.Move.SWAP)]))
        self.assertIs(self.processor.requests[0], second)
        self.assertIs(self.processor.requests[1], first)
        self.processor.update_state(self.Update(1, [], [], [(1, 0, self.Move.UNIDIRECTIONAL)]))
        self.assertIs(self.processor.requests[0], first)
        self.assertNotIn(1, self.processor.requests)

    def test_resumed_or_skipped_tokens_fail(self):
        with self.assertRaisesRegex(RuntimeError, "preemption"):
            self.add(0, [1])
        ids = []
        self.add(0, ids)
        self.processor.apply(self.torch.zeros(1, 3))
        ids.extend([1, 2])
        with self.assertRaisesRegex(RuntimeError, "one sampled token"):
            self.processor.apply(self.torch.zeros(1, 3))


if __name__ == "__main__":
    unittest.main()
