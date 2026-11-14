"""Label-free calibration and complete-window stopping, without GPU dependencies."""

import math
import random
from collections import defaultdict, deque


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _validate_record(record):
    if not isinstance(record, dict):
        raise ValueError("each record must be a dictionary")
    if not isinstance(record.get("qid"), str) or not record["qid"]:
        raise ValueError("qid must be a nonempty string")
    if type(record.get("sample_id")) is not int or record["sample_id"] < 0:
        raise ValueError("sample_id must be a nonnegative integer")
    ids, logprobs = record.get("token_ids"), record.get("mean_logprobs")
    if not isinstance(ids, list) or not ids or not isinstance(logprobs, list):
        raise ValueError("token_ids and mean_logprobs must be nonempty lists")
    if len(ids) != len(logprobs):
        raise ValueError("token_ids and mean_logprobs must have equal lengths")
    if any(type(token) is not int or token < 0 for token in ids):
        raise ValueError("token_ids must contain nonnegative integers")
    if any(type(lp) not in (int, float) or not math.isfinite(lp) or lp > 0 for lp in logprobs):
        raise ValueError("mean_logprobs must contain finite, nonpositive numbers")


def score_record(record, token_weights, *, window_size=256, statistic="min_window"):
    """Score exact top-K mean log-probabilities after applying token weights.

    The default uses the minimum complete window; ``mean`` is an ablation.
    Records shorter than the window use their mean for calibration.
    Online stopping requires a complete window.
    """
    _validate_record(record)
    _positive_int(window_size, "window_size")
    if statistic not in ("mean", "min_window"):
        raise ValueError("statistic must be mean or min_window")
    return _score_record(record, token_weights, window_size, statistic)


def _score_record(record, token_weights, window_size, statistic):
    values = [
        -lp * token_weights.get(token, 1.0)
        for token, lp in zip(record["token_ids"], record["mean_logprobs"])
    ]
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("weighted confidence must be finite and nonnegative")
    if statistic == "mean" or len(values) < window_size:
        return sum(values) / len(values)
    window_sum = sum(values[:window_size])
    minimum = window_sum
    for index in range(window_size, len(values)):
        window_sum -= values[index - window_size]
        window_sum += values[index]
        minimum = min(minimum, window_sum)
    return minimum / window_size


def fit_calibration(
    records,
    *,
    window_size=256,
    topk=20,
    quantile=0.35,
    seed=42,
    weighted=True,
    statistic="min_window",
):
    """Fit token weights and a linear quantile on disjoint warm-up rollouts.

    Half the records fit weights; the remainder fit the threshold. The input
    ordering and seed determine the split. No labels or answers are read.
    Token weights count every occurrence within each weight-fitting trajectory.
    Thresholds use minimum-window scores by default; whole-trajectory ``mean``
    scores are retained only for the ablation.
    """
    _positive_int(window_size, "window_size")
    _positive_int(topk, "topk")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(quantile) not in (int, float) or not 0 < quantile < 1:
        raise ValueError("quantile must be in (0, 1)")
    if type(weighted) is not bool:
        raise ValueError("weighted must be a boolean")
    if statistic not in ("mean", "min_window"):
        raise ValueError("statistic must be mean or min_window")
    if not isinstance(records, list) or len(records) < 2:
        raise ValueError("calibration requires at least two warm-up records")
    seen = set()
    for record in records:
        _validate_record(record)
        identity = (record["qid"], record["sample_id"])
        if identity in seen:
            raise ValueError(f"duplicate warm-up rollout: {identity}")
        seen.add(identity)

    weight_indices = random.Random(seed).sample(range(len(records)), len(records) // 2)
    weight_set = set(weight_indices)
    threshold_indices = [i for i in range(len(records)) if i not in weight_set]
    totals, counts = defaultdict(float), defaultdict(int)
    if weighted:
        for index in weight_indices:
            ids = records[index]["token_ids"]
            length_weight = 1.0 + 1.0 / math.log1p(len(ids))
            for token in ids:
                totals[token] += length_weight
                counts[token] += 1
    token_weights = {token: total / counts[token] for token, total in totals.items()}
    scores = sorted(
        _score_record(records[i], token_weights, window_size, statistic) for i in threshold_indices
    )
    position = (len(scores) - 1) * quantile
    lower, upper = math.floor(position), math.ceil(position)
    fraction = position - lower
    threshold = scores[lower] * (1 - fraction) + scores[upper] * fraction
    return {
        "token_weights": token_weights,
        "threshold": threshold,
        "window_size": window_size,
        "topk": topk,
        "quantile": quantile,
        "seed": seed,
        "weighted": weighted,
        "statistic": statistic,
        "weight_indices": weight_indices,
        "threshold_indices": threshold_indices,
        "warmup_tokens": sum(len(record["token_ids"]) for record in records),
    }


class SlidingWindow:
    """Consume sampled tokens with their preceding distribution's confidence."""

    def __init__(self, window_size, threshold, token_weights=None):
        _positive_int(window_size, "window_size")
        if type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and nonnegative")
        weights = {} if token_weights is None else dict(token_weights)
        if any(
            type(token) is not int
            or token < 0
            or type(weight) not in (int, float)
            or not math.isfinite(weight)
            or weight <= 0
            for token, weight in weights.items()
        ):
            raise ValueError(
                "token weights must map nonnegative integer IDs to positive finite values"
            )
        self.window_size, self.threshold = window_size, float(threshold)
        self.token_weights = weights
        self.values = deque()
        self.total = 0.0
        self.stopped = False

    def update(self, token_id, confidence):
        """Update with a token ID and finite nonnegative confidence; return the stop flag."""
        if self.stopped:
            return True
        value = confidence * self.token_weights.get(token_id, 1.0)
        if len(self.values) == self.window_size:
            self.total -= self.values.popleft()
        self.values.append(value)
        self.total += value
        if len(self.values) == self.window_size:
            self.stopped = self.total / self.window_size < self.threshold
        return self.stopped
