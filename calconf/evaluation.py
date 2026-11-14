"""Numeric and choice-answer grading, voting, and aggregation of external scores."""

import re
from collections import Counter
from fractions import Fraction


def _final_answer(text):
    """Read the last boxed or Final Answer marker."""
    candidates = []
    for match in re.finditer(r"\\boxed\s*\{", text):
        start, depth = match.end(), 1
        for end in range(start, len(text)):
            depth += (text[end] == "{") - (text[end] == "}")
            if depth == 0:
                candidates.append((match.start(), text[start:end]))
                break
        else:
            candidates.append((match.start(), None))
    for match in re.finditer(r"\bfinal\s+answer\b\s*[*:=]*\s*(?:is\s+)?([^\r\n]*)", text, re.I):
        candidates.append((match.start(), match.group(1)))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def _number(value):
    if value is None:
        return None
    value = str(value).strip().strip("$ ").rstrip(".").strip()
    latex = re.fullmatch(r"\\(?:d?frac)\s*\{([+-]?\d+)\}\s*\{([+-]?\d+)\}", value)
    if latex:
        value = f"{latex[1]}/{latex[2]}"
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:/[+-]?\d+)?", value):
        return None
    try:
        return str(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return None


def _choice(value):
    if value is None:
        return None
    value = str(value).strip().strip("$ ")
    match = re.fullmatch(r"\(?([A-D])\)?[.]?", value, re.I)
    return match[1].upper() if match else None


def _judgment(record):
    prediction, correct = record.get("prediction"), record.get("correct")
    if prediction is not None and (not isinstance(prediction, str) or not prediction.strip()):
        raise ValueError("prediction must be a nonempty string or null")
    if type(correct) is not bool:
        raise ValueError("correct must be an explicit boolean")
    eligible = record.get("finish_reason") in {"stop", "length"} and prediction is not None
    if correct and not eligible:
        raise ValueError("early-stopped or unparseable responses cannot be correct")
    return prediction, correct, eligible


def grade(record, answer=None, task="math"):
    """Grade retained responses, including those that reach the token cap.

    ``math`` uses exact numeric equality (including fractions), ``choice`` uses
    A-D. Both require a boxed/Final Answer marker. ``scored`` requires external
    judgments and canonical answer keys.
    Each retained response with a parseable answer contributes one vote.
    """
    if task not in {"math", "choice", "scored"}:
        raise ValueError("task must be math, choice, or scored")
    if record.get("finish_reason") not in {"stop", "length", "early_stop"}:
        raise ValueError("unknown finish_reason")
    result = dict(record)
    if task == "scored":
        _judgment(result)
        return result
    normalize = _number if task == "math" else _choice
    gold = normalize(answer)
    if gold is None:
        raise ValueError("unsupported reference answer; use externally judged scored records")
    text = record.get("text", "")
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    prediction = normalize(_final_answer(text)) if record["finish_reason"] != "early_stop" else None
    result.update(prediction=prediction, correct=prediction is not None and prediction == gold)
    return result


def evaluate(records, *, qids, rollouts_per_question=30, warmup_tokens=0, protocol="fixed_budget"):
    """Report pooled and mean per-question retained accuracy (RA).

    Fixed budget requires exactly the requested number of distinct samples per
    question. Coverage completion accepts variable positive counts and uses the
    actual rollout count for all-rollout accuracy and token normalization.
    Retained means not early-stopped; unparseable retained responses count as
    incorrect. Mean per-question RA excludes questions with no retained rollouts.
    Empty RA denominators return None. Retained, parseable answers vote.
    Ties follow first occurrence in input order.
    The entire warm-up cost is charged once. Prompt tokens are not included.
    """
    if protocol not in {"fixed_budget", "coverage_completion"}:
        raise ValueError("unknown protocol")
    if type(rollouts_per_question) is not int or rollouts_per_question <= 0:
        raise ValueError("rollouts_per_question must be a positive integer")
    if type(warmup_tokens) is not int or warmup_tokens < 0:
        raise ValueError("warmup_tokens must be a nonnegative integer")
    if isinstance(qids, str):
        raise ValueError("qids must be a sequence of distinct question IDs")
    qids = list(qids)
    if not qids or any(not isinstance(qid, str) or not qid for qid in qids):
        raise ValueError("qids must contain nonempty strings")
    if len(set(qids)) != len(qids):
        raise ValueError("duplicate question ID")
    groups = {qid: [] for qid in qids}
    seen = set()
    online_tokens = early_stops = rollout_correct = 0
    for record in records:
        if record.get("protocol", protocol) != protocol:
            raise ValueError("record protocol disagrees with evaluation protocol")
        qid, sample_id = record.get("qid"), record.get("sample_id")
        if not isinstance(qid, str) or qid not in groups:
            raise ValueError(f"unknown qid: {qid!r}")
        if type(sample_id) is not int or sample_id < 0:
            raise ValueError("sample_id must be a nonnegative integer")
        if (qid, sample_id) in seen:
            raise ValueError(f"duplicate sample: {qid}, {sample_id}")
        seen.add((qid, sample_id))
        tokens = record.get("completion_tokens")
        if type(tokens) is not int or tokens < 0:
            raise ValueError("completion_tokens must be a nonnegative integer")
        reason = record.get("finish_reason")
        if reason not in {"stop", "length", "early_stop"}:
            raise ValueError("unknown finish_reason")
        prediction, correct, eligible = _judgment(record)
        groups[qid].append((prediction, correct, eligible, tokens, reason != "early_stop"))
        online_tokens += tokens
        early_stops += reason == "early_stop"
        rollout_correct += correct

    per_question = []
    for qid, group in groups.items():
        count = len(group)
        if not count or (protocol == "fixed_budget" and count != rollouts_per_question):
            raise ValueError(
                f"qid {qid!r}: got {count} samples; expected "
                + (str(rollouts_per_question) if protocol == "fixed_budget" else "at least one")
            )
        votes = Counter()
        judgments = {}
        for prediction, correct, eligible, _, _ in group:
            if eligible:
                if prediction in judgments and judgments[prediction] != correct:
                    raise ValueError(
                        f"inconsistent correctness for qid {qid!r}, answer {prediction!r}"
                    )
                judgments[prediction] = correct
                votes[prediction] += 1
        majority = votes.most_common(1)[0][0] if votes else None
        retained = sum(item[4] for item in group)
        correct = sum(item[1] for item in group)
        per_question.append(
            {
                "qid": qid,
                "rollouts": count,
                "valid_votes": sum(votes.values()),
                "prediction": majority,
                "correct": judgments.get(majority, False),
                "correct_rollouts": correct,
                "retained_rollouts": retained,
                "retained_accuracy": correct / retained if retained else None,
                "completion_tokens": sum(item[3] for item in group),
            }
        )
    total = len(seen)
    retained = total - early_stops
    question_ra = [
        item["retained_accuracy"] for item in per_question if item["retained_accuracy"] is not None
    ]
    covered = sum(item["valid_votes"] > 0 for item in per_question)
    voted_correct = sum(item["correct"] for item in per_question)
    costs = {
        "online": online_tokens,
        "warmup": warmup_tokens,
        "total": online_tokens + warmup_tokens,
    }
    return {
        "protocol": protocol,
        "total_questions": len(qids),
        "covered_questions": covered,
        "no_vote_questions": len(qids) - covered,
        "correct_questions": voted_correct,
        "total_rollouts": total,
        "correct_rollouts": rollout_correct,
        "retained_rollouts": retained,
        "retained_accuracy": rollout_correct / retained if retained else None,
        "mean_question_retained_accuracy": sum(question_ra) / len(question_ra)
        if question_ra
        else None,
        "all_rollout_accuracy": rollout_correct / total,
        "conditional_voting": voted_correct / covered if covered else None,
        "coverage": covered / len(qids),
        "overall_voting": voted_correct / len(qids),
        "early_stopped_rollouts": early_stops,
        "es_rate": early_stops / total,
        "completion_tokens": costs,
        "avg_completion_tokens": {key: value / total for key, value in costs.items()},
        "per_question": per_question,
    }
