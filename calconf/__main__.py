"""Small command-line interface; run `python -m calconf --help`."""

import argparse
import csv
import json
import sys
from pathlib import Path

from .core import fit_calibration
from .data import load_questions, prepare_dataset
from .evaluation import evaluate, grade
from .pipeline import load_config, read_jsonl, run


def demo():
    """Run calibration and evaluation on synthetic records."""
    warmup = [
        {
            "qid": str(i // 2),
            "sample_id": i % 2,
            "token_ids": [1, 2, 1, 3],
            "mean_logprobs": [-2 - i, -1 - i, -3 - i, -2 - i],
        }
        for i in range(4)
    ]
    calibration = fit_calibration(warmup, window_size=2, topk=2)
    records = [
        {
            "qid": "0",
            "sample_id": 0,
            "text": r"\boxed{2}",
            "completion_tokens": 4,
            "finish_reason": "stop",
        },
        {
            "qid": "0",
            "sample_id": 1,
            "text": "",
            "completion_tokens": 3,
            "finish_reason": "early_stop",
        },
        {
            "qid": "1",
            "sample_id": 0,
            "text": "unfinished",
            "completion_tokens": 5,
            "finish_reason": "length",
        },
        {
            "qid": "1",
            "sample_id": 1,
            "text": "unparseable",
            "completion_tokens": 4,
            "finish_reason": "stop",
        },
    ]
    graded = [grade(r, "2") for r in records]
    return {
        "synthetic_example": True,
        "threshold": calibration["threshold"],
        "metrics": evaluate(
            graded,
            qids=["0", "1"],
            rollouts_per_question=2,
            warmup_tokens=calibration["warmup_tokens"],
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="CalConf calibration, generation and evaluation")
    parser.add_argument(
        "--traceback", action="store_true", help="show the full traceback on failure"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="run a synthetic example without a GPU or downloads")
    prep = commands.add_parser("prepare", help="convert a pinned Hugging Face dataset to JSONL")
    prep.add_argument("--dataset", required=True)
    prep.add_argument("--output", required=True)
    prep.add_argument("--split", default="train")
    prep.add_argument("--revision")
    prep.add_argument("--question-column", default="problem")
    prep.add_argument("--answer-column", default="answer")
    inference = commands.add_parser(
        "run", help="run a fixed-budget experiment in a new output directory"
    )
    inference.add_argument("--config", required=True)
    inference.add_argument(
        "--dry-run", action="store_true", help="validate config/data and report the budget"
    )
    score = commands.add_parser("evaluate", help="grade/aggregate a complete evaluation JSONL")
    score.add_argument("--input", required=True)
    score.add_argument("--dataset", required=True)
    score.add_argument("--task", choices=("math", "choice", "scored"), default="math")
    score.add_argument("--rollouts", type=int, default=30)
    score.add_argument("--warmup-tokens", type=int, required=True)
    score.add_argument(
        "--protocol", choices=("fixed_budget", "coverage_completion"), default="fixed_budget"
    )
    summary = commands.add_parser("summarize", help="print a run's metrics as CSV")
    summary.add_argument("--run", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            result = demo()
        elif args.command == "prepare":
            result = prepare_dataset(
                args.dataset,
                args.output,
                split=args.split,
                revision=args.revision,
                question_column=args.question_column,
                answer_column=args.answer_column,
            )
        elif args.command == "run":
            result = run(load_config(args.config), dry_run=args.dry_run)
        elif args.command == "evaluate":
            questions = load_questions(args.dataset)
            answers = {q["qid"]: q["answer"] for q in questions}
            records = read_jsonl(args.input)
            for record in records:
                if record.get("qid") not in answers:
                    raise ValueError(f"unknown qid: {record.get('qid')!r}")
            records = [grade(r, answers[r["qid"]], args.task) for r in records]
            result = evaluate(
                records,
                qids=list(answers),
                rollouts_per_question=args.rollouts,
                warmup_tokens=args.warmup_tokens,
                protocol=args.protocol,
            )
        else:
            metrics = json.loads((Path(args.run) / "metrics.json").read_text(encoding="utf-8"))
            if not metrics:
                raise ValueError("no evaluated metrics; external grading may still be required")
            writer = csv.writer(sys.stdout)
            columns = (
                "retained_accuracy",
                "mean_question_retained_accuracy",
                "all_rollout_accuracy",
                "conditional_voting",
                "coverage",
                "overall_voting",
                "es_rate",
            )
            writer.writerow(["method", *columns, "online_tokens", "warmup_tokens", "total_tokens"])
            for method, row in metrics.items():
                writer.writerow(
                    [method]
                    + [row[k] for k in columns]
                    + [row["completion_tokens"][k] for k in ("online", "warmup", "total")]
                )
            return 0
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    except (ValueError, OSError, ImportError, RuntimeError) as error:
        if args.traceback:
            raise
        parser.exit(1, f"calconf: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
