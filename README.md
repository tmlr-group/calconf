# CalConf: Calibrated Confidence for Efficient Test-Time Reasoning

CalConf is a training-free proxy for efficient test-time reasoning. It learns a
length-calibrated token-weight map during warm-up calibration, uses weighted
sliding-window confidence for online early stopping, and aggregates retained
answers by majority voting.

## Quick start

Use Python 3.12. For inference, use Linux with an NVIDIA GPU:

```bash
python -m pip install -e '.[gpu,data]'
python -m calconf run --config configs/smoke.json
```

The GPU extra pins vLLM 0.13.0. The smoke test uses two synthetic questions,
four warm-up rollouts, and 12 evaluation rollouts capped at 128 tokens each.
Use `--dry-run` to check the budget, or put `--traceback` before `run` for debugging.

For the standard-library CPU demo and tests:

```bash
python -m pip install -e .
python -m calconf demo
python -m unittest discover -s tests
```

## Run CalConf

Prepare a UTF-8 JSONL file with unique question IDs:

```json
{"qid":"example-1","prompt":"What is 2 + 3? Put the final answer in \\boxed{}.","answer":"5"}
```

Or prepare [MathArena AIME 2025](https://huggingface.co/datasets/MathArena/aime_2025):

```bash
python -m calconf prepare --dataset MathArena/aime_2025 --output data/aime2025.jsonl
python -m calconf run --config configs/aime.json
python -m calconf summarize --run outputs/aime2025
```

`configs/aime.json` uses Qwen3-4B-Thinking-2507. Adjust model, data, and hardware
settings as needed; each run requires a new output directory.

Defaults follow the paper: 3 warm-up and 30 evaluation rollouts per question,
top-20 log-probabilities, window size 256, and quantile 0.35. Warm-up rollouts are
split equally to estimate the token-weight map and stopping threshold without
correctness labels. Token weights average contributions per occurrence. The
threshold is the quantile of minimum sliding-window scores; shorter rollouts use
their mean. Online inference stops when a complete window has `score < threshold`.

Methods are `full` (no early stopping), `unweighted` (unit token weights), and
`calconf`. `statistic: "mean"` selects the whole-trajectory-mean calibration ablation.
Runs save configuration, calibration parameters, rollout JSONL files, and metrics.

## Metrics and evaluation

- **Accuracy** (`retained_accuracy`): correct retained rollouts divided by all
  retained rollouts, pooled across questions.
- **Voting** (`conditional_voting`): majority-vote accuracy over problems with at
  least one parseable retained answer, computed separately for each method.
- **Avg Tokens**: generated tokens per evaluation rollout, including early stops.
  Online, warm-up, and total costs are reported separately; total charges warm-up once.
- **ES Rate** (`es_rate`): early-stopped rollouts divided by all evaluation rollouts.

Retained rollouts include naturally completed and token-capped responses.
Unparseable retained answers count as incorrect for Accuracy; each parseable
retained answer contributes one unweighted vote. Empty Accuracy or Voting
denominators return `null`. Outputs also include per-question mean accuracy,
coverage, and fixed-denominator Voting (`overall_voting`, no-vote problems incorrect).

To re-score, replace `N` with `warmup_completion_tokens` from `manifest.json`
(zero for Full):

```bash
python -m calconf evaluate --input outputs/aime2025/calconf.jsonl --dataset data/aime2025.jsonl --task math --rollouts 30 --warmup-tokens N
```

Use `--task scored` with externally graded `prediction` and boolean `correct`
fields for other tasks. `--protocol coverage_completion` accepts variable rollout counts.

## Citation

```bibtex
@inproceedings{jiang2026calconf,
  title = {{CalConf}: Calibrated Confidence for Efficient Test-Time Reasoning},
  author = {Jiang, Tangyu and Wang, Haodi and Zhu, Yuanbing and Du, Xiaojiang and Jia, Xiaohua and Han, Bo},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2026},
  url = {https://neurips.cc/virtual/2026/poster/149464}
}
```

See [CITATION.cff](CITATION.cff). Released under the [MIT License](LICENSE).
