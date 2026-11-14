"""One explicit, fixed-budget warm-up/generation/evaluation pipeline."""

import hashlib
import json
import math
import platform
import subprocess
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from .core import SlidingWindow, fit_calibration
from .evaluation import evaluate, grade


@dataclass
class Config:
    model: str
    input: str
    output: str
    methods: tuple = ("full", "unweighted", "calconf")
    task: str = "math"
    seed: int = 42
    warmup_rollouts: int = 3
    rollouts: int = 30
    temperature: float = 0.8
    top_p: float = 0.95
    max_tokens: int = 32768
    window_size: int = 256
    topk: int = 20
    quantile: float = 0.35
    statistic: str = "min_window"
    batch_size: int = 4
    tensor_parallel_size: int = 1
    max_model_len: int = 40960
    gpu_memory_utilization: float = 0.85
    model_revision: str | None = None
    system_prompt: str = ""
    trust_remote_code: bool = False
    enforce_eager: bool = False

    def __post_init__(self):
        for name in ("model", "input", "output"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a nonempty string")
        for name in (
            "warmup_rollouts",
            "rollouts",
            "max_tokens",
            "window_size",
            "topk",
            "batch_size",
            "tensor_parallel_size",
            "max_model_len",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**31:
            raise ValueError("seed must be an integer in [0, 2**31)")
        for name, low, high in (
            ("temperature", 0, math.inf),
            ("top_p", 0, 1),
            ("gpu_memory_utilization", 0, 1),
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{name} must be finite")
            if (val < low if name == "temperature" else val <= low) or val > high:
                raise ValueError(f"invalid {name}")
        if type(self.quantile) not in (int, float) or not 0 < self.quantile < 1:
            raise ValueError("quantile must be strictly between 0 and 1")
        if self.statistic not in ("mean", "min_window"):
            raise ValueError("statistic must be mean or min_window")
        if self.task not in ("math", "choice", "scored"):
            raise ValueError("task must be math, choice or scored")
        if not isinstance(self.methods, (list, tuple)) or not self.methods:
            raise ValueError("methods must be a nonempty list")
        if any(m not in ("full", "unweighted", "calconf") for m in self.methods) or len(
            set(self.methods)
        ) != len(self.methods):
            raise ValueError("methods must contain unique full/unweighted/calconf entries")
        if self.max_model_len <= self.max_tokens:
            raise ValueError("max_model_len must leave space for the input prompt")
        for name in ("trust_remote_code", "enforce_eager"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")


def load_config(path):
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("configuration must be a JSON object")
    unknown = set(values) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"unknown configuration keys: {', '.join(sorted(unknown))}")
    missing = {"model", "input", "output"} - values.keys()
    if missing:
        raise ValueError(f"missing configuration keys: {', '.join(sorted(missing))}")
    return Config(**values)


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def topk_mean_logprobs(completion, topk):
    """Ignore vLLM's extra sampled-token entry; preserve every token position."""
    values = completion.logprobs
    if values is None or len(values) != len(completion.token_ids):
        raise ValueError("vLLM returned missing or misaligned raw token logprobs")
    means = []
    for row in values:
        if not row or len(row) < topk:
            raise ValueError("vLLM returned fewer than the requested top-K probabilities")
        selected = sorted((float(v.logprob) for v in row.values()), reverse=True)[:topk]
        if any(not math.isfinite(v) or v > 1e-6 for v in selected):
            raise ValueError("non-finite or invalid raw log probabilities")
        means.append(math.fsum(selected) / topk)
    return means


def completion_record(completion, *, qid, sample_id, topk, eos_token_id, calibration=None):
    ids = list(completion.token_ids)
    means = topk_mean_logprobs(completion, topk)
    finish = completion.finish_reason
    if finish not in ("stop", "length"):
        raise ValueError(f"unexpected backend finish reason: {finish!r}")
    if calibration:
        window = SlidingWindow(
            calibration["window_size"], calibration["threshold"], calibration["token_weights"]
        )
        # The processor checks a sampled token at the *next* decoding step.
        # The last token has no next step, even if it would itself cross T.
        trigger = next(
            (i for i, (tid, lp) in enumerate(zip(ids[:-1], means[:-1])) if window.update(tid, -lp)),
            None,
        )
        if trigger is not None:
            if trigger != len(ids) - 2 or ids[-1] != eos_token_id or finish != "stop":
                raise RuntimeError("online stopping disagrees with raw-logprob replay; run invalid")
            finish = "early_stop"
    return {
        "qid": str(qid),
        "sample_id": sample_id,
        "text": completion.text,
        "token_ids": ids,
        "mean_logprobs": means,
        "completion_tokens": len(ids),
        "finish_reason": finish,
    }


def _source_hash():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(config, *, dry_run=False):
    from .data import load_questions

    questions = load_questions(config.input)
    if config.task != "scored" and any(q.get("answer") in (None, "") for q in questions):
        raise ValueError("math/choice evaluation requires an answer for every question")
    if config.task != "scored":
        for q in questions:
            grade({"finish_reason": "length", "text": ""}, q["answer"], config.task)
    needs_calibration = any(m != "full" for m in config.methods)
    if needs_calibration and len(questions) * config.warmup_rollouts < 2:
        raise ValueError("at least two warm-up rollouts are required")
    if dry_run:
        warmup = len(questions) * config.warmup_rollouts if needs_calibration else 0
        count = len(questions) * config.rollouts * len(config.methods)
        return {
            "questions": len(questions),
            "warmup_rollouts": warmup,
            "evaluation_rollouts_all_methods": count,
            "maximum_completion_tokens_all_methods": (warmup + count) * config.max_tokens,
        }
    output = Path(config.output)
    if output.exists():
        raise FileExistsError(f"output already exists: {output}; choose a fresh run directory")
    from vllm import LLM, SamplingParams

    from .processor import CalConfLogitsProcessor

    if version("vllm") != "0.13.0":
        raise RuntimeError("this backend requires vLLM 0.13.0; install calconf[gpu]")
    model_path = Path(config.model)
    revision = config.model_revision
    if not model_path.exists():
        from huggingface_hub import HfApi

        revision = HfApi().model_info(config.model, revision=revision).sha
    manifest = {
        "config": asdict(config),
        "model_revision": revision,
        "dataset_sha256": hashlib.sha256(Path(config.input).read_bytes()).hexdigest(),
        "question_ids": [q["qid"] for q in questions],
        "source_sha256": _source_hash(),
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("vllm", "torch", "transformers")},
        "protocol": "fixed_budget",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "seeds": "warmup: seed+i; evaluation: seed+1000000+i (same per method)",
    }
    sidecar = Path(config.input).with_suffix(".metadata.json")
    if sidecar.exists():
        manifest["dataset_source"] = json.loads(sidecar.read_text(encoding="utf-8"))
        if manifest["dataset_source"].get("sha256") != manifest["dataset_sha256"]:
            raise ValueError("dataset differs from its metadata hash; update its provenance first")
    if model_path.is_dir():
        manifest["local_model_config_sha256"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (model_path / "config.json", model_path / "tokenizer_config.json")
            if p.exists()
        }
    output.mkdir(parents=True)
    try:
        write_json(output / "manifest.json", manifest)
        import torch

        manifest["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        llm = LLM(
            model=config.model,
            revision=revision,
            tensor_parallel_size=config.tensor_parallel_size,
            dtype="bfloat16",
            max_model_len=config.max_model_len,
            max_num_seqs=config.batch_size,
            max_logprobs=config.topk,
            gpu_memory_utilization=config.gpu_memory_utilization,
            trust_remote_code=config.trust_remote_code,
            seed=config.seed,
            enforce_eager=config.enforce_eager,
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            disable_log_stats=True,
            logits_processors=[CalConfLogitsProcessor] if needs_calibration else [],
            logprobs_mode="raw_logprobs",
            generation_config="vllm",
        )
        tokenizer = llm.get_tokenizer()
        eos = tokenizer.eos_token_id
        if not isinstance(eos, int):
            raise ValueError("model tokenizer must define one EOS token ID")
        prompts = []
        for q in questions:
            messages = (
                [{"role": "system", "content": config.system_prompt}]
                if config.system_prompt
                else []
            )
            messages.append({"role": "user", "content": q["prompt"]})
            tokens = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True
            )
            if len(tokens) + config.max_tokens > config.max_model_len:
                raise ValueError(f"prompt {q['qid']} plus max_tokens exceeds max_model_len")
            prompts.append({"prompt_token_ids": tokens})
        manifest["prompt_sha256"] = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
        manifest["chat_template_sha256"] = hashlib.sha256(
            str(tokenizer.chat_template).encode()
        ).hexdigest()
        write_json(output / "manifest.json", manifest)

        def generate(count, path, phase_seed, calibration=None, method=None):
            records = []
            items = [(i, j) for i in range(len(questions)) for j in range(count)]
            extra = None
            if calibration:
                extra = {
                    "conf_threshold": calibration["threshold"],
                    "eos_token_id": eos,
                    "conf_group_size": config.window_size,
                    "conf_topk": config.topk,
                    "token_weights": calibration["token_weights"],
                }
            with path.open("x", encoding="utf-8") as handle:
                for start in range(0, len(items), config.batch_size):
                    batch = items[start : start + config.batch_size]
                    params = []
                    for qi, si in batch:
                        params.append(
                            SamplingParams(
                                temperature=config.temperature,
                                top_p=config.top_p,
                                max_tokens=config.max_tokens,
                                logprobs=config.topk,
                                seed=phase_seed + qi * count + si,
                                extra_args=extra,
                            )
                        )
                    results = llm.generate([prompts[i] for i, _ in batch], params, use_tqdm=False)
                    if len(results) != len(batch):
                        raise RuntimeError("backend returned an incomplete batch")
                    for result, (qi, si) in zip(results, batch):
                        if len(result.outputs) != 1:
                            raise RuntimeError("expected exactly one completion per request")
                        record = completion_record(
                            result.outputs[0],
                            qid=questions[qi]["qid"],
                            sample_id=si,
                            topk=config.topk,
                            eos_token_id=eos,
                            calibration=calibration,
                        )
                        record["seed"] = phase_seed + qi * count + si
                        record["protocol"] = "fixed_budget"
                        record["phase"] = "evaluation" if method else "warmup"
                        if method:
                            record["method"] = method
                            if config.task != "scored":
                                record = grade(record, questions[qi]["answer"], config.task)
                        handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                        handle.flush()
                        records.append(
                            record
                            if not method
                            else {
                                k: v
                                for k, v in record.items()
                                if k not in ("text", "token_ids", "mean_logprobs")
                            }
                        )
                    print(
                        f"{path.stem}: {min(start + len(batch), len(items))}/{len(items)}",
                        flush=True,
                    )
            return records

        warmup = (
            generate(config.warmup_rollouts, output / "warmup.jsonl", config.seed)
            if needs_calibration
            else []
        )
        warmup_cost = sum(r["completion_tokens"] for r in warmup)
        summaries = {}
        for method in config.methods:
            calibration = None
            if method != "full":
                calibration = fit_calibration(
                    warmup,
                    window_size=config.window_size,
                    topk=config.topk,
                    quantile=config.quantile,
                    seed=config.seed,
                    weighted=method == "calconf",
                    statistic=config.statistic,
                )
                write_json(output / f"{method}_calibration.json", calibration)
            records = generate(
                config.rollouts,
                output / f"{method}.jsonl",
                config.seed + 1_000_000,
                calibration,
                method,
            )
            if config.task != "scored":
                summaries[method] = evaluate(
                    records,
                    qids=manifest["question_ids"],
                    rollouts_per_question=config.rollouts,
                    warmup_tokens=warmup_cost if calibration else 0,
                )
        write_json(output / "metrics.json", summaries)
        manifest["status"] = "complete"
        manifest["evaluation_status"] = (
            "awaiting_external_grading" if config.task == "scored" else "complete"
        )
        manifest["warmup_completion_tokens"] = warmup_cost
        manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error_type"] = type(error).__name__
        raise
    finally:
        write_json(output / "manifest.json", manifest)
    return summaries
