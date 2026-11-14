"""Read local questions or prepare a pinned Hugging Face dataset as JSONL."""

import hashlib
import json
from pathlib import Path


def _questions(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("questions must be a nonempty list")
    result, seen = [], set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"question {index} must be an object")
        qid, prompt, answer = row.get("qid"), row.get("prompt"), row.get("answer", "")
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"question {index} needs a nonempty string qid")
        if qid in seen:
            raise ValueError(f"duplicate qid: {qid!r}")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"question {qid!r} needs a nonempty string prompt")
        if not isinstance(answer, str):
            raise ValueError(f"question {qid!r} answer must be a string")
        seen.add(qid)
        result.append({"qid": qid, "prompt": prompt, "answer": answer})
    return result


def load_questions(path):
    """Load JSONL or a JSON list; preserve prompt text and question order exactly.

    An absent answer becomes an empty string, suitable for external grading.
    Math/choice callers must require their reference answers separately.
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    if text.lstrip().startswith("["):
        rows = json.loads(text)
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return _questions(rows)


def prepare_dataset(
    dataset_id,
    output_path,
    *,
    split="train",
    revision=None,
    question_column="problem",
    answer_column="answer",
):
    """Save questions as JSONL with dataset revision metadata.

    Question text is preserved without adding a prompt template.
    """
    output = Path(output_path)
    sidecar = output.with_suffix(".metadata.json")
    if output.name.endswith(".metadata.json"):
        raise ValueError("output must not use the .metadata.json suffix")
    if output.exists() or sidecar.exists():
        raise FileExistsError("dataset or metadata output exists; choose a new path")
    if not all(
        isinstance(value, str) and value.strip()
        for value in (dataset_id, split, question_column, answer_column)
    ):
        raise ValueError("dataset, split, and column names must be nonempty strings")
    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi
    except ImportError as error:
        raise ImportError(
            "Dataset preparation requires: pip install datasets huggingface_hub"
        ) from error

    commit = HfApi().dataset_info(dataset_id, revision=revision).sha
    if not commit:
        raise ValueError("dataset repository did not return a fixed commit revision")
    source = load_dataset(dataset_id, split=split, revision=commit)
    for column in (question_column, answer_column):
        if column not in source.column_names:
            raise ValueError(f"missing dataset column {column!r}; available: {source.column_names}")
    id_column = next(
        (name for name in ("id", "qid", "problem_idx") if name in source.column_names), None
    )
    rows = []
    for index, row in enumerate(source):
        qid = row[id_column] if id_column else index
        if type(qid) not in (str, int):
            raise ValueError(f"row {index} has an invalid question ID")
        answer = row[answer_column]
        if answer is not None and type(answer) not in (str, int, float):
            raise ValueError(f"row {index} answer is not a scalar; prepare it explicitly")
        rows.append(
            {
                "qid": str(qid),
                "prompt": row[question_column],
                "answer": "" if answer is None else str(answer),
            }
        )
    rows = _questions(rows)
    payload = ("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n").encode(
        "utf-8"
    )
    metadata = {
        "dataset_id": dataset_id,
        "revision": commit,
        "requested_revision": revision,
        "split": split,
        "question_column": question_column,
        "answer_column": answer_column,
        "qid_source": id_column or "zero_based_row_index",
        "count": len(rows),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(payload)
    sidecar.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata
