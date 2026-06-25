"""Dataset loaders.

The bundled JSONL (data/eval_sample.jsonl) makes the whole pipeline run offline. Optional
Hugging Face loaders (behind the ``[data]`` extra) let you scale up to the real benchmark
mix (GSM8K / MMLU / HumanEval) once you move to a GPU. Both yield ``EvalItem`` objects, so
downstream code is identical.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional

from quantroute.contracts import EvalItem


def load_bundled(path: str | Path, limit: Optional[int] = None) -> list[EvalItem]:
    """Load eval items from a local JSONL file (one EvalItem per line)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Eval dataset not found: {p}")
    items: list[EvalItem] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(EvalItem.model_validate_json(line))
            if limit is not None and len(items) >= limit:
                break
    return items


def load_dataset(spec: dict) -> list[EvalItem]:
    """Dispatch on ``spec['source']`` ('bundled' | 'hf')."""
    source = spec.get("source", "bundled")
    limit = spec.get("limit")
    if source == "bundled":
        return load_bundled(spec["path"], limit=limit)
    if source == "hf":
        return load_hf(spec, limit=limit)
    raise ValueError(f"Unknown dataset source '{source}'")


def load_hf(spec: dict, limit: Optional[int] = None) -> list[EvalItem]:
    """Optional: build an EvalItem mix from Hugging Face datasets.

    Requires ``pip install -e '.[data]'``. ``spec['mix']`` is a list of
    ``{name, count, tier}`` selectors. Only a few canonical benchmarks are wired here as a
    starting point; extend as needed for the real eval.
    """
    try:
        from datasets import load_dataset as hf_load  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional path
        raise ImportError(
            "Hugging Face loading requires the optional dependency: "
            "pip install -e '.[data]'"
        ) from exc

    out: list[EvalItem] = []
    for sel in spec.get("mix", []):
        name = sel["name"]
        count = sel.get("count", 20)
        tier = sel.get("tier", "medium")
        out.extend(_load_hf_one(hf_load, name, count, tier))
        if limit is not None and len(out) >= limit:
            return out[:limit]
    return out if limit is None else out[:limit]


def _grade(value: float, cutoffs: tuple[float, float, float]) -> str:
    """Map a difficulty proxy to a tier given three ascending cutoffs."""
    if value < cutoffs[0]:
        return "trivial"
    if value < cutoffs[1]:
        return "easy"
    if value < cutoffs[2]:
        return "medium"
    return "hard"


def _load_hf_one(hf_load, name: str, count: int, tier: str) -> Iterable[EvalItem]:  # pragma: no cover
    # Graded per-item tiers (instead of one tier per source) give the difficulty signal the
    # learned classifier needs. ``tier`` from the selector is the fallback only.
    if name == "gsm8k":
        # namespaced repo id (datasets>=3 dropped the bare 'gsm8k' canonical name)
        ds = hf_load("openai/gsm8k", "main", split="test")
        for i, row in enumerate(ds.select(range(min(count, len(ds))))):
            ans = row["answer"].split("####")[-1].strip()
            # reasoning steps ~ number of calculator annotations <<...>>
            steps = row["answer"].count("<<")
            yield EvalItem(
                request_id=f"gsm8k-{i:04d}",
                prompt=row["question"] + " End your answer with '#### N'.",
                task_type="reason",
                difficulty_tier=_grade(steps, (2, 4, 6)),
                answer=ans,
            )
    elif name == "mmlu":
        ds = hf_load("cais/mmlu", "all", split="test")
        for i, row in enumerate(ds.select(range(min(count, len(ds))))):
            # longer questions tend to be harder
            qlen = len(row["question"].split())
            yield EvalItem(
                request_id=f"mmlu-{i:04d}",
                prompt=row["question"],
                task_type="knowledge",
                difficulty_tier=_grade(qlen, (15, 35, 60)),
                choices=list(row["choices"]),
                answer_index=int(row["answer"]),
            )
    elif name == "humaneval":
        ds = hf_load("openai/openai_humaneval", split="test")
        for i, row in enumerate(ds.select(range(min(count, len(ds))))):
            lines = row["prompt"].count("\n")
            yield EvalItem(
                request_id=f"humaneval-{i:04d}",
                prompt=row["prompt"],
                task_type="code",
                difficulty_tier=_grade(lines, (8, 14, 22)),
                entry_point=row["entry_point"],
                test_code=row["test"],
            )
    else:
        raise ValueError(f"No HF loader wired for '{name}'")
