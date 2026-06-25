"""Scorers - turn a lane's raw output into a quality score in [0, 1].

Each scorer answers: "is this output good enough for this prompt?". Phase 0 uses the result
both to fill the cost-quality table and to derive per-prompt 'good-enough' labels.

Two execution paths:
  * MockBackend supplies a privileged ``sim_correct`` on the response, so ``score_response``
    short-circuits to that (no real text to parse offline).
  * Real backends leave ``sim_correct`` None, so the registered scorer parses
    ``response.output`` against the ``EvalItem`` targets.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Optional

from quantroute.contracts import EvalItem, LaneResponse

# A scorer maps (item, output_text) -> score in [0, 1].
Scorer = Callable[[EvalItem, str], float]

_PUNCT = re.compile(r"[^\w\s]")
_WS = re.compile(r"\s+")


def _normalize(text: str) -> str:
    text = text.strip().lower()
    text = _PUNCT.sub(" ", text)
    text = _WS.sub(" ", text).strip()
    # drop a few common leading articles for robustness
    for article in ("the ", "a ", "an "):
        if text.startswith(article):
            text = text[len(article):]
    return text


def exact_match(item: EvalItem, output: str) -> float:
    """1.0 if the reference answer matches (or is contained in) the output, else 0.0."""
    if item.answer is None:
        raise ValueError(f"exact_match needs item.answer for {item.request_id}")
    gold = _normalize(item.answer)
    pred = _normalize(output)
    if not gold:
        return 0.0
    return 1.0 if (pred == gold or gold in pred) else 0.0


_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def _extract_number(text: str) -> Optional[float]:
    # Prefer a value after a '####' marker (GSM8K convention), else the last number seen.
    if "####" in text:
        tail = text.split("####")[-1]
        m = _NUM.search(tail)
        if m:
            return _to_float(m.group())
    nums = _NUM.findall(text)
    return _to_float(nums[-1]) if nums else None


def _to_float(s: str) -> Optional[float]:
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def numeric_match(item: EvalItem, output: str) -> float:
    """1.0 if the numeric answer extracted from the output equals the reference."""
    if item.answer is None:
        raise ValueError(f"numeric_match needs item.answer for {item.request_id}")
    gold = _to_float(item.answer)
    pred = _extract_number(output)
    if gold is None or pred is None:
        return 0.0
    return 1.0 if abs(gold - pred) < 1e-6 else 0.0


_LETTER = re.compile(r"\b([A-D])\b")


def multiple_choice(item: EvalItem, output: str) -> float:
    """1.0 if the output selects the correct option (by letter or by choice text)."""
    if item.choices is None or item.answer_index is None:
        raise ValueError(f"multiple_choice needs choices/answer_index for {item.request_id}")
    correct_text = _normalize(item.choices[item.answer_index])
    norm_out = _normalize(output)

    # 1) explicit letter answer (A/B/C/D) anywhere in the (original) output
    m = _LETTER.search(output.upper())
    if m:
        idx = ord(m.group(1)) - ord("A")
        if 0 <= idx < len(item.choices):
            return 1.0 if idx == item.answer_index else 0.0

    # 2) the correct choice text appears and no other choice text dominates
    if correct_text and correct_text in norm_out:
        others = [
            _normalize(c)
            for i, c in enumerate(item.choices)
            if i != item.answer_index and _normalize(c) and _normalize(c) in norm_out
        ]
        return 1.0 if not others else 0.0
    return 0.0


_CODE_FENCE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _extract_code(output: str) -> str:
    fences = _CODE_FENCE.findall(output)
    if fences:
        return "\n\n".join(block.strip() for block in fences)
    return output


def code_exec(item: EvalItem, output: str, *, timeout_s: float = 10.0) -> float:
    """Run the candidate code plus the item's unit tests in a subprocess. 1.0 iff tests pass.

    Sandboxing here is lightweight (a separate, timeout-bounded interpreter process). On a
    shared/CI box, run the profiler inside a container or restricted user for real isolation.
    """
    if not item.test_code:
        raise ValueError(f"code_exec needs item.test_code for {item.request_id}")
    code = _extract_code(output)
    program = f"{code}\n\n# --- tests ---\n{item.test_code}\n"
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "candidate.py"
        script.write_text(program, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True,
                timeout=timeout_s,
                cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return 0.0
        return 1.0 if proc.returncode == 0 else 0.0


def llm_judge(item: EvalItem, output: str, *, judge: Optional[Callable[[EvalItem, str], float]] = None) -> float:
    """Open-ended scoring via an LLM judge.

    Offline (MockBackend) this is never reached because ``sim_correct`` short-circuits. For
    real runs, pass a ``judge`` callable (e.g. an OpenAICompatBackend wrapper) that returns a
    score in [0, 1].
    """
    if judge is None:
        raise RuntimeError(
            "llm_judge requires a judge callable; for offline mock runs the simulated "
            "correctness signal is used instead."
        )
    return float(judge(item, output))


_REGISTRY: dict[str, Scorer] = {
    "exact_match": exact_match,
    "numeric_match": numeric_match,
    "multiple_choice": multiple_choice,
    "code_exec": code_exec,
    "llm_judge": llm_judge,
}


def get_scorer(name: str) -> Scorer:
    if name not in _REGISTRY:
        raise ValueError(f"Unknown scorer '{name}'. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def score_response(
    item: EvalItem,
    response: LaneResponse,
    scorer_name: str,
    *,
    tau: float = 0.5,
) -> tuple[float, bool]:
    """Return (score, correct). Uses the mock privileged signal when present.

    ``correct`` is ``score >= tau`` (with the mock signal mapping directly to 1.0/0.0).
    """
    if response.sim_correct is not None:
        score = 1.0 if response.sim_correct else 0.0
    else:
        score = get_scorer(scorer_name)(item, response.output)
    return score, (score >= tau)
