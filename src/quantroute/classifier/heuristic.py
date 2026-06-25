"""Heuristic difficulty classifier (the near-free v0).

The whole point of the router is that classification must cost ~nothing - using a frontier
model to decide difficulty would defeat the purpose. This classifier is pure Python string
work (no model, no network), and it times itself so ``classifier_latency_ms`` can be reported
as the router's overhead.

It predicts, from the request alone:
  * ``task_type`` via keyword / structure rules, and
  * a ``difficulty`` score in [0, 1] (mapped to a tier) from length + content cues.

These predictions are deliberately imperfect - measuring how an imperfect classifier erodes
the cost savings (vs the oracle) is a Phase-1 result, not a bug.
"""

from __future__ import annotations

import re
import time

from quantroute.contracts import ClassifierOutput, DifficultyTier, EvalItem

# Tier cutoffs on the difficulty score.
_CUTOFFS = (0.25, 0.5, 0.75)

# Per-task difficulty prior (code/math skew harder; short factual QA skews trivial).
_TASK_PRIOR = {
    "code": 0.45,
    "reason": 0.45,
    "summarize": 0.35,
    "knowledge": 0.25,
    "qa": 0.15,
}

_CODE_RE = re.compile(r"\b(def |write a (python )?function|implement|returns?|```)", re.I)
_MC_RE = re.compile(r"which (of|one)|\bchoose\b|\boptions?\b", re.I)
_SUM_RE = re.compile(r"\bsummar(y|ize)\b|tl;dr", re.I)
_MATH_RE = re.compile(
    r"how many|how much|total|sum|per hour|per minute|perimeter|average|"
    r"\bcost\b|\bproduct\b|\d+\s*[\+\-\*/x]\s*\d+|####",
    re.I,
)
_DIGIT_RE = re.compile(r"\d")
_BIGNUM_RE = re.compile(r"\d{3,}")
_FRACDEC_RE = re.compile(r"\d+\s*/\s*\d+|\d+\.\d+")
_MULTISTEP_RE = re.compile(
    r"\bthen\b|\bafter\b|consecutive|\bboth\b|\bprove\b|\bderive\b|\bexplain\b|"
    r"\btrade-?offs?\b|step by step",
    re.I,
)


def _classify_task(item: EvalItem) -> str:
    text = item.prompt
    if _CODE_RE.search(text):
        return "code"
    if _SUM_RE.search(text):
        return "summarize"
    if item.choices or _MC_RE.search(text):
        return "knowledge"
    if _DIGIT_RE.search(text) and _MATH_RE.search(text):
        return "reason"
    return "qa"


def _difficulty_score(item: EvalItem, task_type: str) -> float:
    text = item.prompt
    word_count = len(text.split())

    length_score = min(word_count / 40.0, 1.0)
    score = _TASK_PRIOR.get(task_type, 0.2) + 0.3 * length_score

    if _BIGNUM_RE.search(text):
        score += 0.15
    if _FRACDEC_RE.search(text):
        score += 0.10
    if _MULTISTEP_RE.search(text):
        score += 0.10
    if word_count > 30:
        score += 0.10

    return max(0.0, min(score, 1.0))


def _score_to_tier(score: float) -> DifficultyTier:
    if score < _CUTOFFS[0]:
        return DifficultyTier.trivial
    if score < _CUTOFFS[1]:
        return DifficultyTier.easy
    if score < _CUTOFFS[2]:
        return DifficultyTier.medium
    return DifficultyTier.hard


def _confidence(score: float) -> float:
    """Higher when the score is far from a tier boundary, lower near a cutoff."""
    nearest = min(abs(score - c) for c in _CUTOFFS)
    # boundaries are 0.25 apart; clamp so a clear-cut score -> ~1.0
    return max(0.0, min(1.0, 0.4 + 4.0 * nearest))


class HeuristicClassifier:
    """Stateless, deterministic, near-zero-cost difficulty classifier."""

    def classify(self, item: EvalItem) -> ClassifierOutput:
        t0 = time.perf_counter()
        task_type = _classify_task(item)
        difficulty = _difficulty_score(item, task_type)
        tier = _score_to_tier(difficulty)
        confidence = _confidence(difficulty)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return ClassifierOutput(
            request_id=item.request_id,
            difficulty=difficulty,
            tier=tier,
            task_type=task_type,
            confidence=confidence,
            classifier_latency_ms=latency_ms,
        )
