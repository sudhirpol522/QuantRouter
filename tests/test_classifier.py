"""Tests for the heuristic difficulty classifier."""

from quantroute.classifier import HeuristicClassifier
from quantroute.contracts import EvalItem


def _item(prompt, **kw) -> EvalItem:
    base = dict(request_id="r", prompt=prompt, task_type="qa", difficulty_tier="easy")
    base.update(kw)
    return EvalItem(**base)


def test_task_type_detection():
    clf = HeuristicClassifier()
    assert clf.classify(_item("Write a Python function add(a, b) that returns a+b.")).task_type == "code"
    assert clf.classify(_item("Summarize in one sentence: the cat sat.")).task_type == "summarize"
    assert clf.classify(
        _item("Which planet is red?", choices=["Mars", "Venus"], answer_index=0)
    ).task_type == "knowledge"
    assert clf.classify(_item("A train goes 60 mph for 2 hours. How many miles total?")).task_type == "reason"
    assert clf.classify(_item("What is the capital of France?")).task_type == "qa"


def test_latency_is_measured_and_nonnegative():
    co = HeuristicClassifier().classify(_item("What is 2+2?"))
    assert co.classifier_latency_ms >= 0.0
    # heuristic is pure string work -> should be sub-millisecond, certainly < 50ms
    assert co.classifier_latency_ms < 50.0


def test_short_factual_is_easier_than_long_multistep():
    clf = HeuristicClassifier()
    easy = clf.classify(_item("What is 2 + 2?"))
    hard = clf.classify(
        _item(
            "A tank is filled by pipe A in 6 hours and drained by pipe B in 9 hours. "
            "If both are open, then after some time how many hours to fill it? Explain step by step."
        )
    )
    assert easy.difficulty < hard.difficulty


def test_output_ranges_valid():
    co = HeuristicClassifier().classify(_item("Prove Fermat's last theorem in detail with 1234 steps."))
    assert 0.0 <= co.difficulty <= 1.0
    assert 0.0 <= co.confidence <= 1.0
    assert co.tier.value in {"trivial", "easy", "medium", "hard"}
