"""Tests for the judge and the sampling policy."""

from quantroute.contracts import ClassifierOutput, EvalItem, ProfileRecord
from quantroute.judge.mock import MockJudge
from quantroute.judge.sampling import SamplingPolicy


def _item(rid="r") -> EvalItem:
    return EvalItem(request_id=rid, prompt="p", task_type="qa", difficulty_tier="easy")


def _rec(rid="r", lane="L", score=1.0) -> ProfileRecord:
    return ProfileRecord(
        request_id=rid, lane=lane, task_type="qa", difficulty_tier="easy",
        output="o", latency_ms=10.0, cost=0.1, score=score, correct=score >= 0.5,
    )


def test_perfect_judge_reports_truth():
    j = MockJudge(accuracy=1.0, good_threshold=0.5)
    good = j.verify(_item(), _rec(score=1.0))
    bad = j.verify(_item(), _rec(score=0.0))
    assert good.verdict_good is True and good.judged_quality == 1.0
    assert bad.verdict_good is False
    assert good.judge_cost == j.cost and good.judge_latency_ms == j.latency_ms


def test_always_wrong_judge_flips():
    j = MockJudge(accuracy=0.0, good_threshold=0.5)
    res = j.verify(_item(), _rec(score=1.0))
    assert res.verdict_good is False  # truth is good, but judge flips


def test_judge_is_deterministic():
    j = MockJudge(accuracy=0.7, seed=3)
    a = j.verify(_item("x"), _rec("x")).verdict_good
    b = j.verify(_item("x"), _rec("x")).verdict_good
    assert a == b


def _co(rid, conf) -> ClassifierOutput:
    return ClassifierOutput(
        request_id=rid, difficulty=0.5, tier="easy", task_type="qa",
        confidence=conf, classifier_latency_ms=0.01,
    )


def test_low_confidence_always_judged():
    pol = SamplingPolicy(sample_rate=0.0, low_confidence_threshold=0.6)
    assert pol.should_judge(_co("a", conf=0.2)) is True   # below threshold
    # high confidence + 0 rate -> not judged
    assert pol.should_judge(_co("a", conf=0.99)) is False


def test_sample_rate_selects_a_fraction():
    pol = SamplingPolicy(sample_rate=0.5, low_confidence_threshold=0.0)
    judged = sum(pol.should_judge(_co(f"id-{i}", conf=1.0)) for i in range(400))
    assert 150 < judged < 250  # ~50% with generous band
