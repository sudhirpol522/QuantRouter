"""Tests for the escalation engine and recalibration feedback."""

from quantroute.contracts import ClassifierOutput, EvalItem, ProfileRecord
from quantroute.judge.mock import MockJudge
from quantroute.judge.sampling import SamplingPolicy
from quantroute.router.escalation import EscalationEngine
from quantroute.router.evaluate import ReplayIndex, escalation_analysis
from quantroute.router.policy import ThresholdRouter
from quantroute.router.profile import MutableProfile, Profile


def _profile():
    quality = {
        "cheap": {"easy": 0.9, "hard": 0.3, "all": 0.6},
        "pricey": {"easy": 1.0, "hard": 1.0, "all": 1.0},
    }
    cost = {"cheap": 0.2, "pricey": 1.0}
    return Profile(quality=quality, cost=cost)


def _rec(rid, lane, tier, score, cost, latency=10.0):
    return ProfileRecord(
        request_id=rid, lane=lane, task_type="qa", difficulty_tier=tier,
        output="o", latency_ms=latency, cost=cost, score=score, correct=score >= 0.5,
    )


def _replay():
    return ReplayIndex([
        _rec("hard1", "cheap", "hard", 0.0, 0.2),
        _rec("hard1", "pricey", "hard", 1.0, 1.0),
        _rec("easy1", "cheap", "easy", 1.0, 0.2),
        _rec("easy1", "pricey", "easy", 1.0, 1.0),
    ])


def _co(rid, tier, conf=0.1):
    return ClassifierOutput(
        request_id=rid, difficulty=0.5, tier=tier, task_type="qa",
        confidence=conf, classifier_latency_ms=0.01,
    )


def _item(rid, tier):
    return EvalItem(request_id=rid, prompt="p", task_type="qa", difficulty_tier=tier)


def test_judged_bad_escalates_to_fallback():
    profile = _profile()
    engine = EscalationEngine(
        ThresholdRouter(profile, tau=0.0),  # tau=0 -> cheapest lane first
        MockJudge(accuracy=1.0, good_threshold=0.5),
        SamplingPolicy(sample_rate=1.0, low_confidence_threshold=0.6),
        _replay(),
    )
    out = engine.route_outcome(_item("hard1", "hard"), _co("hard1", "hard"))
    assert out.chosen_lane == "cheap"
    assert out.escalated is True
    assert out.escalated_from == "cheap" and out.escalated_to == "pricey"
    assert out.realized_score == 1.0
    # paid for cheap + judge + pricey
    assert out.realized_cost == 0.2 + 0.05 + 1.0
    assert out.judged is True


def test_judged_good_no_escalation_but_pays_judge():
    profile = _profile()
    engine = EscalationEngine(
        ThresholdRouter(profile, tau=0.0),
        MockJudge(accuracy=1.0, good_threshold=0.5, cost=0.05),
        SamplingPolicy(sample_rate=1.0, low_confidence_threshold=0.6),
        _replay(),
    )
    out = engine.route_outcome(_item("easy1", "easy"), _co("easy1", "easy"))
    assert out.escalated is False
    assert out.realized_score == 1.0
    assert out.realized_cost == 0.2 + 0.05  # cheap + judge only


def test_unsampled_request_is_not_judged():
    profile = _profile()
    engine = EscalationEngine(
        ThresholdRouter(profile, tau=0.0),
        MockJudge(accuracy=1.0),
        SamplingPolicy(sample_rate=0.0, low_confidence_threshold=0.0),  # never judge
        _replay(),
    )
    out = engine.route_outcome(_item("hard1", "hard"), _co("hard1", "hard", conf=1.0))
    assert out.judged is False and out.escalated is False
    assert out.realized_cost == 0.2  # only the cheap lane


def test_escalation_analysis_counts_catches():
    profile = _profile()
    engine = EscalationEngine(
        ThresholdRouter(profile, tau=0.0),
        MockJudge(accuracy=1.0),
        SamplingPolicy(sample_rate=1.0, low_confidence_threshold=0.6),
        _replay(),
    )
    items = [_item("hard1", "hard"), _item("easy1", "easy")]
    outcomes = [engine.route_outcome(it, _co(it.request_id, it.difficulty_tier.value)) for it in items]
    analysis = escalation_analysis(outcomes)
    assert analysis["escalation_rate"] == 0.5  # only hard1 escalated
    assert analysis["failures_caught"] == 1


def test_recalibration_moves_quality_estimate():
    mp = MutableProfile.from_profile(_profile(), alpha=0.5)
    before = mp.quality("cheap", "hard")  # 0.3
    mp.update("cheap", "hard", 0.0)
    after = mp.quality("cheap", "hard")
    assert after < before
    assert abs(after - 0.15) < 1e-9
