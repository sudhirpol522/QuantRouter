"""Tests for the profile, the threshold policy, and the baseline routers."""

import pytest

from quantroute.contracts import ClassifierOutput
from quantroute.router.baselines import (
    OracleRouter,
    RandomRouter,
    always_best_router,
    always_cheapest_router,
)
from quantroute.router.policy import ThresholdRouter
from quantroute.router.profile import Profile


def _profile() -> Profile:
    # cheap lane: good on easy, weak on hard; pricey lane: good everywhere
    quality = {
        "cheap": {"easy": 0.9, "hard": 0.4, "all": 0.65},
        "pricey": {"easy": 1.0, "hard": 0.95, "all": 0.97},
    }
    cost = {"cheap": 0.2, "pricey": 1.0}
    return Profile(quality=quality, cost=cost)


def _co(tier: str, rid: str = "r1") -> ClassifierOutput:
    return ClassifierOutput(
        request_id=rid, difficulty=0.5, tier=tier, task_type="qa",
        confidence=0.9, classifier_latency_ms=0.01,
    )


def test_profile_orders_lanes_and_picks_best():
    p = _profile()
    assert p.cheapest_lane == "cheap"
    assert p.most_expensive_lane == "pricey"
    assert p.best_lane_for_tier("hard") == "pricey"
    assert p.quality("cheap", "easy") == 0.9
    # missing tier falls back to 'all'
    assert p.quality("cheap", "medium") == 0.65


def test_threshold_router_picks_cheapest_above_tau():
    p = _profile()
    # tau low enough that cheap clears it on easy
    d = ThresholdRouter(p, tau=0.8).route(_co("easy"))
    assert d.chosen_lane == "cheap"
    # on hard, cheap (0.4) fails tau=0.8 -> pricey
    d2 = ThresholdRouter(p, tau=0.8).route(_co("hard"))
    assert d2.chosen_lane == "pricey"


def test_threshold_router_fallback_when_none_clears():
    p = _profile()
    d = ThresholdRouter(p, tau=0.99).route(_co("hard"))
    # no lane >= 0.99 on hard -> best lane for tier (pricey, q=0.95)
    assert d.chosen_lane == "pricey"
    assert d.fallback_lane == "pricey"
    assert "no lane clears" in d.reason


def test_low_tau_always_uses_cheapest():
    p = _profile()
    d = ThresholdRouter(p, tau=0.0).route(_co("hard"))
    assert d.chosen_lane == "cheap"


def test_baselines_choose_expected_lanes():
    p = _profile()
    assert always_cheapest_router(p).route(_co("hard")).chosen_lane == "cheap"
    assert always_best_router(p).route(_co("easy")).chosen_lane == "pricey"


def test_random_router_is_deterministic_per_request():
    p = _profile()
    r = RandomRouter(p, seed=7)
    a = r.route(_co("easy", "x")).chosen_lane
    b = r.route(_co("easy", "x")).chosen_lane
    assert a == b


def test_oracle_router_uses_label_mapping():
    p = _profile()
    oracle = OracleRouter(p, {"r1": "cheap", "r2": None})
    assert oracle.route(_co("hard", "r1")).chosen_lane == "cheap"
    # None -> fall back to most expensive
    assert oracle.route(_co("hard", "r2")).chosen_lane == "pricey"
