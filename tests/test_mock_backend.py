"""Tests for the MockBackend: determinism, cost/latency model, calibration."""

import pytest

from quantroute.backends import build_backend
from quantroute.backends.mock import MockBackend
from quantroute.contracts import EvalItem, LaneConfig


def _lane(**kw) -> LaneConfig:
    base = dict(
        id="L",
        base_model="m",
        quant="fp16",
        backend="mock",
        rel_cost=0.5,
        base_latency_ms=100.0,
        ms_per_token=10.0,
        quality_by_tier={"trivial": 1.0, "easy": 0.8, "medium": 0.5, "hard": 0.0},
    )
    base.update(kw)
    return LaneConfig(**base)


def _item(tier="easy", **kw) -> EvalItem:
    base = dict(request_id="r1", prompt="p", task_type="qa", difficulty_tier=tier)
    base.update(kw)
    return EvalItem(**base)


def test_factory_builds_mock():
    assert isinstance(build_backend(_lane(), seed=1), MockBackend)


def test_mock_requires_quality_table():
    with pytest.raises(ValueError):
        MockBackend(_lane(quality_by_tier=None))


def test_determinism_same_seed_same_result():
    item = _item()
    a = MockBackend(_lane(), seed=7).generate(item)
    b = MockBackend(_lane(), seed=7).generate(item)
    assert a.sim_correct == b.sim_correct
    assert a.latency_ms == b.latency_ms
    assert a.output_tokens == b.output_tokens


def test_cost_and_latency_are_positive_and_linked():
    resp = MockBackend(_lane(), seed=3).generate(_item())
    assert resp.cost == pytest.approx(0.5 * resp.output_tokens / 1000.0)
    assert resp.latency_ms >= 1.0


def test_extreme_tiers_force_outcome():
    # trivial -> P=1.0 always correct; hard -> P=0.0 never correct
    for seed in range(20):
        assert MockBackend(_lane(), seed=seed).generate(_item("trivial")).sim_correct is True
        assert MockBackend(_lane(), seed=seed).generate(_item("hard")).sim_correct is False


def test_quality_roughly_calibrated_over_many_prompts():
    lane = _lane()
    backend = MockBackend(lane, seed=99)
    n = 400
    hits = sum(
        backend.generate(_item("easy", request_id=f"r{i}")).sim_correct for i in range(n)
    )
    # easy P=0.8; allow a generous band for the finite sample
    assert 0.70 < hits / n < 0.90
