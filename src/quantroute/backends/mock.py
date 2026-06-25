"""MockBackend - simulate a lane's cost / latency / quality with no GPU.

This is what makes Phase 0 runnable on a laptop. For each (prompt, lane) it deterministically:
  * draws a correctness outcome from ``lane.quality_by_tier[tier]`` (a per-lane, per-tier
    accuracy model),
  * simulates an output-token count and decode latency, and
  * computes a cost from ``lane.rel_cost``.

Determinism: outcomes are seeded by (global seed, request_id, lane id), so re-running the
profiler reproduces the same table. The privileged correctness draw is passed through
``LaneResponse.sim_correct`` so scorers do not need real model text.
"""

from __future__ import annotations

import hashlib
import random

from quantroute.contracts import EvalItem, LaneConfig, LaneResponse

# Rough simulated output length (tokens) per task type; scaled by a per-request jitter.
_BASE_TOKENS = {
    "qa": 24,
    "knowledge": 8,
    "reason": 120,
    "code": 160,
    "summarize": 90,
}
_DEFAULT_TOKENS = 48


def _seed_for(global_seed: int, request_id: str, lane_id: str) -> int:
    h = hashlib.sha256(f"{global_seed}|{request_id}|{lane_id}".encode()).hexdigest()
    return int(h[:16], 16)


class MockBackend:
    def __init__(self, lane: LaneConfig, *, seed: int = 0) -> None:
        self.lane = lane
        self.seed = seed
        if not lane.quality_by_tier:
            raise ValueError(
                f"Lane '{lane.id}' uses the mock backend but has no quality_by_tier; "
                "add per-tier accuracies to configs/lanes.yaml."
            )

    def generate(self, item: EvalItem) -> LaneResponse:
        rng = random.Random(_seed_for(self.seed, item.request_id, self.lane.id))

        tier = item.difficulty_tier.value
        p_correct = self.lane.quality_by_tier.get(tier, 0.5)
        correct = rng.random() < p_correct

        base_tokens = _BASE_TOKENS.get(item.task_type, _DEFAULT_TOKENS)
        # +-40% jitter on length.
        output_tokens = max(1, int(base_tokens * (0.6 + 0.8 * rng.random())))

        latency_ms = (
            self.lane.base_latency_ms
            + self.lane.ms_per_token * output_tokens
            + rng.gauss(0, self.lane.base_latency_ms * 0.05)
        )
        latency_ms = max(1.0, latency_ms)

        cost = self.lane.rel_cost * (output_tokens / 1000.0)

        output = (
            f"[mock:{self.lane.id}] simulated {'correct' if correct else 'incorrect'} "
            f"answer to {item.request_id} ({item.task_type}/{tier})"
        )

        return LaneResponse(
            request_id=item.request_id,
            lane=self.lane.id,
            output=output,
            latency_ms=latency_ms,
            output_tokens=output_tokens,
            cost=cost,
            sim_correct=correct,
        )

    def close(self) -> None:  # no-op, present for protocol parity
        return None
