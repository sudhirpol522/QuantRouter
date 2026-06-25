"""Baseline routers - the credibility check the real router must beat.

Each exposes the same ``route(ClassifierOutput) -> RouterDecision`` surface as ThresholdRouter
so the evaluation loop is identical for all of them:

  * always_cheapest   - send everything to the cheapest lane (max savings, worst quality).
  * always_best       - send everything to the most expensive lane (the "always FP16" / big
                        model comparison; best quality, no savings).
  * RandomRouter      - pick a lane uniformly at random (seeded) - the "is routing better than
                        chance?" control.
  * OracleRouter      - send each prompt to its known cheapest good-enough lane (from the
                        Phase-0 labels). The upper bound a real router chases.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

from quantroute.contracts import ClassifierOutput, RouterDecision
from quantroute.router.profile import Profile


class AlwaysLaneRouter:
    def __init__(self, profile: Profile, lane: str, name: str) -> None:
        self.profile = profile
        self.lane = lane
        self.name = name

    def route(self, co: ClassifierOutput) -> RouterDecision:
        return RouterDecision(
            request_id=co.request_id,
            chosen_lane=self.lane,
            predicted_quality=self.profile.quality(self.lane, co.tier),
            predicted_cost=self.profile.cost(self.lane),
            fallback_lane=self.profile.most_expensive_lane,
            reason=f"baseline:{self.name} -> always {self.lane}",
        )


def always_cheapest_router(profile: Profile) -> AlwaysLaneRouter:
    return AlwaysLaneRouter(profile, profile.cheapest_lane, "always-cheapest")


def always_best_router(profile: Profile) -> AlwaysLaneRouter:
    return AlwaysLaneRouter(profile, profile.most_expensive_lane, "always-fp16")


class RandomRouter:
    name = "random"

    def __init__(self, profile: Profile, seed: int = 0) -> None:
        self.profile = profile
        self.seed = seed

    def route(self, co: ClassifierOutput) -> RouterDecision:
        # deterministic per request_id so sweeps/reruns reproduce
        h = hashlib.sha256(f"{self.seed}|{co.request_id}".encode()).hexdigest()
        idx = int(h[:8], 16) % len(self.profile.lanes_by_cost)
        lane = self.profile.lanes_by_cost[idx]
        return RouterDecision(
            request_id=co.request_id,
            chosen_lane=lane,
            predicted_quality=self.profile.quality(lane, co.tier),
            predicted_cost=self.profile.cost(lane),
            fallback_lane=self.profile.most_expensive_lane,
            reason="baseline:random",
        )


class OracleRouter:
    name = "oracle"

    def __init__(self, profile: Profile, min_good_lane: dict[str, Optional[str]]) -> None:
        self.profile = profile
        self.min_good_lane = min_good_lane

    @classmethod
    def from_labels(cls, profile: Profile, labels_path: str | Path) -> "OracleRouter":
        p = Path(labels_path)
        if not p.exists():
            raise FileNotFoundError(
                f"Labels not found at {p}. Run the Phase-0 build_table step first."
            )
        mapping: dict[str, Optional[str]] = {}
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    mapping[row["request_id"]] = row.get("min_good_lane")
        return cls(profile, mapping)

    def route(self, co: ClassifierOutput) -> RouterDecision:
        lane = self.min_good_lane.get(co.request_id) or self.profile.most_expensive_lane
        return RouterDecision(
            request_id=co.request_id,
            chosen_lane=lane,
            predicted_quality=self.profile.quality(lane, co.tier),
            predicted_cost=self.profile.cost(lane),
            fallback_lane=self.profile.most_expensive_lane,
            reason="oracle:min_good_lane",
        )
