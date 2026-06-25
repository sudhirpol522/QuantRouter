"""The router's cost-quality profile, loaded from the Phase-0 table.

A ``Profile`` answers two questions the policy needs:
  * ``quality(lane, tier)`` - expected quality of a lane at a difficulty tier (from
    ``cost_quality_table.csv`` ``mean_score``; falls back to the lane's ``all`` row).
  * ``cost(lane)``          - the lane's mean cost (used to order lanes cheapest-first).

This is the only thing the router 'knows' about the lanes - it never re-runs them.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from quantroute.contracts import DifficultyTier


class Profile:
    def __init__(self, quality: dict[str, dict[str, float]], cost: dict[str, float]) -> None:
        self._quality = quality
        self._cost = cost
        # cheapest lane first
        self.lanes_by_cost: list[str] = sorted(cost, key=lambda ln: cost[ln])

    @property
    def lanes(self) -> list[str]:
        return list(self.lanes_by_cost)

    @property
    def cheapest_lane(self) -> str:
        return self.lanes_by_cost[0]

    @property
    def most_expensive_lane(self) -> str:
        return self.lanes_by_cost[-1]

    def cost(self, lane: str) -> float:
        return self._cost[lane]

    def quality(self, lane: str, tier: DifficultyTier | str) -> float:
        tier = tier.value if isinstance(tier, DifficultyTier) else tier
        per_lane = self._quality.get(lane, {})
        if tier in per_lane:
            return per_lane[tier]
        return per_lane.get("all", 0.0)

    def best_lane_for_tier(self, tier: DifficultyTier | str) -> str:
        """Highest-quality lane at a tier (ties -> cheapest). The natural fallback lane."""
        return max(
            self.lanes_by_cost,
            key=lambda ln: (self.quality(ln, tier), -self.cost(ln)),
        )


class MutableProfile(Profile):
    """A profile whose per-(lane, tier) quality can be recalibrated online.

    The judge/escalation loop feeds observed (judged) quality back here via an EMA, so later
    routing decisions use corrected estimates. Costs are left unchanged (cost ordering is fixed).
    """

    def __init__(self, quality: dict[str, dict[str, float]], cost: dict[str, float], *, alpha: float = 0.3) -> None:
        # deep-ish copy so updates never mutate the source Profile
        super().__init__({ln: dict(t) for ln, t in quality.items()}, dict(cost))
        self.alpha = alpha

    @classmethod
    def from_profile(cls, profile: "Profile", *, alpha: float = 0.3) -> "MutableProfile":
        return cls(profile._quality, profile._cost, alpha=alpha)

    def update(self, lane: str, tier, observed_quality: float) -> float:
        tier = tier.value if hasattr(tier, "value") else str(tier)
        per_lane = self._quality.setdefault(lane, {})
        prior = per_lane.get(tier, per_lane.get("all", observed_quality))
        updated = (1.0 - self.alpha) * prior + self.alpha * observed_quality
        per_lane[tier] = updated
        return updated


def load_profile(table_path: str | Path) -> Profile:
    """Build a Profile from a cost_quality_table.csv produced by Phase 0."""
    p = Path(table_path)
    if not p.exists():
        raise FileNotFoundError(
            f"Cost-quality table not found at {p}. Run the Phase-0 profiler + build_table first."
        )
    df = pd.read_csv(p)

    quality: dict[str, dict[str, float]] = {}
    cost: dict[str, float] = {}
    for _, row in df.iterrows():
        lane = row["lane"]
        tier = str(row["difficulty_tier"])
        quality.setdefault(lane, {})[tier] = float(row["mean_score"])
        if tier == "all":
            cost[lane] = float(row["mean_cost"])

    # if no 'all' row existed, fall back to per-lane mean of available tiers
    for lane in quality:
        if lane not in cost:
            vals = [v for t, v in _tier_costs(df, lane)]
            cost[lane] = sum(vals) / len(vals) if vals else 0.0

    return Profile(quality=quality, cost=cost)


def _tier_costs(df: pd.DataFrame, lane: str):
    sub = df[(df["lane"] == lane) & (df["difficulty_tier"] != "all")]
    for _, row in sub.iterrows():
        yield str(row["difficulty_tier"]), float(row["mean_cost"])
