"""ThresholdRouter - the v0 policy.

Decision rule: among lanes ordered cheapest-first, pick the first whose predicted quality at
the classifier's tier clears the bar ``tau``. If none clears it, fall back to the
highest-quality lane for that tier (the safety lane). Sweeping ``tau`` from 0 to 1 traces the
cost-quality Pareto curve.
"""

from __future__ import annotations

from quantroute.contracts import ClassifierOutput, RouterDecision
from quantroute.router.profile import Profile


class ThresholdRouter:
    name = "router"

    def __init__(self, profile: Profile, tau: float) -> None:
        self.profile = profile
        self.tau = tau

    def route(self, co: ClassifierOutput) -> RouterDecision:
        tier = co.tier
        fallback = self.profile.best_lane_for_tier(tier)

        for lane in self.profile.lanes_by_cost:  # cheapest first
            q = self.profile.quality(lane, tier)
            if q >= self.tau:
                return RouterDecision(
                    request_id=co.request_id,
                    chosen_lane=lane,
                    predicted_quality=q,
                    predicted_cost=self.profile.cost(lane),
                    fallback_lane=fallback,
                    reason=f"cheapest lane with predicted quality {q:.3f} >= tau={self.tau:.2f} at tier '{tier.value}'",
                )

        # nothing clears tau -> use the best-quality lane we have
        q = self.profile.quality(fallback, tier)
        return RouterDecision(
            request_id=co.request_id,
            chosen_lane=fallback,
            predicted_quality=q,
            predicted_cost=self.profile.cost(fallback),
            fallback_lane=fallback,
            reason=f"no lane clears tau={self.tau:.2f} at tier '{tier.value}'; using best lane (q={q:.3f})",
        )
