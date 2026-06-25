"""Escalation engine: the judge-driven safety net on top of a base router.

For each request: route to the (cheap) lane and replay it; on a sampled subset, ask the judge
to verify; if the verdict is "bad", escalate to the decision's fallback (stronger) lane and
replay that instead. Costs are accounted honestly - an escalated request pays for the cheap
lane AND the judge AND the stronger lane.

Optionally feeds judged quality back into a ``MutableProfile`` (recalibration), so later
decisions use corrected per-(lane, tier) quality estimates.
"""

from __future__ import annotations

from typing import Optional

from quantroute.contracts import ClassifierOutput, EvalItem, RoutedOutcome
from quantroute.judge.base import Judge
from quantroute.judge.sampling import SamplingPolicy
from quantroute.router.evaluate import ReplayIndex, operating_point
from quantroute.router.policy import ThresholdRouter
from quantroute.router.profile import MutableProfile


class EscalationEngine:
    def __init__(
        self,
        base_router: ThresholdRouter,
        judge: Judge,
        sampling: SamplingPolicy,
        replay: ReplayIndex,
        *,
        recalibrate: Optional[MutableProfile] = None,
        name: str = "router+judge",
    ) -> None:
        self.base_router = base_router
        self.judge = judge
        self.sampling = sampling
        self.replay = replay
        self.recalibrate = recalibrate
        self.name = name

    def route_outcome(self, item: EvalItem, co: ClassifierOutput) -> RoutedOutcome:
        decision = self.base_router.route(co)
        chosen = decision.chosen_lane
        rec = self.replay.get(item.request_id, chosen)

        outcome = RoutedOutcome(
            request_id=item.request_id,
            chosen_lane=chosen,
            predicted_tier=co.tier,
            true_tier=item.difficulty_tier,
            task_type=item.task_type,
            realized_score=rec.score,
            realized_cost=rec.cost,
            inference_latency_ms=rec.latency_ms,
            classifier_latency_ms=co.classifier_latency_ms,
        )

        if not self.sampling.should_judge(co):
            return outcome

        jr = self.judge.verify(item, rec)
        outcome.judged = True
        outcome.judged_quality = jr.judged_quality
        outcome.judge_latency_ms = jr.judge_latency_ms
        outcome.judge_cost = jr.judge_cost
        outcome.realized_cost += jr.judge_cost

        if self.recalibrate is not None:
            self.recalibrate.update(chosen, co.tier, jr.judged_quality)

        fallback = decision.fallback_lane
        if not jr.verdict_good and fallback != chosen:
            esc = self.replay.get(item.request_id, fallback)
            outcome.escalated = True
            outcome.escalated_from = chosen
            outcome.escalated_to = fallback
            outcome.realized_score = esc.score
            outcome.realized_cost = rec.cost + jr.judge_cost + esc.cost
            outcome.inference_latency_ms = rec.latency_ms + esc.latency_ms

        return outcome

    def evaluate(
        self, items: list[EvalItem], classifier_outputs: dict[str, ClassifierOutput]
    ) -> tuple[list[RoutedOutcome], dict]:
        outcomes = [self.route_outcome(it, classifier_outputs[it.request_id]) for it in items]
        return outcomes, operating_point(self.name, outcomes)
