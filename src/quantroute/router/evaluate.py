"""Offline router evaluation by replaying the Phase-0 records.

No backend is called here. For each prompt we run classifier -> router to choose a lane, then
look up that lane's already-measured ``ProfileRecord`` (score, cost, latency) for the prompt.
This is the RouterBench-style methodology: route over precomputed inference outcomes.

Outputs an "operating point" per router (mean quality, mean cost, overhead), and a tau-sweep
that traces the router's Pareto curve.
"""

from __future__ import annotations

from typing import Iterable, Optional, Protocol

from quantroute.classifier.heuristic import HeuristicClassifier
from quantroute.contracts import (
    ClassifierOutput,
    EvalItem,
    ProfileRecord,
    RoutedOutcome,
    RouterDecision,
)
from quantroute.router.baselines import (
    AlwaysLaneRouter,
    OracleRouter,
    RandomRouter,
    always_best_router,
    always_cheapest_router,
)
from quantroute.router.policy import ThresholdRouter
from quantroute.router.profile import Profile
from quantroute.telemetry.store import read_records


class Router(Protocol):
    name: str

    def route(self, co: ClassifierOutput) -> RouterDecision: ...


class ReplayIndex:
    """Lookup of realized (prompt x lane) outcomes from records.jsonl."""

    def __init__(self, records: Iterable[ProfileRecord]) -> None:
        self._by_key: dict[tuple[str, str], ProfileRecord] = {}
        for r in records:
            self._by_key[(r.request_id, r.lane)] = r

    @classmethod
    def from_file(cls, path) -> "ReplayIndex":
        return cls(read_records(path))

    def get(self, request_id: str, lane: str) -> ProfileRecord:
        key = (request_id, lane)
        if key not in self._by_key:
            raise KeyError(
                f"No profiled record for prompt '{request_id}' on lane '{lane}'. "
                "The routed lane must exist in records.jsonl (re-run Phase 0 if lanes changed)."
            )
        return self._by_key[key]


def classify_all(items: Iterable[EvalItem], classifier: Optional[HeuristicClassifier] = None) -> dict[str, ClassifierOutput]:
    """Classify each item once; the result is reused across every tau in the sweep."""
    clf = classifier or HeuristicClassifier()
    return {item.request_id: clf.classify(item) for item in items}


def evaluate_router(
    router: Router,
    items: list[EvalItem],
    classifier_outputs: dict[str, ClassifierOutput],
    replay: ReplayIndex,
) -> tuple[list[RoutedOutcome], dict]:
    """Route every prompt, replay the chosen lane, and aggregate to an operating point."""
    outcomes: list[RoutedOutcome] = []
    for item in items:
        co = classifier_outputs[item.request_id]
        decision = router.route(co)
        rec = replay.get(item.request_id, decision.chosen_lane)
        outcomes.append(
            RoutedOutcome(
                request_id=item.request_id,
                chosen_lane=decision.chosen_lane,
                predicted_tier=co.tier,
                true_tier=item.difficulty_tier,
                task_type=item.task_type,
                realized_score=rec.score,
                realized_cost=rec.cost,
                inference_latency_ms=rec.latency_ms,
                classifier_latency_ms=co.classifier_latency_ms,
                escalated=False,
            )
        )
    return outcomes, operating_point(router.name, outcomes)


def operating_point(name: str, outcomes: list[RoutedOutcome], tau: Optional[float] = None) -> dict:
    n = len(outcomes)
    if n == 0:
        raise ValueError("No outcomes to aggregate.")
    mean_quality = sum(o.realized_score for o in outcomes) / n
    mean_cost = sum(o.realized_cost for o in outcomes) / n
    mean_inf = sum(o.inference_latency_ms for o in outcomes) / n
    mean_clf = sum(o.classifier_latency_ms for o in outcomes) / n
    mean_judge = sum(o.judge_latency_ms for o in outcomes) / n
    overhead = mean_clf + mean_judge
    total_latency = mean_inf + overhead
    return {
        "router": name,
        "tau": tau,
        "n": n,
        "mean_quality": mean_quality,
        "mean_cost": mean_cost,
        "mean_inference_latency_ms": mean_inf,
        "mean_classifier_latency_ms": mean_clf,
        "mean_judge_latency_ms": mean_judge,
        "overhead_pct": (overhead / total_latency * 100.0) if total_latency else 0.0,
        "judged_rate": sum(1 for o in outcomes if o.judged) / n,
        "escalation_rate": sum(1 for o in outcomes if o.escalated) / n,
    }


def escalation_analysis(outcomes: list[RoutedOutcome]) -> dict:
    """Did the judge/escalation loop actually help? Quantify catches vs false alarms.

    ``failures_caught``  - escalations where the stronger lane scored higher than the cheap one.
    ``false_escalations``- escalations that did not improve the score (judge cried wolf).
    Quality/cost deltas are reported per escalated request.
    """
    judged = [o for o in outcomes if o.judged]
    escalated = [o for o in outcomes if o.escalated]
    n = len(outcomes)

    caught = sum(1 for o in escalated if o.judged_quality is not None and o.realized_score > o.judged_quality)
    false_esc = len(escalated) - caught

    # quality/cost added by escalation, relative to the cheap (pre-escalation) judged_quality
    quality_gain = [
        o.realized_score - (o.judged_quality or 0.0) for o in escalated
    ]
    return {
        "n": n,
        "judged_rate": len(judged) / n if n else 0.0,
        "escalation_rate": len(escalated) / n if n else 0.0,
        "failures_caught": caught,
        "false_escalations": false_esc,
        "mean_quality_gain_per_escalation": (sum(quality_gain) / len(quality_gain)) if quality_gain else 0.0,
        "total_judge_cost": sum(o.judge_cost for o in outcomes),
    }


def sweep_tau(
    profile: Profile,
    items: list[EvalItem],
    classifier_outputs: dict[str, ClassifierOutput],
    replay: ReplayIndex,
    tau_grid: list[float],
) -> list[dict]:
    """Operating points for the ThresholdRouter across a grid of tau."""
    points: list[dict] = []
    for tau in tau_grid:
        router = ThresholdRouter(profile, tau)
        _, point = evaluate_router(router, items, classifier_outputs, replay)
        point["tau"] = tau
        points.append(point)
    return points


def evaluate_baselines(
    profile: Profile,
    items: list[EvalItem],
    classifier_outputs: dict[str, ClassifierOutput],
    replay: ReplayIndex,
    *,
    labels_path,
    random_seed: int = 0,
) -> dict[str, dict]:
    routers: list[Router] = [
        always_cheapest_router(profile),
        always_best_router(profile),
        RandomRouter(profile, seed=random_seed),
        OracleRouter.from_labels(profile, labels_path),
    ]
    # Explicit "always-<quant>" point for each interior lane so every quantization shows up on
    # the Pareto (the cheapest/most-expensive lanes are already the always-cheapest/always-fp16
    # endpoints). This makes always-AWQ / always-GPTQ readable as their own points.
    endpoints = {profile.cheapest_lane, profile.most_expensive_lane}
    taken = {r.name for r in routers}
    for lane in profile.lanes_by_cost:
        if lane in endpoints:
            continue
        name = f"always-{lane.rsplit('@', 1)[-1]}"
        if name in taken:
            name = f"always-{lane}"
        taken.add(name)
        routers.append(AlwaysLaneRouter(profile, lane, name))

    out: dict[str, dict] = {}
    for r in routers:
        _, point = evaluate_router(r, items, classifier_outputs, replay)
        out[r.name] = point
    return out


def classifier_diagnostics(
    items: list[EvalItem], classifier_outputs: dict[str, ClassifierOutput]
) -> dict:
    """How well the heuristic predicts ground-truth tier/task - explains router behavior."""
    n = len(items)
    tier_hits = sum(
        1 for it in items if classifier_outputs[it.request_id].tier.value == it.difficulty_tier.value
    )
    task_hits = sum(
        1 for it in items if classifier_outputs[it.request_id].task_type == it.task_type
    )
    mean_clf_ms = sum(c.classifier_latency_ms for c in classifier_outputs.values()) / max(n, 1)
    return {
        "tier_accuracy": tier_hits / n if n else 0.0,
        "task_accuracy": task_hits / n if n else 0.0,
        "mean_classifier_latency_ms": mean_clf_ms,
    }


def pick_operating_point(
    sweep: list[dict], baselines: dict[str, dict], *, retention: float = 0.95
) -> Optional[dict]:
    """Cheapest router point that retains >= ``retention`` of always-FP16 quality."""
    q_max = baselines["always-fp16"]["mean_quality"]
    target = retention * q_max
    eligible = [p for p in sweep if p["mean_quality"] >= target]
    return min(eligible, key=lambda p: p["mean_cost"]) if eligible else None


def summarize_router_eval(
    sweep: list[dict],
    baselines: dict[str, dict],
    diagnostics: dict,
    *,
    retention: float = 0.95,
) -> dict:
    fp16 = baselines["always-fp16"]
    oracle = baselines["oracle"]
    chosen = pick_operating_point(sweep, baselines, retention=retention)

    summary = {
        "n_prompts": fp16["n"],
        "retention_target": retention,
        "always_fp16": {"mean_quality": fp16["mean_quality"], "mean_cost": fp16["mean_cost"]},
        "oracle": {"mean_quality": oracle["mean_quality"], "mean_cost": oracle["mean_cost"]},
        "classifier": diagnostics,
    }
    if chosen is not None and fp16["mean_cost"]:
        summary["chosen_operating_point"] = {
            "tau": chosen["tau"],
            "mean_quality": chosen["mean_quality"],
            "mean_cost": chosen["mean_cost"],
            "cost_saved_vs_fp16": 1.0 - chosen["mean_cost"] / fp16["mean_cost"],
            "quality_retained_vs_fp16": chosen["mean_quality"] / fp16["mean_quality"]
            if fp16["mean_quality"]
            else 0.0,
            "overhead_pct": chosen["overhead_pct"],
            "cost_gap_to_oracle": (chosen["mean_cost"] - oracle["mean_cost"]),
        }
    else:
        summary["chosen_operating_point"] = None
    return summary
