"""Aggregate ProfileRecords into the Phase-0 deliverables.

Two artifacts:
  1. cost_quality_table - per (lane x difficulty tier): mean score, p50/p95 latency, mean
     cost, n. (Plus a tier='all' roll-up per lane.)
  2. prompt_labels - per prompt: the cheapest lane whose score >= tau (``min_good_lane``),
     plus every lane's score. This is the ground truth a future router/classifier consumes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import json

import numpy as np
import pandas as pd

from quantroute.contracts import TIER_ORDER, ProfileRecord


def records_to_frame(records: Iterable[ProfileRecord]) -> pd.DataFrame:
    rows = [json.loads(r.model_dump_json()) for r in records]
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No records to aggregate.")
    return df


def lane_cost_ranking(df: pd.DataFrame) -> pd.Series:
    """Mean cost per lane (the cost proxy used to define 'cheapest'), ascending."""
    return df.groupby("lane")["cost"].mean().sort_values()


def build_cost_quality_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per (lane x tier) summary, with a tier='all' roll-up appended per lane."""

    def _summary(g: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "n": len(g),
                "mean_score": g["score"].mean(),
                "accuracy": g["correct"].mean(),
                "p50_latency_ms": np.percentile(g["latency_ms"], 50),
                "p95_latency_ms": np.percentile(g["latency_ms"], 95),
                "mean_cost": g["cost"].mean(),
            }
        )

    by_tier = (
        df.groupby(["lane", "difficulty_tier"], group_keys=False)
        .apply(_summary, include_groups=False)
        .reset_index()
    )
    overall = (
        df.groupby("lane", group_keys=False)
        .apply(_summary, include_groups=False)
        .reset_index()
    )
    overall["difficulty_tier"] = "all"

    table = pd.concat([by_tier, overall], ignore_index=True)
    # stable, readable ordering
    tier_rank = {t: i for i, t in enumerate(TIER_ORDER + ["all"])}
    table["_tier_rank"] = table["difficulty_tier"].map(lambda t: tier_rank.get(t, 99))
    table = table.sort_values(["lane", "_tier_rank"]).drop(columns="_tier_rank")
    return table.reset_index(drop=True)


def build_prompt_labels(df: pd.DataFrame, tau: float) -> pd.DataFrame:
    """Per prompt: cheapest lane with score >= tau, plus all per-lane scores."""
    cost_rank = lane_cost_ranking(df)
    lanes_cheap_first = list(cost_rank.index)
    lane_cost = cost_rank.to_dict()

    labels = []
    for rid, g in df.groupby("request_id"):
        meta = g.iloc[0]
        scores = dict(zip(g["lane"], g["score"]))
        passing = [ln for ln in lanes_cheap_first if scores.get(ln, 0.0) >= tau]
        min_good = passing[0] if passing else None
        # best lane = highest score, tie-broken by lower cost
        best_lane = max(
            scores,
            key=lambda ln: (scores[ln], -lane_cost.get(ln, float("inf"))),
        )
        labels.append(
            {
                "request_id": rid,
                "task_type": meta["task_type"],
                "difficulty_tier": meta["difficulty_tier"],
                "scores": scores,
                "min_good_lane": min_good,
                "min_good_cost": lane_cost.get(min_good) if min_good else None,
                "best_lane": best_lane,
                "best_score": scores[best_lane],
            }
        )
    return pd.DataFrame(labels)


def summarize(df: pd.DataFrame, labels: pd.DataFrame, *, baseline_lane: Optional[str] = None) -> dict:
    """Headline numbers: per-lane means, plus oracle-router savings vs an always-baseline lane.

    The 'oracle router' here always sends each prompt to its ``min_good_lane`` (the cheapest
    lane that clears tau). This is the upper bound a real (imperfect) router chases, and the
    savings-vs-baseline number is the Phase-0 headline.
    """
    cost_rank = lane_cost_ranking(df)
    per_lane = (
        df.groupby("lane")
        .agg(mean_score=("score", "mean"), accuracy=("correct", "mean"), mean_cost=("cost", "mean"))
        .reindex(cost_rank.index)
    )

    # default baseline = most expensive lane (the "always big model" comparison)
    if baseline_lane is None:
        baseline_lane = cost_rank.index[-1]

    n_prompts = labels["request_id"].nunique()
    coverage = labels["min_good_lane"].notna().mean()  # fraction with any good-enough lane

    # oracle cost: mean cost of the chosen min_good_lane (fallback to baseline when none)
    lane_cost = cost_rank.to_dict()
    baseline_cost = lane_cost[baseline_lane]
    oracle_costs = labels["min_good_cost"].fillna(baseline_cost)
    oracle_mean_cost = float(oracle_costs.mean())
    cost_saved = 1.0 - oracle_mean_cost / baseline_cost if baseline_cost else 0.0

    return {
        "n_prompts": int(n_prompts),
        "baseline_lane": baseline_lane,
        "baseline_mean_cost": float(baseline_cost),
        "oracle_router_mean_cost": oracle_mean_cost,
        "cost_saved_vs_baseline": float(cost_saved),
        "good_enough_coverage": float(coverage),
        "per_lane": per_lane.reset_index().to_dict(orient="records"),
    }


# --- IO helpers ----------------------------------------------------------------------

def write_table(table: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)


def write_labels(labels: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        for row in labels.to_dict(orient="records"):
            f.write(json.dumps(row) + "\n")
