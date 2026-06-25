"""Cost-vs-quality plots: the Phase-0 visual deliverable.

Left panel: one point per lane (overall) in cost-quality space, with the Pareto frontier
highlighted - the lanes that are not dominated (no other lane is both cheaper and better).
Right panel: the same cost-quality view faceted by difficulty tier, which is what shows that
routing *matters* (cheap lanes are fine for easy prompts, not for hard ones).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless / no display needed
import matplotlib.pyplot as plt  # noqa: E402

from quantroute.contracts import TIER_ORDER  # noqa: E402


def _pareto_frontier(points: list[tuple[float, float]]) -> list[int]:
    """Indices of non-dominated points (minimize cost, maximize quality)."""
    order = sorted(range(len(points)), key=lambda i: (points[i][0], -points[i][1]))
    frontier: list[int] = []
    best_q = -float("inf")
    for i in order:
        _, q = points[i]
        if q > best_q:
            frontier.append(i)
            best_q = q
    return frontier


def plot_pareto(table, out_path: str | Path) -> Path:
    """Render cost-vs-quality from a cost_quality_table DataFrame."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    overall = table[table["difficulty_tier"] == "all"].copy()
    overall = overall.sort_values("mean_cost")

    fig, (ax_overall, ax_tier) = plt.subplots(1, 2, figsize=(14, 6))

    # --- overall panel with Pareto frontier ---
    costs = overall["mean_cost"].tolist()
    quals = overall["mean_score"].tolist()
    lanes = overall["lane"].tolist()
    points = list(zip(costs, quals))

    ax_overall.scatter(costs, quals, s=90, zorder=3)
    for c, q, ln in zip(costs, quals, lanes):
        ax_overall.annotate(ln, (c, q), textcoords="offset points", xytext=(6, 6), fontsize=8)

    if points:
        frontier = _pareto_frontier(points)
        fx = [points[i][0] for i in frontier]
        fy = [points[i][1] for i in frontier]
        ax_overall.plot(fx, fy, linestyle="--", marker="o", label="Pareto frontier", zorder=2)
        ax_overall.legend()

    ax_overall.set_xlabel("mean cost per request (GPU-seconds-equivalent)")
    ax_overall.set_ylabel("mean quality (score in [0,1])")
    ax_overall.set_title("Cost vs quality per lane (overall)")
    ax_overall.grid(True, alpha=0.3)

    # --- per-tier panel ---
    tier_df = table[table["difficulty_tier"] != "all"]
    for tier in TIER_ORDER:
        sub = tier_df[tier_df["difficulty_tier"] == tier].sort_values("mean_cost")
        if sub.empty:
            continue
        ax_tier.plot(sub["mean_cost"], sub["mean_score"], marker="o", label=tier)

    ax_tier.set_xlabel("mean cost per request (GPU-seconds-equivalent)")
    ax_tier.set_ylabel("mean quality (score in [0,1])")
    ax_tier.set_title("Cost vs quality by difficulty tier")
    ax_tier.grid(True, alpha=0.3)
    ax_tier.legend(title="tier")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
