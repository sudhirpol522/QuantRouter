"""Render the Phase-1 headline: the cost-quality Pareto curve vs baselines.

The router's tau-sweep is drawn as a connected curve; the four baselines (always-cheapest,
always-FP16, random, oracle) are plotted as labeled points. A good result has the router curve
hugging the upper-left (cheap + high quality), sitting above ``random`` and approaching
``oracle``, and reaching ``always-FP16``'s quality at a fraction of its cost.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def plot_router_pareto(
    sweep: list[dict],
    baselines: dict[str, dict],
    out_path: str | Path,
    *,
    highlight: dict | None = None,
    extra_sweeps: dict[str, list[dict]] | None = None,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sweep_sorted = sorted(sweep, key=lambda p: p["mean_cost"])
    xs = [p["mean_cost"] for p in sweep_sorted]
    ys = [p["mean_quality"] for p in sweep_sorted]

    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.plot(xs, ys, marker="o", markersize=4, linewidth=1.5, label="router (tau sweep)", zorder=3)

    for label, pts in (extra_sweeps or {}).items():
        pts_sorted = sorted(pts, key=lambda p: p["mean_cost"])
        ax.plot(
            [p["mean_cost"] for p in pts_sorted],
            [p["mean_quality"] for p in pts_sorted],
            marker="o",
            markersize=4,
            linewidth=1.5,
            label=label,
            zorder=3,
        )

    marker_by = {
        "always-cheapest": "v",
        "always-fp16": "^",
        "random": "x",
        "oracle": "*",
    }
    for name, point in baselines.items():
        # interior always-<quant> lanes (added for an explicit per-quant Pareto) get a diamond
        marker = marker_by.get(name, "D" if name.startswith("always-") else "s")
        ax.scatter(
            point["mean_cost"],
            point["mean_quality"],
            marker=marker,
            s=160 if name == "oracle" else 90,
            zorder=4,
            label=name,
        )
        ax.annotate(
            name,
            (point["mean_cost"], point["mean_quality"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
        )

    if highlight is not None:
        ax.scatter(
            highlight["mean_cost"],
            highlight["mean_quality"],
            facecolors="none",
            edgecolors="black",
            s=240,
            linewidths=1.8,
            zorder=5,
            label=f"chosen (tau={highlight['tau']:.2f})",
        )

    ax.set_xlabel("mean cost per request (GPU-seconds-equivalent)")
    ax.set_ylabel("mean quality (realized score in [0,1])")
    ax.set_title("QuantRoute: router cost-quality Pareto vs baselines")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
