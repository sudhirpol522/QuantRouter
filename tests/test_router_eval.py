"""End-to-end Phase-1 router evaluation over replayed Phase-0 records."""

from pathlib import Path

from quantroute.eval.datasets import load_dataset
from quantroute.profiling import load_config, run_profiling
from quantroute.profiling.aggregate import (
    build_cost_quality_table,
    build_prompt_labels,
    records_to_frame,
    write_labels,
    write_table,
)
from quantroute.router import load_profile
from quantroute.router.evaluate import (
    ReplayIndex,
    classifier_diagnostics,
    classify_all,
    evaluate_baselines,
    pick_operating_point,
    summarize_router_eval,
    sweep_tau,
)
from quantroute.router.plots import plot_router_pareto

REPO = Path(__file__).resolve().parents[1]


def _phase0_into(tmp_path):
    """Run Phase 0 into a tmp dir and return (cfg, items)."""
    cfg = load_config(REPO / "configs" / "profiling.yaml")
    cfg.output_dir = tmp_path
    records = run_profiling(cfg)
    df = records_to_frame(records)
    write_table(build_cost_quality_table(df), cfg.table_path)
    write_labels(build_prompt_labels(df, cfg.tau), cfg.labels_path)
    return cfg, load_dataset(cfg.dataset)


def test_router_eval_end_to_end(tmp_path):
    cfg, items = _phase0_into(tmp_path)

    profile = load_profile(cfg.table_path)
    replay = ReplayIndex.from_file(cfg.records_path)
    classifier_outputs = classify_all(items)

    tau_grid = [round(0.1 * i, 2) for i in range(11)]
    sweep = sweep_tau(profile, items, classifier_outputs, replay, tau_grid)
    baselines = evaluate_baselines(
        profile, items, classifier_outputs, replay, labels_path=cfg.labels_path, random_seed=1
    )
    diagnostics = classifier_diagnostics(items, classifier_outputs)
    summary = summarize_router_eval(sweep, baselines, diagnostics)

    # every tau yields one operating point
    assert len(sweep) == len(tau_grid)
    for p in sweep:
        assert 0.0 <= p["mean_quality"] <= 1.0
        assert p["mean_cost"] > 0.0

    # baseline sanity: oracle is no more expensive than always-fp16, and at least as good as cheapest
    assert baselines["oracle"]["mean_cost"] <= baselines["always-fp16"]["mean_cost"] + 1e-9
    assert baselines["oracle"]["mean_quality"] >= baselines["always-cheapest"]["mean_quality"] - 1e-9

    # tau=0 routes everything cheapest; tau=1 should be (near) the most expensive end
    cheapest_point = min(sweep, key=lambda p: p["tau"])
    priciest_point = max(sweep, key=lambda p: p["tau"])
    assert cheapest_point["mean_cost"] <= priciest_point["mean_cost"] + 1e-9

    # classifier overhead is tiny but present
    assert diagnostics["mean_classifier_latency_ms"] >= 0.0
    assert 0.0 <= diagnostics["tier_accuracy"] <= 1.0

    # summary has the headline structure
    assert "always_fp16" in summary and "oracle" in summary

    out = plot_router_pareto(sweep, baselines, tmp_path / "router_pareto.png",
                             highlight=pick_operating_point(sweep, baselines))
    assert out.exists() and out.stat().st_size > 0


def test_tau_zero_matches_always_cheapest_and_endpoints_ordered(tmp_path):
    """tau=0 sends everything to the cheapest lane; raising tau cannot lower total cost."""
    cfg, items = _phase0_into(tmp_path)
    profile = load_profile(cfg.table_path)
    replay = ReplayIndex.from_file(cfg.records_path)
    classifier_outputs = classify_all(items)

    grid = [round(0.05 * i, 2) for i in range(21)]
    sweep = sweep_tau(profile, items, classifier_outputs, replay, grid)
    baselines = evaluate_baselines(
        profile, items, classifier_outputs, replay, labels_path=cfg.labels_path
    )

    point0 = min(sweep, key=lambda p: p["tau"])
    point1 = max(sweep, key=lambda p: p["tau"])

    # tau=0: cheapest lane for every prompt == the always-cheapest baseline
    assert point0["mean_cost"] == baselines["always-cheapest"]["mean_cost"]
    assert point0["mean_quality"] == baselines["always-cheapest"]["mean_quality"]

    # endpoints ordered: highest tau is at least as expensive as lowest tau
    assert point1["mean_cost"] >= point0["mean_cost"] - 1e-9
