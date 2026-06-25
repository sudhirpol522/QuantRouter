"""Tests for aggregation: cost-quality table, labels, and the end-to-end offline run."""

import json

from quantroute.contracts import ProfileRecord
from quantroute.profiling import load_config, run_profiling
from quantroute.profiling.aggregate import (
    build_cost_quality_table,
    build_prompt_labels,
    lane_cost_ranking,
    records_to_frame,
    summarize,
    write_labels,
    write_table,
)
from quantroute.profiling.plots import plot_pareto

REPO = __import__("pathlib").Path(__file__).resolve().parents[1]


def _rec(rid, lane, tier, cost, score):
    return ProfileRecord(
        request_id=rid,
        lane=lane,
        task_type="qa",
        difficulty_tier=tier,
        output="o",
        latency_ms=10.0,
        output_tokens=5,
        cost=cost,
        score=score,
        correct=score >= 0.5,
    )


def _toy_records():
    # cheap lane good on easy, bad on hard; expensive lane good everywhere
    return [
        _rec("p1", "cheap", "easy", 0.2, 1.0),
        _rec("p1", "pricey", "easy", 1.0, 1.0),
        _rec("p2", "cheap", "hard", 0.2, 0.0),
        _rec("p2", "pricey", "hard", 1.0, 1.0),
    ]


def test_lane_cost_ranking_orders_cheapest_first():
    df = records_to_frame(_toy_records())
    ranking = lane_cost_ranking(df)
    assert list(ranking.index) == ["cheap", "pricey"]


def test_cost_quality_table_has_tier_and_all_rows():
    df = records_to_frame(_toy_records())
    table = build_cost_quality_table(df)
    assert set(table["difficulty_tier"]) == {"easy", "hard", "all"}
    cheap_all = table[(table["lane"] == "cheap") & (table["difficulty_tier"] == "all")].iloc[0]
    assert cheap_all["n"] == 2
    assert cheap_all["mean_score"] == 0.5


def test_prompt_labels_pick_cheapest_passing_lane():
    df = records_to_frame(_toy_records())
    labels = build_prompt_labels(df, tau=0.5)
    by_id = {r["request_id"]: r for r in labels.to_dict(orient="records")}
    assert by_id["p1"]["min_good_lane"] == "cheap"   # cheap clears tau on easy
    assert by_id["p2"]["min_good_lane"] == "pricey"  # only pricey clears tau on hard


def test_summary_reports_savings():
    df = records_to_frame(_toy_records())
    labels = build_prompt_labels(df, tau=0.5)
    summary = summarize(df, labels)
    assert summary["baseline_lane"] == "pricey"
    assert 0.0 < summary["cost_saved_vs_baseline"] <= 1.0
    assert summary["good_enough_coverage"] == 1.0


def test_end_to_end_offline_run(tmp_path):
    cfg = load_config(REPO / "configs" / "profiling.yaml")
    # redirect outputs into the tmp dir so the test is hermetic
    cfg.output_dir = tmp_path

    records = run_profiling(cfg)
    n_prompts = sum(1 for _ in (REPO / "data" / "eval_sample.jsonl").read_text().splitlines() if _.strip())
    assert len(records) == len(cfg.lanes) * n_prompts

    df = records_to_frame(records)
    table = build_cost_quality_table(df)
    labels = build_prompt_labels(df, cfg.tau)
    write_table(table, cfg.table_path)
    write_labels(labels, cfg.labels_path)
    out = plot_pareto(table, cfg.pareto_path)

    assert cfg.records_path.exists()
    assert cfg.table_path.exists()
    assert cfg.labels_path.exists()
    assert out.exists() and out.stat().st_size > 0

    # labels file is valid JSONL with required keys
    first = json.loads(cfg.labels_path.read_text().splitlines()[0])
    assert {"request_id", "min_good_lane", "scores"} <= set(first)
