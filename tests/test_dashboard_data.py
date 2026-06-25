"""Phase 3: tests for the streamlit-free dashboard data layer.

These cover the loaders (parsing + graceful handling of missing/corrupt files) and the
derived stats the UI relies on. They never import or run ``streamlit``, so the suite
stays headless and fast.
"""

import json

import pandas as pd

from quantroute.dashboard import data as dd


def _write(path, text):
    path.write_text(text, encoding="utf-8")


def _seed_outputs(tmp_path):
    """Write a minimal-but-realistic set of artifacts mirroring the real schemas."""
    _write(
        tmp_path / dd.SUMMARY_FILE,
        json.dumps(
            {
                "n_prompts": 40,
                "classifier_type": "learned",
                "classifier": {
                    "tier_accuracy": 0.825,
                    "task_accuracy": 0.975,
                    "mean_classifier_latency_ms": 0.43,
                },
                "chosen_operating_point": {
                    "tau": 0.45,
                    "mean_quality": 0.875,
                    "mean_cost": 0.0157,
                    "cost_saved_vs_fp16": 0.78,
                    "quality_retained_vs_fp16": 0.97,
                    "overhead_pct": 0.099,
                    "cost_gap_to_oracle": -0.004,
                },
                "escalation": {"judged_rate": 0.275, "escalation_rate": 0.025},
            }
        ),
    )
    pareto = pd.DataFrame(
        [
            {"series": "router", "router": "router", "tau": 0.0, "mean_cost": 0.0139, "mean_quality": 0.85, "judged_rate": 0.0},
            {"series": "router", "router": "router", "tau": 0.75, "mean_cost": 0.0249, "mean_quality": 0.925, "judged_rate": 0.0},
            {"series": "learned+judge", "router": "router+judge", "tau": 0.6, "mean_cost": 0.0297, "mean_quality": 0.925, "judged_rate": 0.275},
            {"series": "baseline", "router": "always-cheapest", "tau": None, "mean_cost": 0.0139, "mean_quality": 0.85, "judged_rate": 0.0},
            {"series": "baseline", "router": "always-fp16", "tau": None, "mean_cost": 0.0724, "mean_quality": 0.9, "judged_rate": 0.0},
            {"series": "baseline", "router": "oracle", "tau": None, "mean_cost": 0.0198, "mean_quality": 1.0, "judged_rate": 0.0},
        ]
    )
    pareto.to_csv(tmp_path / dd.PARETO_FILE, index=False)
    _write(
        tmp_path / dd.CLASSIFIER_REPORT_FILE,
        json.dumps(
            {
                "n_train": 30,
                "n_test": 10,
                "learned_tier_accuracy": 0.3,
                "learned_task_accuracy": 0.9,
                "heuristic_tier_accuracy": 0.4,
                "heuristic_task_accuracy": 1.0,
                "train_seconds": 0.46,
                "learned_infer_ms_per_item": 0.41,
                "heuristic_infer_ms_per_item": 0.012,
            }
        ),
    )
    _write(
        tmp_path / dd.ESCALATION_FILE,
        json.dumps(
            {
                "n": 40,
                "judged_rate": 0.275,
                "escalation_rate": 0.025,
                "failures_caught": 0,
                "false_escalations": 1,
                "total_judge_cost": 0.22,
            }
        ),
    )
    outcomes = [
        {"request_id": "a", "chosen_lane": "L1", "predicted_tier": "easy", "true_tier": "easy", "realized_score": 1.0, "judged": False, "escalated": False},
        {"request_id": "b", "chosen_lane": "L1", "predicted_tier": "hard", "true_tier": "easy", "realized_score": 0.5, "judged": True, "escalated": True},
        {"request_id": "c", "chosen_lane": "L2", "predicted_tier": "medium", "true_tier": "medium", "realized_score": 0.9, "judged": True, "escalated": False},
        {"request_id": "d", "chosen_lane": "L2", "predicted_tier": "easy", "true_tier": "hard", "realized_score": 0.2, "judged": False, "escalated": False},
    ]
    _write(
        tmp_path / dd.OUTCOMES_FILE,
        "\n".join(json.dumps(o) for o in outcomes) + "\n",
    )


def test_loaders_parse_seeded_artifacts(tmp_path):
    _seed_outputs(tmp_path)
    d = dd.load_all(tmp_path)

    assert d.has_any
    assert d.missing == []
    assert d.summary["classifier_type"] == "learned"
    assert isinstance(d.pareto, pd.DataFrame) and len(d.pareto) == 6
    assert d.classifier_report["n_train"] == 30
    assert d.escalation["judged_rate"] == 0.275
    assert len(d.outcomes) == 4
    assert "tier_correct" in d.outcomes.columns


def test_missing_files_handled_gracefully(tmp_path):
    d = dd.load_all(tmp_path)  # empty directory

    assert d.summary is None
    assert d.pareto is None
    assert d.classifier_report is None
    assert d.escalation is None
    assert d.outcomes.empty
    assert not d.has_any
    # all five core artifacts reported missing
    assert set(d.missing) == {
        dd.SUMMARY_FILE,
        dd.PARETO_FILE,
        dd.CLASSIFIER_REPORT_FILE,
        dd.ESCALATION_FILE,
        dd.OUTCOMES_FILE,
    }


def test_corrupt_json_returns_none(tmp_path):
    _write(tmp_path / dd.SUMMARY_FILE, "{not valid json")
    assert dd.load_summary(tmp_path) is None


def test_split_and_baseline_helpers(tmp_path):
    _seed_outputs(tmp_path)
    pareto = dd.load_pareto(tmp_path)

    split = dd.split_pareto(pareto)
    assert set(split) == {"router", "learned+judge", "baseline"}
    # sweep series sorted ascending by cost
    router = split["router"]
    assert list(router["mean_cost"]) == sorted(router["mean_cost"])

    base = dd.baseline_points(pareto)
    assert set(base["router"]) == {"always-cheapest", "always-fp16", "oracle"}

    sweep = dd.sweep_series(pareto)
    assert "baseline" not in set(sweep["series"])
    assert len(sweep) == 3


def test_router_dominates_fp16(tmp_path):
    _seed_outputs(tmp_path)
    pareto = dd.load_pareto(tmp_path)
    # router @ tau 0.75 has quality 0.925 >= fp16 0.9 at cost 0.0249 < 0.0724
    assert dd.router_dominates_fp16(pareto) is True


def test_router_dominates_fp16_none_without_data():
    assert dd.router_dominates_fp16(pd.DataFrame()) is None


def test_tier_accuracy_from_outcomes(tmp_path):
    _seed_outputs(tmp_path)
    outcomes = dd.load_outcomes(tmp_path)
    # 2 of 4 predicted tiers match the true tier
    assert dd.tier_accuracy_from_outcomes(outcomes) == 0.5


def test_tier_accuracy_none_when_empty():
    assert dd.tier_accuracy_from_outcomes(pd.DataFrame()) is None
