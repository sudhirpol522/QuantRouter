"""End-to-end Phase-2: learned classifier + judge/escalation over replayed Phase-0 records."""

from pathlib import Path

from quantroute.classifier import LearnedClassifier
from quantroute.eval.datasets import load_dataset
from quantroute.judge.mock import MockJudge
from quantroute.judge.sampling import SamplingPolicy
from quantroute.profiling import load_config, run_profiling
from quantroute.profiling.aggregate import (
    build_cost_quality_table,
    build_prompt_labels,
    records_to_frame,
    write_labels,
    write_table,
)
from quantroute.router import EscalationEngine, MutableProfile, ThresholdRouter, load_profile
from quantroute.router.evaluate import (
    ReplayIndex,
    classify_all,
    escalation_analysis,
    evaluate_router,
)
from quantroute.router.plots import plot_router_pareto

REPO = Path(__file__).resolve().parents[1]


def _phase0(tmp_path):
    cfg = load_config(REPO / "configs" / "profiling.yaml")
    cfg.output_dir = tmp_path
    df = records_to_frame(run_profiling(cfg))
    write_table(build_cost_quality_table(df), cfg.table_path)
    write_labels(build_prompt_labels(df, cfg.tau), cfg.labels_path)
    return cfg, load_dataset(cfg.dataset)


def test_learned_classifier_drop_in(tmp_path):
    cfg, items = _phase0(tmp_path)
    model = LearnedClassifier.fit(
        prompts=[i.prompt for i in items],
        tier_labels=[i.difficulty_tier.value for i in items],
        task_labels=[i.task_type for i in items],
    )
    profile = load_profile(cfg.table_path)
    replay = ReplayIndex.from_file(cfg.records_path)
    cos = classify_all(items, model)  # learned classifier is a drop-in
    outcomes, point = evaluate_router(ThresholdRouter(profile, 0.7), items, cos, replay)
    assert len(outcomes) == len(items)
    assert 0.0 <= point["mean_quality"] <= 1.0


def test_judge_escalation_improves_quality(tmp_path):
    cfg, items = _phase0(tmp_path)
    profile = load_profile(cfg.table_path)
    replay = ReplayIndex.from_file(cfg.records_path)
    cos = classify_all(items)  # heuristic is fine for this invariant

    tau = 0.6
    base_outcomes, base_pt = evaluate_router(ThresholdRouter(profile, tau), items, cos, replay)

    engine = EscalationEngine(
        ThresholdRouter(profile, tau),
        MockJudge(accuracy=1.0, good_threshold=0.5),   # perfect judge -> only true catches
        SamplingPolicy(sample_rate=1.0, low_confidence_threshold=1.1),  # judge everything
        replay,
    )
    esc_outcomes, esc_pt = engine.evaluate(items, cos)

    analysis = escalation_analysis(esc_outcomes)
    # with a perfect judge that judges everything, realized quality cannot drop and cost cannot fall
    assert esc_pt["mean_quality"] >= base_pt["mean_quality"] - 1e-9
    assert esc_pt["mean_cost"] >= base_pt["mean_cost"] - 1e-9
    assert analysis["escalation_rate"] >= 0.0
    assert esc_pt["escalation_rate"] == analysis["escalation_rate"]


def test_recalibration_runs_and_plot(tmp_path):
    cfg, items = _phase0(tmp_path)
    profile = load_profile(cfg.table_path)
    replay = ReplayIndex.from_file(cfg.records_path)
    cos = classify_all(items)

    live = MutableProfile.from_profile(profile, alpha=0.3)
    engine = EscalationEngine(
        ThresholdRouter(live, 0.6),
        MockJudge(accuracy=0.9),
        SamplingPolicy(sample_rate=1.0, low_confidence_threshold=0.6),
        replay,
        recalibrate=live,
    )
    outcomes, point = engine.evaluate(items, cos)
    assert point["judged_rate"] > 0.0

    # a 3-curve plot renders (router-only sweep + a judge sweep stand-in + baselines point)
    sweep = [point]
    baselines = {"always-fp16": {"mean_cost": 0.07, "mean_quality": 0.9},
                 "oracle": {"mean_cost": 0.02, "mean_quality": 1.0}}
    out = plot_router_pareto(sweep, baselines, tmp_path / "p.png", extra_sweeps={"learned+judge": sweep})
    assert out.exists() and out.stat().st_size > 0
