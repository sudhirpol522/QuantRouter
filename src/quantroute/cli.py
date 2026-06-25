"""Command-line entrypoints for the Phase-0 pipeline.

Three thin commands map to the three stages:
  quantroute-profile  -> run prompts x lanes, write records.jsonl
  quantroute-table    -> aggregate records into cost_quality_table.csv + prompt_labels.jsonl
  quantroute-plots    -> render pareto.png

Each reads the same profiling.yaml so they share lane/dataset/output config.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from quantroute import tracking
from quantroute.profiling import load_config, run_profiling
from quantroute.profiling.aggregate import (
    build_cost_quality_table,
    build_prompt_labels,
    records_to_frame,
    summarize,
    write_labels,
    write_table,
)
from quantroute.profiling.plots import plot_pareto
from quantroute.telemetry.store import read_records


def _add_config_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        default="configs/profiling.yaml",
        help="Path to profiling.yaml (default: configs/profiling.yaml).",
    )


def profile_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Phase-0 profiling sweep.")
    _add_config_arg(parser)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    print(
        f"Profiling {len(cfg.lanes)} lanes "
        f"[{', '.join(l.id for l in cfg.lanes)}] -> {cfg.records_path}"
    )

    with tracking.maybe_run(cfg.tracking.enabled, cfg.tracking.experiment, "profile") as run:
        tracking.log_params(
            run, {"n_lanes": len(cfg.lanes), "tau": cfg.tau, "seed": cfg.seed}
        )
        records = run_profiling(cfg, progress=lambda m: print(f"  {m}"))
        tracking.log_artifact(run, cfg.records_path)

    print(f"Wrote {len(records)} records to {cfg.records_path}")
    return 0


def table_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the cost-quality table + labels.")
    _add_config_arg(parser)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    df = records_to_frame(read_records(cfg.records_path))

    table = build_cost_quality_table(df)
    labels = build_prompt_labels(df, cfg.tau)
    write_table(table, cfg.table_path)
    write_labels(labels, cfg.labels_path)

    summary = summarize(df, labels)
    summary_path = Path(cfg.output_dir) / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with tracking.maybe_run(cfg.tracking.enabled, cfg.tracking.experiment, "table") as run:
        tracking.log_metrics(run, summary)
        tracking.log_artifact(run, cfg.table_path)
        tracking.log_artifact(run, cfg.labels_path)

    print(f"Cost-quality table -> {cfg.table_path}")
    print(f"Prompt labels      -> {cfg.labels_path}")
    print(f"Summary            -> {summary_path}")
    print(
        f"Oracle router cost saved vs '{summary['baseline_lane']}': "
        f"{summary['cost_saved_vs_baseline'] * 100:.1f}% "
        f"(coverage {summary['good_enough_coverage'] * 100:.1f}%)"
    )
    return 0


def plots_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render the cost-vs-quality Pareto plot.")
    _add_config_arg(parser)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    df = records_to_frame(read_records(cfg.records_path))
    table = build_cost_quality_table(df)
    out = plot_pareto(table, cfg.pareto_path)

    with tracking.maybe_run(cfg.tracking.enabled, cfg.tracking.experiment, "plots") as run:
        tracking.log_artifact(run, out)

    print(f"Pareto plot -> {out}")
    return 0


# --- Phase 2: classifier training CLI ------------------------------------------------


def train_classifier_main(argv: list[str] | None = None) -> int:
    """Train the learned classifier and report held-out accuracy vs the heuristic."""
    parser = argparse.ArgumentParser(description="Train the learned difficulty classifier.")
    parser.add_argument("--config", default="configs/classifier.yaml")
    args = parser.parse_args(argv)

    import yaml

    from quantroute.classifier.train import train_classifier
    from quantroute.eval.datasets import load_dataset

    base = Path.cwd()
    with Path(args.config).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    dataset = dict(raw["dataset"])
    if dataset.get("source", "bundled") == "bundled" and "path" in dataset:
        dataset["path"] = str(base / dataset["path"])
    items = load_dataset(dataset)

    model, report = train_classifier(
        items, test_frac=raw.get("test_frac", 0.25), seed=raw.get("seed", 0)
    )

    model_path = base / raw["model_path"]
    report_path = base / raw["report_path"]
    model.save(model_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    print(f"Model  -> {model_path}")
    print(f"Report -> {report_path}")
    print(
        f"Held-out tier accuracy: learned {report.learned_tier_accuracy*100:.0f}% "
        f"vs heuristic {report.heuristic_tier_accuracy*100:.0f}%  |  "
        f"task: learned {report.learned_task_accuracy*100:.0f}% "
        f"vs heuristic {report.heuristic_task_accuracy*100:.0f}%"
    )
    print(
        f"Train {report.train_seconds*1000:.0f} ms; "
        f"infer {report.learned_infer_ms_per_item:.3f} ms/item "
        f"(heuristic {report.heuristic_infer_ms_per_item:.3f} ms/item)"
    )
    return 0


# --- Phase 3: dashboard CLI ----------------------------------------------------------


def dashboard_main(argv: list[str] | None = None) -> int:
    """Launch the read-only Streamlit dashboard over the outputs/ artifacts."""
    parser = argparse.ArgumentParser(description="Launch the QuantRoute Streamlit dashboard.")
    parser.add_argument(
        "--outputs",
        default="outputs",
        help="Directory holding the Phase 0-2 artifacts (default: outputs).",
    )
    parser.add_argument(
        "--port", type=int, default=8501, help="Port for the Streamlit server (default: 8501)."
    )
    args = parser.parse_args(argv)

    import importlib.util
    import subprocess
    import sys

    if importlib.util.find_spec("streamlit") is None:
        print(
            "Streamlit is not installed. Install the dashboard extra:\n"
            '  uv pip install -e ".[dashboard]"   # or: pip install -e ".[dashboard]"',
            file=sys.stderr,
        )
        return 1

    app_path = Path(__file__).resolve().parent / "dashboard" / "app.py"
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(app_path),
        "--server.port", str(args.port),
        "--", "--outputs", str(args.outputs),
    ]
    return subprocess.call(cmd)


# --- Phase 1: router CLIs ------------------------------------------------------------


def route_main(argv: list[str] | None = None) -> int:
    """Single-request demo: classify a prompt and show the routing decision."""
    parser = argparse.ArgumentParser(description="Classify + route a single prompt (demo).")
    parser.add_argument("--config", default="configs/router.yaml")
    parser.add_argument("--prompt", required=True, help="The request text to route.")
    parser.add_argument("--tau", type=float, default=0.8, help="Quality threshold.")
    args = parser.parse_args(argv)

    from quantroute.classifier import HeuristicClassifier
    from quantroute.contracts import EvalItem
    from quantroute.router import ThresholdRouter, load_profile
    from quantroute.router.config import load_router_config

    cfg = load_router_config(args.config)
    profile = load_profile(cfg.profile_table)
    item = EvalItem(request_id="adhoc", prompt=args.prompt, task_type="qa", difficulty_tier="easy")
    co = HeuristicClassifier().classify(item)
    decision = ThresholdRouter(profile, args.tau).route(co)

    print(f"classifier: tier={co.tier.value} task={co.task_type} "
          f"difficulty={co.difficulty:.2f} conf={co.confidence:.2f} "
          f"({co.classifier_latency_ms:.3f} ms)")
    print(f"decision  : lane={decision.chosen_lane} "
          f"predicted_quality={decision.predicted_quality:.3f} "
          f"predicted_cost={decision.predicted_cost:.5f} fallback={decision.fallback_lane}")
    print(f"reason    : {decision.reason}")
    return 0


def infer_main(argv: list[str] | None = None) -> int:
    """Live end-to-end inference: classify -> route -> generate on the chosen lane.

    Unlike route-eval (which replays precomputed records), this calls the real backend for the
    routed lane, so it needs the lanes' endpoints reachable (e.g. vLLM via an SSH tunnel).
    """
    parser = argparse.ArgumentParser(description="Route a prompt and generate the answer live.")
    parser.add_argument("--config", default="configs/router_vllm.yaml")
    parser.add_argument("--prompt", required=True, help="The request text.")
    parser.add_argument("--tau", type=float, default=0.5, help="Quality threshold.")
    parser.add_argument("--task-type", default="qa", help="Task type hint for the classifier.")
    parser.add_argument("--judge", action="store_true", help="Run the sampled judge + escalate if bad.")
    args = parser.parse_args(argv)

    from quantroute.backends import build_backend
    from quantroute.contracts import EvalItem, ProfileRecord
    from quantroute.router import ThresholdRouter, load_profile
    from quantroute.router.config import load_router_config

    cfg = load_router_config(args.config)
    lane_map = cfg.lane_map()
    if not lane_map:
        raise ValueError(
            f"{args.config} has no 'lanes_config'; add one (e.g. configs/lanes_vllm.yaml) so "
            "infer knows each lane's endpoint."
        )

    profile = load_profile(cfg.profile_table)
    classifier, clf_kind = _build_classifier(cfg)
    item = EvalItem(
        request_id="live", prompt=args.prompt, task_type=args.task_type, difficulty_tier="easy"
    )
    co = classifier.classify(item)
    decision = ThresholdRouter(profile, args.tau).route(co)

    print(f"classifier ({clf_kind}): tier={co.tier.value} task={co.task_type} "
          f"conf={co.confidence:.2f} ({co.classifier_latency_ms:.2f} ms)")
    print(f"routed -> {decision.chosen_lane}  ({decision.reason})")

    def _run(lane_id: str) -> "tuple[str, float, float, int]":
        lane = lane_map.get(lane_id)
        if lane is None:
            raise KeyError(f"Lane '{lane_id}' not found in lanes_config {[*lane_map]}.")
        backend = build_backend(lane)
        try:
            r = backend.generate(item)
            return r.output, r.latency_ms, r.cost, r.output_tokens
        finally:
            backend.close()

    output, latency_ms, cost, tokens = _run(decision.chosen_lane)
    total_cost = cost
    print(f"\n--- answer ({decision.chosen_lane}, {tokens} tok, {latency_ms:.0f} ms, "
          f"cost {cost:.5f}) ---\n{output}\n")

    if args.judge:
        from quantroute.contracts import EvalItem as _EI  # noqa: F401
        judge, _ = _build_judge(cfg, profile)
        record = ProfileRecord(
            request_id=item.request_id, lane=decision.chosen_lane, task_type=item.task_type,
            difficulty_tier=item.difficulty_tier, output=output, latency_ms=latency_ms,
            output_tokens=tokens, cost=cost, score=0.0, correct=False,
        )
        verdict = judge.verify(item, record)
        total_cost += verdict.judge_cost
        print(f"judge: quality={verdict.judged_quality:.2f} "
              f"verdict={'good' if verdict.verdict_good else 'BAD'} "
              f"(+{verdict.judge_cost:.5f} cost)")
        if not verdict.verdict_good and decision.fallback_lane != decision.chosen_lane:
            esc_out, esc_lat, esc_cost, esc_tok = _run(decision.fallback_lane)
            total_cost += esc_cost
            print(f"\n--- escalated to {decision.fallback_lane} "
                  f"({esc_tok} tok, {esc_lat:.0f} ms, cost {esc_cost:.5f}) ---\n{esc_out}\n")

    print(f"total cost: {total_cost:.5f} (GPU-seconds-equivalent)")
    return 0


def _build_classifier(cfg):
    """Construct the configured classifier (heuristic by default, learned if a model is set)."""
    from quantroute.classifier import HeuristicClassifier, LearnedClassifier

    if cfg.classifier.type == "learned":
        if not cfg.classifier.model_path:
            raise ValueError("classifier.type=learned requires classifier.model_path.")
        return LearnedClassifier.load(cfg.classifier.model_path), "learned"
    return HeuristicClassifier(), "heuristic"


def _build_judge(cfg, profile):
    from quantroute.judge.mock import MockJudge
    from quantroute.judge.sampling import SamplingPolicy

    j = cfg.judge
    if j.backend == "mock":
        judge = MockJudge(
            accuracy=j.accuracy,
            good_threshold=j.good_threshold,
            cost=j.cost,
            latency_ms=j.latency_ms,
            seed=cfg.random_seed,
        )
    elif j.backend == "openai_compat":
        from quantroute.contracts import LaneConfig
        from quantroute.judge.llm import LLMJudge

        lane = LaneConfig(
            id="judge", base_model=profile.most_expensive_lane,
            api_model=j.api_model, quant="fp16",
            backend="openai_compat", endpoint=j.endpoint or "http://localhost:8000/v1",
        )
        judge = LLMJudge(lane, good_threshold=j.good_threshold, cost=j.cost)
    else:
        raise ValueError(f"Unknown judge backend '{j.backend}'")
    sampling = SamplingPolicy(j.sample_rate, j.low_confidence_threshold)
    return judge, sampling


def _sweep_with_judge(cfg, profile, items, classifier_outputs, replay):
    """Per-tau operating points for the router wrapped in the judge/escalation engine."""
    from quantroute.router import EscalationEngine, MutableProfile, ThresholdRouter

    judge, sampling = _build_judge(cfg, profile)
    points = []
    for tau in cfg.tau_grid:
        live_profile = (
            MutableProfile.from_profile(profile, alpha=cfg.recalibration.alpha)
            if cfg.recalibration.enabled
            else profile
        )
        router = ThresholdRouter(live_profile, tau)
        engine = EscalationEngine(
            router, judge, sampling, replay,
            recalibrate=live_profile if cfg.recalibration.enabled else None,
            name="router+judge",
        )
        _, point = engine.evaluate(items, classifier_outputs)
        point["tau"] = tau
        points.append(point)
    return points, judge, sampling


def route_eval_main(argv: list[str] | None = None) -> int:
    """Sweep tau, evaluate baselines, optionally add judge/escalation; write Pareto + summary."""
    parser = argparse.ArgumentParser(description="Evaluate the router (tau sweep + baselines).")
    parser.add_argument("--config", default="configs/router.yaml")
    args = parser.parse_args(argv)

    from quantroute.eval.datasets import load_dataset
    from quantroute.router import EscalationEngine, ThresholdRouter, load_profile
    from quantroute.router.config import load_router_config
    from quantroute.router.evaluate import (
        ReplayIndex,
        classifier_diagnostics,
        classify_all,
        escalation_analysis,
        evaluate_baselines,
        evaluate_router,
        pick_operating_point,
        summarize_router_eval,
        sweep_tau,
    )
    from quantroute.router.plots import plot_router_pareto

    cfg = load_router_config(args.config)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    profile = load_profile(cfg.profile_table)
    replay = ReplayIndex.from_file(cfg.records)
    items = load_dataset(cfg.dataset)
    classifier, clf_kind = _build_classifier(cfg)
    classifier_outputs = classify_all(items, classifier)

    sweep = sweep_tau(profile, items, classifier_outputs, replay, cfg.tau_grid)
    baselines = evaluate_baselines(
        profile, items, classifier_outputs, replay,
        labels_path=cfg.labels, random_seed=cfg.random_seed,
    )
    diagnostics = classifier_diagnostics(items, classifier_outputs)
    summary = summarize_router_eval(sweep, baselines, diagnostics, retention=cfg.retention_target)
    summary["classifier_type"] = clf_kind

    extra_sweeps = {}
    judge_sweep = None
    if cfg.judge.enabled:
        judge_sweep, judge, sampling = _sweep_with_judge(cfg, profile, items, classifier_outputs, replay)
        extra_sweeps[f"{clf_kind}+judge"] = judge_sweep

    _write_pareto_csv(cfg.pareto_csv, sweep, baselines, extra_sweeps)

    # routed outcomes at the chosen (or median) tau
    chosen = pick_operating_point(sweep, baselines, retention=cfg.retention_target)
    ref_tau = chosen["tau"] if chosen else cfg.tau_grid[len(cfg.tau_grid) // 2]

    if cfg.judge.enabled:
        from quantroute.router import MutableProfile

        live = (
            MutableProfile.from_profile(profile, alpha=cfg.recalibration.alpha)
            if cfg.recalibration.enabled else profile
        )
        engine = EscalationEngine(
            ThresholdRouter(live, ref_tau), judge, sampling, replay,
            recalibrate=live if cfg.recalibration.enabled else None,
        )
        outcomes, _ = engine.evaluate(items, classifier_outputs)
        analysis = escalation_analysis(outcomes)
        cfg.escalation_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
        summary["escalation"] = analysis
    else:
        outcomes, _ = evaluate_router(ThresholdRouter(profile, ref_tau), items, classifier_outputs, replay)

    _write_outcomes(cfg.outcomes_path, outcomes)
    cfg.summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_router_pareto(sweep, baselines, cfg.pareto_png, highlight=chosen, extra_sweeps=extra_sweeps)

    print(f"Classifier    : {clf_kind}")
    print(f"Pareto curve  -> {cfg.pareto_csv}")
    print(f"Pareto plot   -> {cfg.pareto_png}")
    print(f"Outcomes      -> {cfg.outcomes_path} (tau={ref_tau:.2f})")
    print(f"Summary       -> {cfg.summary_path}")
    print(
        f"Classifier: tier_acc={diagnostics['tier_accuracy']*100:.0f}% "
        f"task_acc={diagnostics['task_accuracy']*100:.0f}% "
        f"overhead={diagnostics['mean_classifier_latency_ms']:.3f} ms/req"
    )
    cop = summary.get("chosen_operating_point")
    if cop:
        print(
            f"Operating point tau={cop['tau']:.2f}: "
            f"cost saved vs FP16 {cop['cost_saved_vs_fp16']*100:.1f}% at "
            f"{cop['quality_retained_vs_fp16']*100:.1f}% quality retained"
        )
    if cfg.judge.enabled:
        a = summary["escalation"]
        print(
            f"Judge/escalation -> {cfg.escalation_path}: "
            f"judged {a['judged_rate']*100:.0f}%, escalated {a['escalation_rate']*100:.0f}%, "
            f"caught {a['failures_caught']} failures ({a['false_escalations']} false alarms)"
        )
    return 0


def _write_pareto_csv(path, sweep, baselines, extra_sweeps=None) -> None:
    import pandas as pd

    rows = [{"series": "router", **p} for p in sweep]
    for label, pts in (extra_sweeps or {}).items():
        rows += [{"series": label, **p} for p in pts]
    rows += [{"series": "baseline", **p} for p in baselines.values()]
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_outcomes(path, outcomes) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for o in outcomes:
            f.write(o.model_dump_json() + "\n")
