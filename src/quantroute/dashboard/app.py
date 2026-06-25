"""Phase 3 Streamlit dashboard for QuantRoute.

A read-only view over the artifacts written by Phases 0-2 (no backend calls). Launch via
``quantroute-dashboard`` (which runs ``streamlit run`` on this file), or directly with::

    streamlit run src/quantroute/dashboard/app.py -- --outputs outputs

The ``data`` module does all file IO and transforms; this file is presentation only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from quantroute.dashboard import data as dd


def _parse_outputs_dir(default: str = "outputs") -> str:
    """Read ``--outputs`` from the args after Streamlit's ``--`` separator."""
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default=default)
    known, _ = parser.parse_known_args(argv)
    return known.outputs


def _fmt_pct(x: float | None) -> str:
    return "-" if x is None else f"{x * 100:.1f}%"


def _kpi_header(summary: dict | None) -> None:
    st.subheader("Headline")
    if not summary:
        st.info(f"No `{dd.SUMMARY_FILE}` yet - run `quantroute-route-eval` first.")
        return

    cop = summary.get("chosen_operating_point")
    clf = summary.get("classifier", {})
    cols = st.columns(4)
    if cop:
        cols[0].metric("Cost saved vs FP16", _fmt_pct(cop.get("cost_saved_vs_fp16")))
        cols[1].metric("Quality retained vs FP16", _fmt_pct(cop.get("quality_retained_vs_fp16")))
        cols[2].metric("Router overhead", _fmt_pct((cop.get("overhead_pct") or 0.0) / 100.0))
        gap = cop.get("cost_gap_to_oracle")
        cols[3].metric("Cost gap to oracle", "-" if gap is None else f"{gap:+.5f}")
    else:
        cols[0].info("No operating point met the retention target.")

    cols2 = st.columns(4)
    cols2[0].metric("Classifier", str(summary.get("classifier_type", "-")))
    cols2[1].metric("Tier accuracy", _fmt_pct(clf.get("tier_accuracy")))
    cols2[2].metric("Task accuracy", _fmt_pct(clf.get("task_accuracy")))
    lat = clf.get("mean_classifier_latency_ms")
    cols2[3].metric("Overhead (ms/req)", "-" if lat is None else f"{lat:.3f}")

    if cop:
        st.caption(
            f"Operating point at tau={cop.get('tau'):.2f}: "
            f"mean quality {cop.get('mean_quality'):.3f}, mean cost {cop.get('mean_cost'):.5f}."
        )


def _pareto_panel(d: dd.DashboardData) -> None:
    st.subheader("Cost-quality Pareto")
    if d.pareto is None or d.pareto.empty:
        st.info(f"No `{dd.PARETO_FILE}` yet - run `quantroute-route-eval` first.")
        return

    sweep = dd.sweep_series(d.pareto)
    base = dd.baseline_points(d.pareto)

    dominates = dd.router_dominates_fp16(d.pareto)
    if dominates is True:
        st.success("Router dominates always-fp16: matches its quality at lower cost.")
    elif dominates is False:
        st.warning("No router point matches always-fp16 quality below its cost on this data.")

    layers = []
    if not sweep.empty:
        line = (
            alt.Chart(sweep)
            .mark_line(point=True)
            .encode(
                x=alt.X("mean_cost:Q", title="mean cost / request (GPU-seconds-equiv)"),
                y=alt.Y("mean_quality:Q", title="mean quality (realized score)"),
                color=alt.Color("series:N", title="series"),
                tooltip=["series", "tau", "mean_quality", "mean_cost"],
            )
        )
        layers.append(line)
    if not base.empty:
        pts = (
            alt.Chart(base)
            .mark_point(size=140, filled=True, shape="diamond")
            .encode(
                x="mean_cost:Q",
                y="mean_quality:Q",
                color=alt.Color("router:N", title="baseline"),
                tooltip=["router", "mean_quality", "mean_cost"],
            )
        )
        labels = base.rename(columns={"router": "name"})
        text = (
            alt.Chart(labels)
            .mark_text(align="left", dx=8, dy=-6, fontSize=10)
            .encode(x="mean_cost:Q", y="mean_quality:Q", text="name:N")
        )
        layers += [pts, text]

    if layers:
        st.altair_chart(
            alt.layer(*layers).interactive().properties(height=440),
            width="stretch",
        )

    if not sweep.empty and "tau" in sweep.columns:
        series_choice = st.selectbox(
            "Read off an operating point (series)", sorted(sweep["series"].unique())
        )
        chosen = sweep[sweep["series"] == series_choice].dropna(subset=["tau"])
        if not chosen.empty:
            taus = sorted(chosen["tau"].unique())
            tau = st.select_slider("tau", options=taus, value=taus[len(taus) // 2])
            row = chosen[chosen["tau"] == tau].iloc[0]
            c = st.columns(4)
            c[0].metric("tau", f"{tau:.2f}")
            c[1].metric("mean quality", f"{row['mean_quality']:.3f}")
            c[2].metric("mean cost", f"{row['mean_cost']:.5f}")
            if "judged_rate" in row:
                c[3].metric("judged rate", _fmt_pct(float(row["judged_rate"])))


def _classifier_panel(report: dict | None) -> None:
    st.subheader("Learned vs heuristic classifier")
    if not report:
        st.info(
            f"No `{dd.CLASSIFIER_REPORT_FILE}` yet - run `quantroute-train-classifier` first."
        )
        return

    acc = pd.DataFrame(
        [
            {"model": "learned", "metric": "tier", "accuracy": report.get("learned_tier_accuracy", 0.0)},
            {"model": "heuristic", "metric": "tier", "accuracy": report.get("heuristic_tier_accuracy", 0.0)},
            {"model": "learned", "metric": "task", "accuracy": report.get("learned_task_accuracy", 0.0)},
            {"model": "heuristic", "metric": "task", "accuracy": report.get("heuristic_task_accuracy", 0.0)},
        ]
    )
    chart = (
        alt.Chart(acc)
        .mark_bar()
        .encode(
            x=alt.X("metric:N", title=None),
            xOffset="model:N",
            y=alt.Y("accuracy:Q", scale=alt.Scale(domain=[0, 1])),
            color="model:N",
            tooltip=["model", "metric", "accuracy"],
        )
        .properties(height=320)
    )
    st.altair_chart(chart, width="stretch")

    c = st.columns(4)
    c[0].metric("Train items", report.get("n_train", "-"))
    c[1].metric("Test items", report.get("n_test", "-"))
    c[2].metric("Train time (ms)", f"{report.get('train_seconds', 0.0) * 1000:.0f}")
    c[3].metric(
        "Infer (ms/item)",
        f"{report.get('learned_infer_ms_per_item', 0.0):.3f}",
        delta=f"heur {report.get('heuristic_infer_ms_per_item', 0.0):.3f}",
        delta_color="off",
    )


def _escalation_panel(escalation: dict | None, outcomes: pd.DataFrame) -> None:
    st.subheader("Judge + escalation safety net")
    if not escalation:
        st.info(
            f"No `{dd.ESCALATION_FILE}` yet - run `quantroute-route-eval` with the judge enabled."
        )
        return

    c = st.columns(4)
    c[0].metric("Judged rate", _fmt_pct(escalation.get("judged_rate")))
    c[1].metric("Escalation rate", _fmt_pct(escalation.get("escalation_rate")))
    c[2].metric("Failures caught", escalation.get("failures_caught", "-"))
    c[3].metric("False alarms", escalation.get("false_escalations", "-"))
    st.caption(
        f"Total judge cost {escalation.get('total_judge_cost', 0.0):.3f}; "
        f"mean quality gain / escalation {escalation.get('mean_quality_gain_per_escalation', 0.0):+.3f}."
    )

    if not outcomes.empty and "judged" in outcomes.columns:
        judged = outcomes[outcomes["judged"]]
        if not judged.empty:
            st.caption("Judged / escalated requests")
            cols = [
                c
                for c in [
                    "request_id", "chosen_lane", "predicted_tier", "true_tier",
                    "realized_score", "judged_quality", "escalated",
                    "escalated_from", "escalated_to", "judge_cost",
                ]
                if c in judged.columns
            ]
            st.dataframe(judged[cols], width="stretch", hide_index=True)


def _explorer_panel(outcomes: pd.DataFrame) -> None:
    st.subheader("Per-prompt explorer")
    if outcomes.empty:
        st.info(f"No `{dd.OUTCOMES_FILE}` yet - run `quantroute-route-eval` first.")
        return

    filtered = outcomes.copy()
    cols = st.columns(4)
    if "chosen_lane" in filtered.columns:
        lanes = ["(all)"] + sorted(filtered["chosen_lane"].unique().tolist())
        lane = cols[0].selectbox("Lane", lanes)
        if lane != "(all)":
            filtered = filtered[filtered["chosen_lane"] == lane]
    if "tier_correct" in filtered.columns:
        tier_opt = cols[1].selectbox("Tier prediction", ["(all)", "correct", "wrong"])
        if tier_opt == "correct":
            filtered = filtered[filtered["tier_correct"]]
        elif tier_opt == "wrong":
            filtered = filtered[~filtered["tier_correct"]]
    if "judged" in filtered.columns and cols[2].checkbox("Judged only"):
        filtered = filtered[filtered["judged"]]
    if "escalated" in filtered.columns and cols[3].checkbox("Escalated only"):
        filtered = filtered[filtered["escalated"]]

    acc = dd.tier_accuracy_from_outcomes(outcomes)
    if acc is not None:
        st.caption(
            f"Showing {len(filtered)} / {len(outcomes)} prompts. "
            f"Overall tier accuracy (routed set): {acc * 100:.0f}%."
        )
    st.dataframe(filtered, width="stretch", hide_index=True)


def _cost_quality_panel(table: pd.DataFrame | None) -> None:
    if table is None or table.empty:
        return
    st.subheader("Phase-0 lane x tier breakdown")
    score_col = next((c for c in ("mean_score", "score", "quality") if c in table.columns), None)
    if score_col and {"lane", "difficulty_tier"}.issubset(table.columns):
        heat = (
            alt.Chart(table)
            .mark_rect()
            .encode(
                x=alt.X("difficulty_tier:N", title="difficulty tier"),
                y=alt.Y("lane:N", title="lane"),
                color=alt.Color(f"{score_col}:Q", title="mean score"),
                tooltip=list(table.columns),
            )
            .properties(height=320)
        )
        st.altair_chart(heat, width="stretch")
    st.dataframe(table, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(page_title="QuantRoute Dashboard", layout="wide")
    st.title("QuantRoute - Cost-quality routing dashboard")
    st.caption(
        "Read-only view over the Phase 0-2 artifacts. The router picks the cheapest "
        "quantization lane that clears a quality bar, with a sampled judge as a safety net."
    )

    default_dir = _parse_outputs_dir()
    outputs_dir = st.sidebar.text_input("Outputs directory", value=default_dir)
    st.sidebar.caption(
        "Point this at the directory holding `router_summary.json`, `router_pareto.csv`, etc."
    )

    if not Path(outputs_dir).exists():
        st.error(f"Outputs directory `{outputs_dir}` does not exist.")
        st.stop()

    d = dd.load_all(outputs_dir)
    if not d.has_any:
        st.warning(
            f"No QuantRoute artifacts found in `{outputs_dir}`. Run the Phase 0-2 pipeline first "
            "(`quantroute-profile`, `quantroute-table`, `quantroute-train-classifier`, "
            "`quantroute-route-eval`)."
        )
        st.stop()
    if d.missing:
        st.sidebar.warning("Missing artifacts:\n" + "\n".join(f"- `{m}`" for m in d.missing))

    _kpi_header(d.summary)
    st.divider()

    tabs = st.tabs(["Pareto", "Classifier", "Judge / escalation", "Per-prompt", "Phase 0"])
    with tabs[0]:
        _pareto_panel(d)
    with tabs[1]:
        _classifier_panel(d.classifier_report)
    with tabs[2]:
        _escalation_panel(d.escalation, d.outcomes)
    with tabs[3]:
        _explorer_panel(d.outcomes)
    with tabs[4]:
        _cost_quality_panel(d.cost_quality_table)


if __name__ == "__main__":
    main()
