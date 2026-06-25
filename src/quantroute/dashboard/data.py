"""Streamlit-free loaders and transforms for the Phase 3 dashboard.

Every function here is pure and import-light (no ``streamlit``), so the dashboard's
data layer can be unit-tested headlessly. Loaders never raise on a missing artifact:
they return ``None`` / empty frames so the UI can show a "run Phase N first" notice
instead of crashing.

Artifact map (all written to ``outputs/`` by earlier phases):
  router_summary.json      <- Phase 1/2 headline KPIs
  router_pareto.csv        <- tau-sweep + baseline series (the Pareto curve)
  classifier_report.json   <- learned-vs-heuristic accuracy + train/infer cost (Phase 2)
  escalation_analysis.json <- judge/escalation stats (Phase 2)
  routed_outcomes.jsonl    <- per-prompt routed outcomes at the chosen tau
  cost_quality_table.csv   <- optional Phase 0 lane x tier breakdown
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pandas as pd

SUMMARY_FILE = "router_summary.json"
PARETO_FILE = "router_pareto.csv"
CLASSIFIER_REPORT_FILE = "classifier_report.json"
ESCALATION_FILE = "escalation_analysis.json"
OUTCOMES_FILE = "routed_outcomes.jsonl"
COST_QUALITY_FILE = "cost_quality_table.csv"


def _read_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _read_csv(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, OSError):
        return None


def load_summary(outputs_dir: str | Path) -> Optional[dict]:
    """Load ``router_summary.json`` (headline KPIs) or ``None`` if absent."""
    return _read_json(Path(outputs_dir) / SUMMARY_FILE)


def load_pareto(outputs_dir: str | Path) -> Optional[pd.DataFrame]:
    """Load ``router_pareto.csv`` (sweep + baseline series) or ``None`` if absent."""
    return _read_csv(Path(outputs_dir) / PARETO_FILE)


def load_classifier_report(outputs_dir: str | Path) -> Optional[dict]:
    """Load ``classifier_report.json`` (learned-vs-heuristic) or ``None`` if absent."""
    return _read_json(Path(outputs_dir) / CLASSIFIER_REPORT_FILE)


def load_escalation(outputs_dir: str | Path) -> Optional[dict]:
    """Load ``escalation_analysis.json`` (judge/escalation stats) or ``None`` if absent."""
    return _read_json(Path(outputs_dir) / ESCALATION_FILE)


def load_cost_quality_table(outputs_dir: str | Path) -> Optional[pd.DataFrame]:
    """Load the optional Phase-0 ``cost_quality_table.csv`` or ``None`` if absent."""
    return _read_csv(Path(outputs_dir) / COST_QUALITY_FILE)


def load_outcomes(outputs_dir: str | Path) -> pd.DataFrame:
    """Load ``routed_outcomes.jsonl`` into a DataFrame (empty frame if absent)."""
    path = Path(outputs_dir) / OUTCOMES_FILE
    if not path.exists():
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    except (json.JSONDecodeError, OSError):
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if not df.empty and {"predicted_tier", "true_tier"}.issubset(df.columns):
        df["tier_correct"] = df["predicted_tier"] == df["true_tier"]
    return df


# --- derivations -----------------------------------------------------------------


def split_pareto(pareto: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split the long Pareto frame into one frame per ``series`` label.

    The sweep series (``router``, ``learned+judge``, ...) are returned sorted by cost so
    they draw as clean curves; baselines stay as a single ``baseline`` frame of points.
    """
    if pareto is None or pareto.empty or "series" not in pareto.columns:
        return {}
    out: dict[str, pd.DataFrame] = {}
    for series, group in pareto.groupby("series"):
        g = group.copy()
        if "mean_cost" in g.columns:
            g = g.sort_values("mean_cost")
        out[str(series)] = g.reset_index(drop=True)
    return out


def baseline_points(pareto: pd.DataFrame) -> pd.DataFrame:
    """The four baseline points (named by the ``router`` column), or an empty frame."""
    if pareto is None or pareto.empty or "series" not in pareto.columns:
        return pd.DataFrame()
    base = pareto[pareto["series"] == "baseline"].copy()
    return base.reset_index(drop=True)


def sweep_series(pareto: pd.DataFrame) -> pd.DataFrame:
    """All non-baseline (router / router+judge) rows, for drawing curves."""
    if pareto is None or pareto.empty or "series" not in pareto.columns:
        return pd.DataFrame()
    sweep = pareto[pareto["series"] != "baseline"].copy()
    if "mean_cost" in sweep.columns:
        sweep = sweep.sort_values(["series", "mean_cost"])
    return sweep.reset_index(drop=True)


def tier_accuracy_from_outcomes(outcomes: pd.DataFrame) -> Optional[float]:
    """Fraction of prompts whose predicted tier matched the true tier."""
    if outcomes is None or outcomes.empty or "tier_correct" not in outcomes.columns:
        return None
    return float(outcomes["tier_correct"].mean())


def router_dominates_fp16(pareto: pd.DataFrame) -> Optional[bool]:
    """True if some router operating point matches always-fp16 quality at lower cost.

    This is the headline claim of the project: the router curve dominates the
    always-fp16 baseline (same quality, cheaper). ``None`` when the data is missing.
    """
    base = baseline_points(pareto)
    sweep = sweep_series(pareto)
    if base.empty or sweep.empty or "router" not in base.columns:
        return None
    fp16 = base[base["router"] == "always-fp16"]
    if fp16.empty:
        return None
    fp16_q = float(fp16.iloc[0]["mean_quality"])
    fp16_c = float(fp16.iloc[0]["mean_cost"])
    matches = sweep[
        (sweep["mean_quality"] >= fp16_q) & (sweep["mean_cost"] < fp16_c)
    ]
    return bool(len(matches) > 0)


@dataclass
class DashboardData:
    """Bundle of every artifact the dashboard renders, with presence flags."""

    outputs_dir: Path
    summary: Optional[dict] = None
    pareto: Optional[pd.DataFrame] = None
    classifier_report: Optional[dict] = None
    escalation: Optional[dict] = None
    cost_quality_table: Optional[pd.DataFrame] = None
    outcomes: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def missing(self) -> list[str]:
        """Filenames of the core artifacts that are absent (for UI notices)."""
        absent: list[str] = []
        if self.summary is None:
            absent.append(SUMMARY_FILE)
        if self.pareto is None or self.pareto.empty:
            absent.append(PARETO_FILE)
        if self.classifier_report is None:
            absent.append(CLASSIFIER_REPORT_FILE)
        if self.escalation is None:
            absent.append(ESCALATION_FILE)
        if self.outcomes.empty:
            absent.append(OUTCOMES_FILE)
        return absent

    @property
    def has_any(self) -> bool:
        return bool(
            self.summary is not None
            or (self.pareto is not None and not self.pareto.empty)
            or self.classifier_report is not None
            or self.escalation is not None
            or not self.outcomes.empty
        )


def load_all(outputs_dir: str | Path) -> DashboardData:
    """Load every artifact found under ``outputs_dir`` into a :class:`DashboardData`."""
    outputs_dir = Path(outputs_dir)
    return DashboardData(
        outputs_dir=outputs_dir,
        summary=load_summary(outputs_dir),
        pareto=load_pareto(outputs_dir),
        classifier_report=load_classifier_report(outputs_dir),
        escalation=load_escalation(outputs_dir),
        cost_quality_table=load_cost_quality_table(outputs_dir),
        outcomes=load_outcomes(outputs_dir),
    )
