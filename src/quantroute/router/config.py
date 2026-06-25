"""Load the Phase-1 router evaluation configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field

from quantroute.contracts import LaneConfig


class ClassifierSettings(BaseModel):
    type: str = "heuristic"  # heuristic | learned
    model_path: Path | None = None


class JudgeSettings(BaseModel):
    enabled: bool = False
    backend: str = "mock"  # mock | openai_compat
    accuracy: float = 0.9
    good_threshold: float = 0.5
    cost: float = 0.02
    latency_ms: float = 40.0
    sample_rate: float = 0.05
    low_confidence_threshold: float = 0.4
    escalate: bool = True
    # openai_compat judge only: the OpenAI-compatible endpoint and served model name to grade
    # with. Defaults keep the previous hardcoded behaviour (localhost:8000, the strongest lane).
    endpoint: Optional[str] = None
    api_model: Optional[str] = None


class RecalibrationSettings(BaseModel):
    enabled: bool = False
    alpha: float = 0.3


class RouterEvalConfig(BaseModel):
    profile_table: Path
    records: Path
    labels: Path
    dataset: dict[str, Any]
    tau_grid: list[float]
    random_seed: int = 0
    retention_target: float = 0.95
    output_dir: Path = Path("outputs")
    classifier: ClassifierSettings = Field(default_factory=ClassifierSettings)
    judge: JudgeSettings = Field(default_factory=JudgeSettings)
    recalibration: RecalibrationSettings = Field(default_factory=RecalibrationSettings)
    # Lane definitions (endpoints) for live inference; only needed by quantroute-infer.
    lanes: list[LaneConfig] = Field(default_factory=list)

    def lane_map(self) -> dict[str, LaneConfig]:
        return {lane.id: lane for lane in self.lanes}

    @property
    def pareto_csv(self) -> Path:
        return self.output_dir / "router_pareto.csv"

    @property
    def pareto_png(self) -> Path:
        return self.output_dir / "router_pareto.png"

    @property
    def summary_path(self) -> Path:
        return self.output_dir / "router_summary.json"

    @property
    def outcomes_path(self) -> Path:
        return self.output_dir / "routed_outcomes.jsonl"

    @property
    def escalation_path(self) -> Path:
        return self.output_dir / "escalation_analysis.json"


def _frange(start: float, stop: float, step: float) -> list[float]:
    vals: list[float] = []
    x = start
    # inclusive of stop within float tolerance
    while x <= stop + 1e-9:
        vals.append(round(x, 6))
        x += step
    return vals


def load_router_config(path: str | Path, *, base_dir: Optional[Path] = None) -> RouterEvalConfig:
    base = Path(base_dir) if base_dir else Path.cwd()
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    tau_cfg = raw["tau_grid"]
    if isinstance(tau_cfg, dict):
        tau_grid = _frange(tau_cfg["start"], tau_cfg["stop"], tau_cfg["step"])
    else:
        tau_grid = list(tau_cfg)

    dataset = dict(raw["dataset"])
    if dataset.get("source", "bundled") == "bundled" and "path" in dataset:
        dataset["path"] = str(base / dataset["path"])

    classifier = ClassifierSettings.model_validate(raw.get("classifier", {}))
    if classifier.model_path is not None:
        classifier.model_path = base / classifier.model_path

    lanes: list[LaneConfig] = []
    lanes_ref = raw.get("lanes_config")
    if lanes_ref:
        with (base / lanes_ref).open("r", encoding="utf-8") as f:
            lanes = [LaneConfig.model_validate(d) for d in yaml.safe_load(f)["lanes"]]

    return RouterEvalConfig(
        profile_table=base / raw["profile_table"],
        records=base / raw["records"],
        labels=base / raw["labels"],
        dataset=dataset,
        tau_grid=tau_grid,
        random_seed=raw.get("random_seed", 0),
        retention_target=raw.get("retention_target", 0.95),
        output_dir=base / raw.get("output_dir", "outputs"),
        classifier=classifier,
        judge=JudgeSettings.model_validate(raw.get("judge", {})),
        recalibration=RecalibrationSettings.model_validate(raw.get("recalibration", {})),
        lanes=lanes,
    )
