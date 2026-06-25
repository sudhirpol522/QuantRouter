"""Load and validate the profiling + lanes configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field

from quantroute.contracts import LaneConfig


class TrackingConfig(BaseModel):
    enabled: bool = False
    experiment: str = "quantroute-phase0"


class ProfilingConfig(BaseModel):
    lanes: list[LaneConfig]
    dataset: dict[str, Any]
    scorers: dict[str, str]
    tau: float = 0.5
    seed: int = 0
    output_dir: Path = Path("outputs")
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)

    # Convenience derived paths -----------------------------------------------------
    @property
    def records_path(self) -> Path:
        return self.output_dir / "records.jsonl"

    @property
    def table_path(self) -> Path:
        return self.output_dir / "cost_quality_table.csv"

    @property
    def labels_path(self) -> Path:
        return self.output_dir / "prompt_labels.jsonl"

    @property
    def pareto_path(self) -> Path:
        return self.output_dir / "pareto.png"

    def scorer_for(self, task_type: str) -> str:
        if task_type not in self.scorers:
            raise ValueError(
                f"No scorer configured for task_type '{task_type}'. "
                f"Add it under 'scorers' in the profiling config."
            )
        return self.scorers[task_type]


def _read_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(path: str | Path, *, base_dir: Optional[Path] = None) -> ProfilingConfig:
    """Load profiling.yaml and the referenced lanes.yaml into a ProfilingConfig.

    Relative paths inside the config are resolved against ``base_dir`` (defaults to the
    current working directory) so the CLIs work from the repo root.
    """
    base = Path(base_dir) if base_dir else Path.cwd()
    raw = _read_yaml(path)

    lanes_ref = raw.get("lanes_config")
    if not lanes_ref:
        raise ValueError("profiling config must reference 'lanes_config'.")
    lanes_raw = _read_yaml(base / lanes_ref)
    lanes = [LaneConfig.model_validate(d) for d in lanes_raw["lanes"]]

    dataset = dict(raw["dataset"])
    if dataset.get("source", "bundled") == "bundled" and "path" in dataset:
        dataset["path"] = str(base / dataset["path"])

    return ProfilingConfig(
        lanes=lanes,
        dataset=dataset,
        scorers=raw.get("scorers", {}),
        tau=raw.get("tau", 0.5),
        seed=raw.get("seed", 0),
        output_dir=base / raw.get("output_dir", "outputs"),
        tracking=TrackingConfig.model_validate(raw.get("tracking", {})),
    )
