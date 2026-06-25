"""Optional MLflow tracking for the profiling sweeps.

Enabled via ``tracking.enabled: true`` in profiling.yaml and ``pip install -e '.[track]'``.
Designed to no-op gracefully if MLflow is absent or disabled, so the offline path never
depends on it.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional


@contextmanager
def maybe_run(enabled: bool, experiment: str, run_name: Optional[str] = None) -> Iterator[Optional[Any]]:
    """Context manager that starts an MLflow run if enabled, else yields None."""
    if not enabled:
        yield None
        return
    try:
        import mlflow
    except ImportError:  # pragma: no cover - optional path
        print("[tracking] mlflow not installed; skipping. Install with: pip install -e '.[track]'")
        yield None
        return

    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name):
        yield mlflow


def log_params(run, params: dict) -> None:  # pragma: no cover - optional path
    if run is not None:
        run.log_params({k: str(v) for k, v in params.items()})


def log_metrics(run, metrics: dict) -> None:  # pragma: no cover - optional path
    if run is not None:
        flat = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        if flat:
            run.log_metrics(flat)


def log_artifact(run, path: str | Path) -> None:  # pragma: no cover - optional path
    if run is not None and Path(path).exists():
        run.log_artifact(str(path))
