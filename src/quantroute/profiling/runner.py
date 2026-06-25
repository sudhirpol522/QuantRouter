"""Profiling runner: run every eval prompt through every lane and score each output.

This is the core of Phase 0. The product is a stream of ProfileRecords (written to the
telemetry store) that the aggregation step turns into the cost-quality table and the
per-prompt 'good-enough' labels.
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional

from quantroute.backends import build_backend
from quantroute.contracts import EvalItem, LaneConfig, ProfileRecord
from quantroute.eval.datasets import load_dataset
from quantroute.eval.scorers import score_response
from quantroute.profiling.config import ProfilingConfig
from quantroute.telemetry.store import RecordStore

ProgressFn = Callable[[str], None]


def profile_item_on_lane(
    item: EvalItem,
    lane: LaneConfig,
    backend,
    scorer_name: str,
    tau: float,
) -> ProfileRecord:
    response = backend.generate(item)
    score, correct = score_response(item, response, scorer_name, tau=tau)
    return ProfileRecord(
        request_id=item.request_id,
        lane=lane.id,
        task_type=item.task_type,
        difficulty_tier=item.difficulty_tier,
        output=response.output,
        latency_ms=response.latency_ms,
        output_tokens=response.output_tokens,
        cost=response.cost,
        score=score,
        correct=correct,
    )


def run_profiling(
    config: ProfilingConfig,
    *,
    items: Optional[Iterable[EvalItem]] = None,
    progress: Optional[ProgressFn] = None,
) -> list[ProfileRecord]:
    """Run the full prompts x lanes sweep and persist records.

    Returns the list of records (also written to ``config.records_path``).
    """
    eval_items = list(items) if items is not None else load_dataset(config.dataset)
    if not eval_items:
        raise ValueError("No eval items loaded; check the dataset config.")

    records: list[ProfileRecord] = []
    config.output_dir.mkdir(parents=True, exist_ok=True)

    with RecordStore(config.records_path) as store:
        for lane in config.lanes:
            backend = build_backend(lane, seed=config.seed)
            if progress:
                progress(f"lane {lane.id}: {len(eval_items)} prompts")
            try:
                for item in eval_items:
                    scorer_name = config.scorer_for(item.task_type)
                    record = profile_item_on_lane(
                        item, lane, backend, scorer_name, config.tau
                    )
                    store.write(record)
                    records.append(record)
            finally:
                backend.close()

    return records
