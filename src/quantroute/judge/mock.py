"""MockJudge - an offline, noisy verifier for the simulated pipeline.

In the offline world the replayed ``ProfileRecord`` already holds the *true* score, so a
perfect judge would be unrealistic. ``MockJudge`` instead reveals the truth only with a
configurable ``accuracy`` (otherwise it flips the verdict), which lets us study how an
imperfect judge behaves (missed failures, false escalations). Deterministic per (request, lane).
"""

from __future__ import annotations

import hashlib

from quantroute.contracts import EvalItem, JudgeResult, ProfileRecord


def _unit_hash(seed: int, request_id: str, lane: str) -> float:
    h = hashlib.sha256(f"judge|{seed}|{request_id}|{lane}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


class MockJudge:
    def __init__(
        self,
        *,
        accuracy: float = 0.9,
        good_threshold: float = 0.5,
        cost: float = 0.05,
        latency_ms: float = 40.0,
        seed: int = 0,
    ) -> None:
        self.accuracy = accuracy
        self.good_threshold = good_threshold
        self.cost = cost
        self.latency_ms = latency_ms
        self.seed = seed

    def verify(self, item: EvalItem, record: ProfileRecord) -> JudgeResult:
        true_good = record.score >= self.good_threshold
        agree = _unit_hash(self.seed, item.request_id, record.lane) < self.accuracy

        verdict_good = true_good if agree else (not true_good)
        judged_quality = record.score if agree else max(0.0, min(1.0, 1.0 - record.score))

        return JudgeResult(
            request_id=item.request_id,
            lane=record.lane,
            judged_quality=judged_quality,
            verdict_good=verdict_good,
            judge_latency_ms=self.latency_ms,
            judge_cost=self.cost,
        )
