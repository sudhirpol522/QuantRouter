"""Sampling policy: decide which requests get judged.

Judging everything would defeat the cost story, so we judge only:
  * low-confidence requests (classifier confidence below a threshold - where the router is
    most likely wrong), OR
  * a fixed fraction of the rest (a deterministic per-request floor so quality is monitored
    even when the classifier is confident).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from quantroute.contracts import ClassifierOutput


def _unit_hash(request_id: str) -> float:
    h = hashlib.sha256(f"sample|{request_id}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


@dataclass
class SamplingPolicy:
    sample_rate: float = 0.05
    low_confidence_threshold: float = 0.6

    def should_judge(self, co: ClassifierOutput) -> bool:
        if co.confidence < self.low_confidence_threshold:
            return True
        return _unit_hash(co.request_id) < self.sample_rate


def should_judge(
    co: ClassifierOutput, *, sample_rate: float = 0.05, low_confidence_threshold: float = 0.6
) -> bool:
    return SamplingPolicy(sample_rate, low_confidence_threshold).should_judge(co)
