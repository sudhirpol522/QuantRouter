"""Judge protocol: verify a single lane response.

A judge takes the request and the chosen lane's replayed outcome and returns a ``JudgeResult``
(a quality estimate + a good/bad verdict, with its own cost/latency). Keeping this surface tiny
lets the offline ``MockJudge`` and the real ``LLMJudge`` be swapped freely.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from quantroute.contracts import EvalItem, JudgeResult, ProfileRecord


@runtime_checkable
class Judge(Protocol):
    def verify(self, item: EvalItem, record: ProfileRecord) -> JudgeResult:
        """Judge the lane response captured in ``record`` for ``item``."""
        ...
