"""Backend protocol: the contract every lane implementation satisfies.

A backend turns an ``EvalItem`` into a ``LaneResponse`` for exactly one lane. Keeping this
surface tiny is what lets the profiling harness be identical whether it is talking to a
simulated lane (Mock) or a real vLLM server (OpenAI-compatible).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from quantroute.contracts import EvalItem, LaneConfig, LaneResponse


@runtime_checkable
class Backend(Protocol):
    """Anything that can answer a prompt as a single lane."""

    lane: LaneConfig

    def generate(self, item: EvalItem) -> LaneResponse:
        """Run one prompt and return the (unscored) lane response."""
        ...

    def close(self) -> None:
        """Release any resources (network clients, etc.). Optional / no-op by default."""
        ...
