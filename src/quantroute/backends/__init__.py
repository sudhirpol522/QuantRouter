"""Inference backends: swappable implementations of a single lane."""

from quantroute.backends.base import Backend
from quantroute.backends.mock import MockBackend
from quantroute.backends.openai_compat import OpenAICompatBackend


def build_backend(lane, *, seed: int = 0) -> Backend:
    """Factory: construct the backend named by ``lane.backend``."""
    kind = lane.backend
    if kind == "mock":
        return MockBackend(lane, seed=seed)
    if kind == "openai_compat":
        return OpenAICompatBackend(lane)
    raise ValueError(f"Unknown backend '{kind}' for lane '{lane.id}'")


__all__ = ["Backend", "MockBackend", "OpenAICompatBackend", "build_backend"]
