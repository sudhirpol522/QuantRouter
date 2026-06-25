"""QuantRoute - Quantization-Aware Inference Cost Optimizer.

Phase 0 (profiling) public surface.
"""

from quantroute.contracts import (
    ClassifierOutput,
    DifficultyTier,
    EvalItem,
    JudgeResult,
    LaneConfig,
    LaneResponse,
    ProfileRecord,
    RoutedOutcome,
    RouterDecision,
)

__all__ = [
    "ClassifierOutput",
    "DifficultyTier",
    "EvalItem",
    "JudgeResult",
    "LaneConfig",
    "LaneResponse",
    "ProfileRecord",
    "RoutedOutcome",
    "RouterDecision",
]

__version__ = "0.1.0"
