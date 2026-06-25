"""Data contracts shared across QuantRoute phases.

These pydantic models are the explicit interfaces between the pieces of the system
(eval data -> backend -> scorer -> telemetry). Treating them as contracts is what lets
each component be developed and tested in isolation, and lets later phases (classifier,
router, judge) slot in without a refactor.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class DifficultyTier(str, Enum):
    """Coarse difficulty buckets used by the profiler and (later) the router."""

    trivial = "trivial"
    easy = "easy"
    medium = "medium"
    hard = "hard"


# Ordered cheapest-tolerance -> hardest, used for sorting / plotting.
TIER_ORDER: list[str] = [t.value for t in DifficultyTier]


class LaneConfig(BaseModel):
    """One served inference configuration (a "lane").

    A lane is a (base model, quantization) pair served behind a backend. In Phase 0 the
    MockBackend reads the simulation knobs; a real vLLM deployment uses ``endpoint`` and
    ignores the quality knobs (real scoring takes over), keeping ``rel_cost`` to encode
    measured GPU-seconds.
    """

    id: str = Field(..., description="Stable lane id, e.g. 'llama3-8b@awq-4bit'.")
    base_model: str
    quant: str = Field(..., description="fp16 | awq-4bit | gptq-4bit | ...")
    backend: str = Field("mock", description="'mock' | 'openai_compat'")
    endpoint: Optional[str] = Field(
        None, description="OpenAI-compatible base URL for openai_compat backend."
    )
    api_model: Optional[str] = Field(
        None,
        description="Model name to send to an OpenAI-compatible server (defaults to base_model).",
    )

    # --- cost / latency ---
    rel_cost: float = Field(
        1.0,
        description="Cost factor per 1k output tokens (GPU-seconds-equivalent), FP16 == 1.0.",
    )
    base_latency_ms: float = Field(0.0, description="Fixed per-request latency overhead.")
    ms_per_token: float = Field(0.0, description="Simulated decode latency per output token.")

    # --- mock-only quality simulation ---
    quality_by_tier: Optional[dict[str, float]] = Field(
        None, description="MockBackend: P(correct) per difficulty tier."
    )

    def model_name_for_api(self) -> str:
        return self.api_model or self.base_model


class EvalItem(BaseModel):
    """A single evaluation prompt with everything needed to score any lane's answer."""

    request_id: str
    prompt: str
    task_type: str = Field(..., description="qa | reason | knowledge | code | summarize ...")
    difficulty_tier: DifficultyTier
    # Scoring targets (presence depends on task_type / scorer):
    answer: Optional[str] = Field(None, description="Reference answer for exact/numeric match.")
    choices: Optional[list[str]] = Field(None, description="Options for multiple_choice.")
    answer_index: Optional[int] = Field(None, description="Correct option index for multiple_choice.")
    test_code: Optional[str] = Field(None, description="Unit-test snippet appended for code_exec.")
    entry_point: Optional[str] = Field(None, description="Function name expected by code_exec.")
    metadata: dict[str, Any] = Field(default_factory=dict)


class LaneResponse(BaseModel):
    """Raw output of running one prompt through one lane (before scoring)."""

    request_id: str
    lane: str
    output: str
    latency_ms: float
    output_tokens: int = 0
    cost: float = Field(0.0, description="Lane cost for this request (GPU-seconds-equivalent).")
    # MockBackend can pass a privileged correctness signal through here so scorers do not
    # need real model text. Real backends leave this None and rely on scorers.
    sim_correct: Optional[bool] = None


class ProfileRecord(BaseModel):
    """One fully-scored (prompt x lane) outcome - the unit of the profiling log.

    The collection of these records *is* the Phase-0 results: aggregating them yields the
    cost-quality table and the per-prompt 'good-enough' labels.
    """

    request_id: str
    lane: str
    task_type: str
    difficulty_tier: DifficultyTier
    output: str
    latency_ms: float
    output_tokens: int = 0
    cost: float
    score: float = Field(..., ge=0.0, le=1.0)
    correct: bool


# --- Phase 1: routing contracts (the section-4 interface) ----------------------------


class ClassifierOutput(BaseModel):
    """Difficulty classifier output - the input to the router.

    ``classifier_latency_ms`` is a first-class field because the whole premise of the
    project is that the router must not cost more than it saves; this number is what makes
    the router-overhead claim measurable.
    """

    request_id: str
    difficulty: float = Field(..., ge=0.0, le=1.0)
    tier: DifficultyTier
    task_type: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    classifier_latency_ms: float = Field(..., ge=0.0)


class RouterDecision(BaseModel):
    """The router's choice for one request."""

    request_id: str
    chosen_lane: str
    predicted_quality: float = Field(..., ge=0.0, le=1.0)
    predicted_cost: float
    fallback_lane: str
    reason: str


class RoutedOutcome(BaseModel):
    """One routed prompt after replaying the chosen lane against the Phase-0 records.

    ``realized_*`` come from the precomputed (prompt x lane) outcome, so evaluation needs no
    new backend calls. The judge/escalation fields are populated in Phase 2; they default to
    the no-judge case so Phase-1 code paths keep producing valid records.
    """

    request_id: str
    chosen_lane: str
    predicted_tier: DifficultyTier
    true_tier: DifficultyTier
    task_type: str
    realized_score: float = Field(..., ge=0.0, le=1.0)
    realized_cost: float
    inference_latency_ms: float
    classifier_latency_ms: float
    escalated: bool = False
    # --- Phase 2: judge + escalation ---
    judged: bool = False
    judged_quality: Optional[float] = None
    judge_latency_ms: float = 0.0
    judge_cost: float = 0.0
    escalated_from: Optional[str] = Field(
        None, description="Original (cheap) lane before escalation."
    )
    escalated_to: Optional[str] = Field(
        None, description="Stronger lane the request was escalated to."
    )


class JudgeResult(BaseModel):
    """A judge's verdict on one lane response (sampled subset of traffic)."""

    request_id: str
    lane: str
    judged_quality: float = Field(..., ge=0.0, le=1.0)
    verdict_good: bool
    judge_latency_ms: float = Field(0.0, ge=0.0)
    judge_cost: float = Field(0.0, ge=0.0)
