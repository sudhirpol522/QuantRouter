"""LLMJudge - LLM-as-judge over an OpenAI-compatible endpoint (real runs).

Sends the prompt + the candidate answer to a stronger lane and asks for a 0-1 quality score.
Used only when running against real backends; the offline pipeline uses ``MockJudge``. The
parsing is intentionally forgiving (extract the first number in [0, 1]).
"""

from __future__ import annotations

import re
import time

from quantroute.contracts import EvalItem, JudgeResult, LaneConfig, ProfileRecord

_SCORE_RE = re.compile(r"(?<![\d.])(0(?:\.\d+)?|1(?:\.0+)?)(?![\d])")

_JUDGE_TEMPLATE = (
    "You are a strict grader. Given a task and a candidate answer, respond with a single "
    "number between 0 and 1 for how correct/useful the answer is (1 = fully correct).\n\n"
    "Task:\n{prompt}\n\nCandidate answer:\n{answer}\n\nScore:"
)


class LLMJudge:
    def __init__(
        self,
        lane: LaneConfig,
        *,
        good_threshold: float = 0.5,
        cost: float = 0.0,
        max_tokens: int = 8,
    ) -> None:
        from quantroute.backends.openai_compat import OpenAICompatBackend

        self.good_threshold = good_threshold
        self.cost = cost
        self._backend = OpenAICompatBackend(lane, max_tokens=max_tokens, temperature=0.0)

    def verify(self, item: EvalItem, record: ProfileRecord) -> JudgeResult:
        judge_item = EvalItem(
            request_id=f"judge-{item.request_id}",
            prompt=_JUDGE_TEMPLATE.format(prompt=item.prompt, answer=record.output),
            task_type="qa",
            difficulty_tier=item.difficulty_tier,
        )
        t0 = time.perf_counter()
        resp = self._backend.generate(judge_item)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        m = _SCORE_RE.search(resp.output)
        quality = float(m.group(1)) if m else 0.0
        quality = max(0.0, min(1.0, quality))

        return JudgeResult(
            request_id=item.request_id,
            lane=record.lane,
            judged_quality=quality,
            verdict_good=quality >= self.good_threshold,
            judge_latency_ms=latency_ms,
            judge_cost=self.cost or resp.cost,
        )

    def close(self) -> None:
        self._backend.close()
