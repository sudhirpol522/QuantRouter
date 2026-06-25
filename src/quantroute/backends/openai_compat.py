"""OpenAICompatBackend - talk to any OpenAI-compatible /v1 endpoint.

vLLM's OpenAI server, Ollama, LM Studio, and most hosted gateways all speak this protocol,
so the *same* profiling harness used with MockBackend works against real quant lanes simply
by setting ``backend: openai_compat`` and ``endpoint`` in configs/lanes.yaml.

Quality for these lanes comes from real model text scored by eval/scorers.py - the
``sim_correct`` field is left None. Cost is approximated here from output tokens x rel_cost;
on a GPU box, replace ``rel_cost`` with measured GPU-seconds per 1k tokens for that lane.
"""

from __future__ import annotations

import os
import time

from quantroute.contracts import EvalItem, LaneConfig, LaneResponse


class OpenAICompatBackend:
    def __init__(
        self,
        lane: LaneConfig,
        *,
        api_key_env: str = "QUANTROUTE_API_KEY",
        timeout_s: float = 120.0,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> None:
        if not lane.endpoint:
            raise ValueError(
                f"Lane '{lane.id}' uses openai_compat but has no 'endpoint' set."
            )
        # Imported lazily so the offline mock path never requires httpx at runtime.
        import httpx

        self.lane = lane
        self.max_tokens = max_tokens
        self.temperature = temperature
        api_key = os.environ.get(api_key_env, "EMPTY")  # vLLM accepts any token by default
        self._client = httpx.Client(
            base_url=lane.endpoint.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_s,
        )

    def generate(self, item: EvalItem) -> LaneResponse:
        payload = {
            "model": self.lane.model_name_for_api(),
            "messages": [{"role": "user", "content": item.prompt}],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        t0 = time.perf_counter()
        resp = self._client.post("/chat/completions", json=payload)
        resp.raise_for_status()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        data = resp.json()
        output = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage", {}) or {}
        output_tokens = int(usage.get("completion_tokens", 0))
        cost = self.lane.rel_cost * (output_tokens / 1000.0)

        return LaneResponse(
            request_id=item.request_id,
            lane=self.lane.id,
            output=output,
            latency_ms=latency_ms,
            output_tokens=output_tokens,
            cost=cost,
            sim_correct=None,
        )

    def close(self) -> None:
        self._client.close()
