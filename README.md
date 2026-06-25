# QuantRoute - Quantization-Aware Inference Cost Optimizer

A routing layer that, for each request, picks the cheapest **inference configuration**
(model + quantization + decoding strategy) that clears a quality bar - and escalates
only when needed. Unlike RouteLLM / vLLM Semantic Router (which route *across models*),
QuantRoute routes *across quantizations of a model you serve yourself* (FP16 / AWQ-4bit /
GPTQ-4bit) and reports **real GPU-second cost**, not API list price.

> This repo implements **Phase 0 - Profiling** (run an eval mix through every lane, score
> every output, produce the cost-quality table + per-prompt "good-enough" labels + Pareto
> plot), **Phase 1 - Heuristic Router** (a near-free difficulty classifier + a
> cheapest-lane-above-threshold policy, evaluated by replaying the Phase-0 records to trace
> the end-to-end cost-quality Pareto curve vs baselines, with router overhead measured), and
> **Phase 2 - Learned Classifier + Judge/Escalation** (a trained scikit-learn classifier as a
> drop-in for the heuristic, plus a sampled judge + escalation safety net with recalibration
> feedback, and a full-system Pareto with escalation analysis), and **Phase 3 - Dashboard**
> (a read-only Streamlit dashboard over the produced artifacts: headline KPIs, the Pareto
> curve, classifier and judge/escalation results, and a per-prompt explorer).

## Results (real run: Qwen2.5-7B on an A100)

The same model served at three quantizations (fp16 / AWQ-4bit / GPTQ-4bit) via vLLM, profiled
over 200 prompts (GSM8K + MMLU + HumanEval), greedy decoding. Full write-up with bootstrapped
ranges and caveats in **[RESULTS.md](RESULTS.md)**.

![Router cost-quality Pareto vs baselines](docs/router_pareto.png)

- **Measured decode cost:** the 4-bit lanes run ~2.2x faster than fp16 (12.55 vs 5.69 ms/token,
  measured on the A100) - the empirical fact the savings rest on.
- **Honest headline:** AWQ costs ~56% less than fp16 (CI95 [55, 57]) while its quality is
  statistically indistinguishable from fp16's (retention CI95 [92, 103], crosses 100%). Because
  the cheap lane is that good, the router collapses to always-AWQ at the operating point - the
  real finding is "for this workload, mostly-4-bit is correct; routing only pays when the cheap
  lane actually fails," which this mix doesn't exercise.
- **Learned classifier:** 62% vs 34% held-out tier accuracy beats the heuristic - on proxy
  difficulty labels (caveat in RESULTS.md).
- **Judge/escalation:** wired and demonstrated end-to-end on real traffic; the sample is too
  small for a rate claim.

## Architecture

```
                    +--------------------------+
  request --------->|  1. Difficulty Classifier|  (heuristic, ~no cost)         <== Phase 1
                    +-----------+--------------+
                                | difficulty score + features
                                v
                    +--------------------------+
                    |  2. Router / Policy      |  picks cheapest config above    <== Phase 1
                    |     (cost-quality table) |  predicted quality threshold
                    +-----------+--------------+
                                | chosen config (e.g. model@awq-4bit)
                                v
                    +--------------------------+
                    |  3. Inference Backend    |  vLLM serving N quant lanes      <== Phase 0
                    |     (the served lanes)   |  of the same base model(s)
                    +-----------+--------------+
                                | response
                                v
                    +--------------------------+
                    |  4. Judge / Verifier     |  samples low-confidence,         <== Phase 2
                    |     + Escalation         |  re-runs on a stronger lane
                    +-----------+--------------+
                                |
                                v
                    +--------------------------+
                    |  5. Telemetry / Eval     |  cost, latency, quality          <== Phase 0
                    +--------------------------+
```

Phase 0 builds components **3** (a swappable backend abstraction) and **5** (telemetry +
eval), plus the offline profiling that produces the data the router/classifier will consume
in later phases.

## Why a swappable backend

The dev machine here is Apple Silicon (no CUDA), so vLLM/AWQ/GPTQ cannot run locally. The
backend is an abstraction with two implementations:

- **`MockBackend`** - simulates per-lane cost / latency / quality from config. Zero heavy
  deps; makes the whole pipeline runnable and plottable on a Mac right now.
- **`OpenAICompatBackend`** - hits any OpenAI-compatible `/v1/chat/completions` endpoint.
  vLLM serves exactly this API, so on a rented GPU you launch one vLLM server per quant lane
  and the *same profiling harness* runs unchanged. (Also works against Ollama / LM Studio
  for a real-but-non-quantized signal locally.)

The Phase-0 aggregation code is identical in both cases - only `configs/lanes.yaml` changes.

## Quickstart (offline, on this Mac)

```bash
# 1. create an env (uv recommended; needs Python >=3.10)
uv venv --python 3.12
uv pip install -e ".[dev]"

# 2. run the full Phase-0 pipeline against the MockBackend
quantroute-profile --config configs/profiling.yaml      # runs prompts x lanes -> records
quantroute-table   --config configs/profiling.yaml      # cost-quality table + good-enough labels
quantroute-plots   --config configs/profiling.yaml      # pareto.png

# outputs land in outputs/
```

Run the tests:

```bash
uv run pytest -q
```

## Switching to real vLLM lanes (later, on a GPU box)

1. Launch one vLLM OpenAI server per quant lane, e.g.:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Meta-Llama-3-8B-Instruct \
  --quantization awq --port 8001
```

2. Point the lanes at the endpoints in `configs/lanes.yaml`:

```yaml
- id: llama3-8b@awq-4bit
  base_model: meta-llama/Meta-Llama-3-8B-Instruct
  quant: awq-4bit
  backend: openai_compat
  endpoint: http://localhost:8001/v1
```

3. Re-run the exact same three commands. Quality now comes from real model outputs scored by
   `eval/scorers.py`; cost should be replaced with measured GPU-seconds (see
   `LaneConfig.rel_cost` / the cost notes in `profiling/runner.py`).

## Phase-0 deliverables (written to `outputs/`)

- `records.jsonl` - one row per (prompt x lane): output, latency, cost, score, correct.
- `cost_quality_table.csv` - per (lane x difficulty tier): mean score, p50/p95 latency, mean cost, n.
- `prompt_labels.jsonl` - per prompt: the cheapest lane scoring >= tau (`min_good_lane`) plus
  per-lane scores. This is the ground truth that trains/calibrates the future classifier and
  fills the router's cost-quality table.
- `pareto.png` - cost (x) vs quality (y) per lane, overall and faceted by difficulty tier.

## Phase 1 - Heuristic router

Once Phase 0 has written `outputs/{cost_quality_table.csv, records.jsonl, prompt_labels.jsonl}`,
Phase 1 reuses them with no new backend calls:

- the cost-quality table becomes the router's **profile** (expected quality/cost per lane x tier), and
- the records are **replayed** to score routing decisions (RouterBench-style offline eval).

```bash
# end-to-end: classify -> route (sweep tau) -> replay -> Pareto vs baselines
quantroute-route-eval --config configs/router.yaml

# single-request demo
quantroute-route --config configs/router.yaml \
  --prompt "A train travels 60 mph for 2.5 hours then 40 mph for 1 hour. How many miles total?" --tau 0.85
```

Pieces:

- `classifier/heuristic.py` - near-free difficulty/task classifier (pure string rules; times
  itself so `classifier_latency_ms` is the reported router overhead).
- `router/profile.py` - loads the Phase-0 table into `quality(lane, tier)` / `cost(lane)` lookups.
- `router/policy.py` - `ThresholdRouter`: cheapest lane whose predicted quality clears `tau`.
- `router/baselines.py` - always-cheapest / always-FP16 / random / oracle controls.
- `router/evaluate.py` - offline replay, `tau`-sweep, classifier diagnostics, headline summary.

Phase-1 outputs (in `outputs/`): `router_pareto.csv`, `router_pareto.png` (the headline curve:
router vs baselines), `routed_outcomes.jsonl` (per-prompt at the chosen `tau`), and
`router_summary.json` (cost saved vs FP16 at the retention target, classifier accuracy +
overhead, gap to oracle).

## Phase 2 - Learned classifier + judge / escalation

Phase 2 adds the two things interviewers probe: a *learned* classifier and a *safety net*.

```bash
# 1. train the learned classifier on the profiled labels (held-out vs heuristic report)
quantroute-train-classifier --config configs/classifier.yaml

# 2. evaluate the full system: learned classifier + sampled judge + escalation + recalibration
quantroute-route-eval --config configs/router_phase2.yaml
```

Pieces:

- `classifier/learned.py` - `LearnedClassifier`: TF-IDF (word + char n-grams) + two
  logistic-regression heads (tier, task). Same `ClassifierOutput` as the heuristic, so it drops
  straight into `ThresholdRouter`. A fine-tuned DeBERTa-v3-small is the natural future swap
  behind the same interface. Needs the `[learn]` extra (`scikit-learn`, `joblib`).
- `judge/` - `Judge` protocol with `MockJudge` (offline, noisy verifier) and `LLMJudge`
  (LLM-as-judge over an OpenAI-compatible endpoint), plus a sampling policy (low-confidence OR
  a fixed-rate floor).
- `router/escalation.py` - `EscalationEngine`: judge a sampled subset; on a "bad" verdict,
  escalate to the fallback lane (paying for the cheap lane + judge + stronger lane), and feed
  judged quality back into a `MutableProfile` (recalibration).

Phase-2 outputs (in `outputs/`): `classifier_model.joblib` + `classifier_report.json`
(learned-vs-heuristic accuracy and train/infer cost), a 3-curve `router_pareto.png`
(router / learned+judge / baselines), enriched `routed_outcomes.jsonl`, and
`escalation_analysis.json` (judged rate, escalation rate, failures caught, false alarms).

Honest caveat: with the simulated MockBackend, "quality" is derived from each item's tier, so
the learned-vs-heuristic gap and the judge's catch rate are modest on the tiny bundled set -
the learned classifier and judge show their real value on true backends and larger data. The
plumbing, contracts, measured overhead, and the 3-curve Pareto are all real.

## Phase 3 - Dashboard

Phase 3 is a read-only Streamlit dashboard over the artifacts the earlier phases already wrote
to `outputs/` - it makes no new backend calls and adds no heavy runtime deps (Altair ships with
Streamlit).

```bash
# install the dashboard extra, then launch
uv pip install -e ".[dashboard]"
quantroute-dashboard --outputs outputs        # opens http://localhost:8501
```

What it shows (each panel degrades gracefully if its artifact is missing):

- **Headline** - cost saved vs FP16, quality retained, router overhead, gap to oracle, and
  classifier tier/task accuracy, read from `router_summary.json`.
- **Pareto** - the interactive cost-quality curve (`router` / `learned+judge` / baselines) from
  `router_pareto.csv`, with a per-series `tau` reader and a router-dominates-FP16 check.
- **Classifier** - learned-vs-heuristic accuracy and train/infer cost from `classifier_report.json`.
- **Judge / escalation** - judged/escalation rates, failures caught vs false alarms
  (`escalation_analysis.json`), plus the judged/escalated subset of requests.
- **Per-prompt** - a filterable view of `routed_outcomes.jsonl` (by lane, tier-correctness,
  judged, escalated).
- **Phase 0** - an optional lane x tier heatmap when `cost_quality_table.csv` is present.

The data layer (`dashboard/data.py`) is streamlit-free and unit-tested
(`tests/test_dashboard_data.py`); `dashboard/app.py` is presentation only.

## Live inference (the serving path)

Everything above is offline *evaluation* (replaying precomputed records). `quantroute-infer` is
the real serving path: classify -> route -> generate on the chosen lane (a real backend call),
with an optional sampled judge + escalation. It needs the lanes' endpoints reachable (e.g. vLLM
behind an SSH tunnel) and a `lanes_config` in the router config.

```bash
# easy prompt -> routed to a cheap 4-bit lane; hard prompt -> fp16
quantroute-infer --config configs/router_vllm.yaml --tau 0.5 \
  --prompt "What is the capital of France?"

# add the judge: if the cheap lane's answer looks bad, escalate to the fallback lane
quantroute-infer --config configs/router_vllm.yaml --tau 0.5 --judge \
  --prompt "If a train travels 60 mph for 2.5 h then 40 mph for 1 h, how far total?"
```

It prints the predicted tier, the routed lane and why, the generated answer, and the honest
per-request cost (cheap lane + judge + escalation when triggered).

## Real benchmark data (HF)

`configs/profiling_hf.yaml` runs Phase 0 on GSM8K / MMLU / HumanEval with graded per-item
difficulty tiers (needs the `[data]` extra + network). Point Phase 1/2 configs at the resulting
`outputs_hf/` artifacts to reproduce the whole pipeline on real data.

## Out of scope (later phases)

A fine-tuned DeBERTa classifier (drop-in for `LearnedClassifier`) and the HF-on-GPU profiling
run. The data contracts in `src/quantroute/contracts.py` are written so these slot in without a
refactor.

## Layout

```
configs/        lane definitions + profiling config
data/           bundled offline eval prompt mix
src/quantroute/
  contracts.py  pydantic models shared across phases
  backends/     Backend protocol + mock + openai-compatible impls
  eval/         dataset loaders + scorers
  profiling/    runner, aggregation, plots          (Phase 0)
  classifier/   heuristic + learned classifiers     (Phase 1 / 2)
  router/       profile, policy, baselines, evaluate, escalation, plots  (Phase 1 / 2)
  judge/        judge protocol + mock/LLM judges + sampling  (Phase 2)
  dashboard/    streamlit-free loaders + streamlit app       (Phase 3)
  telemetry/    JSONL record store
  tracking.py   optional MLflow logging
  cli.py        command-line entrypoints
tests/          scorers / mock backend / aggregation / classifier / router / judge / escalation / dashboard
```
