# QuantRoute - Results

Real run: **Qwen2.5-7B-Instruct served at three quantizations** (fp16 / AWQ-4bit / GPTQ-4bit)
on a single **A100-40GB** via vLLM, profiled over **200 prompts** (GSM8K + MMLU + HumanEval) =
600 real generations, greedy decoding (`temperature=0`, sent per-request so it overrides the
server default), scored locally. The only thing changing per lane is the quantization.

## The core empirical result: measured decode cost per lane

This is the claim everything else rests on, measured on the A100 (single-threaded profiling, so
mean ms/token approximates GPU-seconds per output token):

| Lane | mean ms/token | rel_cost (fp16 = 1.0) |
| --- | --- | --- |
| qwen2.5-7b@fp16 | 12.55 | 1.000 |
| qwen2.5-7b@awq-4bit | 5.69 | 0.453 |
| qwen2.5-7b@gptq-4bit | 5.69 | 0.454 |

The 4-bit lanes decode **~2.2x faster** than fp16. This is the empirical fact that makes any
"cost saved" number a finding rather than a simulation artifact, and AWQ vs GPTQ are
indistinguishable on cost here.

## Cost vs quality across strategies (calibrated, 200 prompts)

| Strategy | mean cost | mean quality |
| --- | --- | --- |
| always-fp16 | 0.336 | 0.610 |
| always-AWQ | 0.147 | 0.595 |
| always-GPTQ | 0.158 | 0.595 |
| oracle (cheapest good-enough per prompt) | 0.236 | 0.640 |
| router @ 95%-retention operating point | 0.147 | 0.595 |

## The honest headline

**On this workload, 4-bit is nearly free quality-wise, so the right move is mostly-4-bit and the
router's marginal job is small.**

- AWQ costs **~56% less** than fp16 (bootstrap mean 56.2%, CI95 [55.1, 57.2]) while retaining
  **~97.5%** of its quality - but that retention's CI95 is **[92.2, 102.9]**, which crosses
  100%. On 200 items, **AWQ's quality is statistically indistinguishable from fp16's.**
- Because the cheap lane is that good, the **router at the operating point routes everything to
  AWQ - it is identical to always-AWQ** (quality delta 0.000). The comparison that carries the
  result is therefore router-vs-always-AWQ, not router-vs-fp16, and at this operating point the
  router adds nothing over just always picking AWQ.
- The router only diverges from AWQ at tau >= 0.65, where it sends the hardest items to fp16 and
  buys +0.01 quality for +0.10 cost - a bad trade on this mix.
- The oracle (cheapest good-enough lane per prompt: 0.236 cost, 0.64 quality) shows there *is*
  ~0.045 of quality headroom a better difficulty signal could capture by routing genuinely-hard
  items up to fp16 - still ~30% below always-fp16's cost. The router doesn't capture it here (it
  collapses to AWQ-for-all; see the classifier caveat below).

The defensible one-liner: *for a workload where 4-bit costs ~56% less and loses no measurable
quality, the empirically correct policy is mostly-4-bit; routing only pays off when the cheap
lane actually fails, which this benchmark mix doesn't exercise enough to show.*

## Learned classifier (deflated to the defensible claim)

Held-out (n=50): **learned tier accuracy 62% vs heuristic 34%**; task accuracy 100% for both.

Caveats that must travel with that number:
- The tier labels are **my own proxy rules** (GSM8K by reasoning-step count, MMLU by question
  length, HumanEval by prompt length). So "tier accuracy" partly measures whether TF-IDF can
  re-derive a length-based labeling rule - which for HumanEval-by-length is nearly free. The 62%
  is "held-out accuracy against proxy-difficulty labels," not against ground-truth difficulty.
- The 89.5% figure (full 200-item set, includes training data) is **not** a generalization
  number and is kept out of the headline; on 200 items with a TF-IDF vocab larger than the
  sample, in-sample accuracy is near-meaningless.

## Judge / escalation (mechanism, not a rate)

The sampled LLM-as-judge (fp16 lane verifying routed answers) is **wired and demonstrated
end-to-end on real traffic**: judged 7.5%, escalated 1.5%, with 2 catches and 1 false alarm.
Those raw counts are far too small for a rate claim - 2-vs-1 is inside the noise. The result is
that the escalate-on-bad-verdict loop runs correctly with honest cost accounting; turning it into
a finding needs a judge-accuracy sweep (benefit vs verifier reliability), not a single operating
point.

## Honest findings / threats to validity

- **Proxy tiers feed both the classifier accuracy and the routing ground truth.** "Trivial"-
  graded MMLU items are often genuinely hard (all lanes ~0.35 there), so part of the labels are
  wrong in ways all lanes are blind to. Both the 62% and the routing-quality numbers are computed
  against partly-wrong ground truth - the error bars are wider than the point estimates suggest.
- With only 200 items, prefer the **bootstrapped ranges** above to three-significant-figure
  points (hence "~56% / ~97%" with CIs, not 56.2% / 97.5%).
- Absolute quality is modest (~0.6) because GSM8K/MMLU/HumanEval are hard for a 7B model; the
  meaningful axis is the *relative* cost-quality trade-off.
- Decoding was deterministic (`temperature=0`), so the replay-eval methodology is valid and the
  numbers reproduce.

## Offline baseline (bundled MockBackend, for contrast)

The offline pipeline (`outputs/`, simulated quality from tiers, 40 prompts) shows ~78% cost saved
but with the learned classifier *below* the heuristic - expected with 30 training items. The real
A100 run above is the meaningful result.

## What's next

- A workload where the cheap lane actually fails (so routing has something to do), or harder
  per-item difficulty labels, to give the router and judge room to demonstrate value.
- A judge-accuracy sweep to turn the escalation mechanism into a quantified finding.
- A fine-tuned DeBERTa classifier (drop-in for `LearnedClassifier`) for a real difficulty signal.
