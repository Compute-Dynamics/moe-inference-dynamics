# Level 1 — Characterization

**Goal**: understand how a Mixture-of-Experts model behaves on one machine before changing anything. Each
experiment isolates one variable on a fixed model, backend and machine, and measures how throughput,
memory or routing respond. Hypotheses were committed before any measurement:
[pre-registration](../../docs/preregistration.md) (commit `1e4dfed`, in French; [English translation](../../docs/preregistration.en.md)).

| Experiment | Scientific question | Status |
|---|---|---|
| [Model Loading](model-loading/report.md) | How long does loading take, and how much memory does the model hold? | Done (warm only) |
| [Runtime Baseline](runtime-baseline/report.md) | Is decode memory-bound, and does a byte count explain its speed? | Done |
| [Expert Activation](expert-activation/report.md) | Which experts work, by kind of text? | Done |
| [Expert Load Imbalance](expert-load-imbalance/report.md) | How evenly do experts share the load? | Done |
| [Expert Temporal Locality](expert-temporal-locality/report.md) | How often do tokens reuse their experts, and what would a cache capture? | Simulation done; real cache not run |
| [Next-Layer Prediction](next-layer-prediction/report.md) | Can the next layer's experts be guessed in time to prefetch them? | Done (simulation) |
| [Slow Link](slow-link/report.md) | For which ratio of transfer to compute time do routing regularities shorten a token? | Simulation done; link and real prefetch not run |
| Routing Overhead | How much of a decode step does routing cost? | Script ready, not run |
| Computational Sparsity | What does activating 8 of 64 experts save? | Script ready, not run |
| Batch Scaling | Does batching help an MoE in MLX below 32 requests? | Script ready, not run |
| Workload Interference | How much do concurrent GPU, memory and CPU loads slow decode? | Script ready, not run |

## Key findings so far

- **Decode is memory-bound**: **160.5 tokens/s** at batch 1, 92 % of a model built from measured bytes
  (663 MB per token) and measured bandwidth. Each token of context adds **1.05 µs** per generated token.
  Prefill plateaus at **1,880 tokens/s**, 90 % of the compute ceiling.
- **Experts specialize strongly**: one expert sees **98 %** of French tokens in layer 8 (uniform: 12.5 %).
  Code and arXiv concentrate expert use more than generic web text in 15–16 of 16 layers.
- **Even overall, hot locally**: on generic web text, entropy is 0.98, but the busiest expert exceeds
  twice the mean load in 13 of 16 layers.
- **Consecutive tokens reuse 37–47 % of their experts.** A cache of 16 experts per layer (25 %) serves
  **53–67 %** of expert reads with LRU, more with per-sequence LFU, and an oracle shows 11–16 more points
  are reachable.
- **The previous layer predicts the next one's experts**: 56 % of the 8 experts are guessed one layer
  ahead (random: 12.5 %). Prefetching them lifts a 16-expert cache from 59 % to 70 % hits, three
  quarters of the way to the oracle, for 36 % more transfers.
- **On a slow link, memory budget matters more than prediction**: the next layer's router applied to the
  current hidden state guesses 84 % of its experts, yet in simulation prefetching shortens a token by
  15–21 % only when an expert transfers in under half a layer's compute time, 10 % at equal times and
  nothing at five times. With 25 % of experts resident and equal times, a token is 3.9× slower.
- **Loading takes 1.2 s** and holds **3.89 GB** of MLX memory, equal to the weight size.

## Shared setup

Unless stated otherwise: `mlx-community/OLMoE-1B-7B-0125-4bit` (64 experts, top-8, 16 layers, 4-bit,
group size 64) on MLX 0.33.0 and mlx-lm 0.32.2, Apple M3 Pro (18 GB), one request at a time,
in-process measurement, **battery power**, no GPU frequency telemetry. The roofline and the reading of
the MLX MoE kernels that the predictions rely on are in [docs/roofline.md](../../docs/roofline.md) and
[docs/kernel_reading.md](../../docs/kernel_reading.md).
