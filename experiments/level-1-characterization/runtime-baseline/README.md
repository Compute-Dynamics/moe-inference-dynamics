# Runtime Baseline — Protocol

> Level 1 · Characterization

## Question

How fast does OLMoE-1B-7B-4bit generate and read tokens on an M3 Pro, one request at a time, and does a
model built from measured bytes and measured bandwidth explain the result?

## Objectives

1. Measure decode throughput as a function of context length.
2. Measure prefill throughput as a function of prompt length.
3. Compare both to the roofline built in [docs/roofline.md](../../../docs/roofline.md).
4. Establish the reference for the following experiments.

## Protocol

| Variable | Setting |
|---|---|
| Model | `mlx-community/OLMoE-1B-7B-0125-4bit` |
| Backend | MLX 0.33.0, mlx-lm 0.32.2, in-process |
| Hardware | Apple M3 Pro, 18 GB |
| Input | Contiguous English Wikipedia tokens from `data/corpus.npz`; the offset changes with each repetition |
| Sampling | Greedy |
| Decode conditions | Context 128, 512, 1,024, 2,048 × {pipelined, synchronous}; 64 generated tokens |
| Prefill conditions | Prompt length 16, 32, 64, 128, 256, 512, 1,024, 2,048 |
| Warm-up | 1 run per condition (pre-registration specified 2) |
| Repetitions | 5, order shuffled within each repetition (seed 1) |

## Metrics

All timings are host-side wall clock, `time.perf_counter_ns`.

| Metric | Definition |
|---|---|
| **Decode throughput** | Generated tokens / time between the 5th and last token. Each timestamp is taken after the token is materialized (`mx.eval`) |
| **Pipelined** | Step *n + 1* is queued with `mx.async_eval` before token *n* is read (mlx-lm default) |
| **Synchronous** | Each step is evaluated before the next is built |
| **Prefill throughput** | Prompt tokens / time of one forward pass, until the last logits and the KV cache are materialized |
| **System context** | Power source, `pmset -g therm`, GPU utilization from `ioreg`, sampled every second |

## Reproduce

```bash
uv run python -m scripts.runtime_baseline                                  # OLMoE
uv run python -m scripts.runtime_baseline models/OLMo-2-0425-1B-4bit       # dense comparator
uv run python -m scripts.figures_runtime_baseline
```

## Contents

| Path | Content |
|---|---|
| `results/runtime_baseline/olmoe.json` | Every run, per-token gaps, summary, system samples |
| `figures/` | Figure and results table (generated) |
| [`report.md`](report.md) | Analysis of the results |
