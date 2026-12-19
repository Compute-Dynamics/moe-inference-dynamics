# Runtime Baseline: Single-Request MoE Throughput on Apple M3 Pro

Level 1 · Characterization

By the Compute Dynamics team · 2026-12-19 · code at commit `3fccba6` · pre-registration `1e4dfed`

## Table of Contents
- [TL;DR](#tldr)
- [Introduction](#introduction)
- [Mechanism](#mechanism)
- [Setup](#setup)
- [Evaluation](#evaluation)
  - [Hypotheses](#hypotheses)
  - [Results](#results)
  - [Decode Follows the Memory Roofline](#decode-follows-the-memory-roofline)
  - [Context Cost Is the KV Cache Read](#context-cost-is-the-kv-cache-read)
  - [Prefill Saturates at the Compute Ceiling](#prefill-saturates-at-the-compute-ceiling)
  - [Pipelined vs Synchronous Timing](#pipelined-vs-synchronous-timing)
- [Limitations](#limitations)
- [How to Reproduce](#how-to-reproduce)
- [Next Steps](#next-steps)

## TL;DR

- **Decode is memory-bound.** One request generates **160.5 tokens/s** at 128 tokens of context. That is
  **92 %** of the bandwidth model built from measured bytes and measured bandwidth (174 tokens/s), and
  **80 %** of the physical ceiling (200 tokens/s).
- **Each token of context costs 1.05 µs per generated token**, matching the predicted cost of reading the
  KV cache (1.0 µs). At 2,048 tokens of context, decode drops to 121 tokens/s.
- **Prefill is compute-bound above ~60 tokens** and plateaus at **1,880 tokens/s**, 90 % of the measured
  compute ceiling. It gains only 4 % between 512 and 2,048 prompt tokens.
- **A simple byte count predicts the measured speed within 10 %.** To decode faster on this machine,
  read fewer bytes per token; computing faster does not help.

## Introduction

Before studying how a Mixture-of-Experts model routes its tokens, we need to know what limits it on this
machine. This experiment answers the simplest question: with one request at a time, how fast does
OLMoE-1B-7B generate and read tokens, and does a model built from first principles explain the numbers?

The result is the reference the later experiments compare against, and it fixes which resource
(memory bandwidth or compute) each optimization must target.

## Mechanism

OLMoE has 16 layers of 64 experts. The router sends each token to 8 experts per layer. During decode, each
generated token must read every weight it uses once, for very little computation. The bytes were
measured from the quantized checkpoint, not assumed ([roofline](../../../docs/roofline.md)):

```
bytes per decoded token = 210.4 MB   attention + router + output head (read every step)
                        + 453.0 MB   8 experts × 16 layers × 3.54 MB
                        + 0.131 MB × context length   (KV cache)
```

Dividing by the measured streaming bandwidth (136 GB/s) gives the **ceiling**. Reading expert-sized
matrices measured only 111 GB/s, which gives a tighter **model**. During prefill, many tokens share
each weight read, so compute (4.94 TFLOP/s measured for 4-bit matmuls) becomes the limit beyond a
**ridge point of ~59 tokens**.

## Setup

| Item | Setting |
|---|---|
| Model | `mlx-community/OLMoE-1B-7B-0125-4bit` (4-bit, group size 64), 64 experts, top-8, 16 layers |
| Backend | MLX 0.33.0, mlx-lm 0.32.2, in-process, no HTTP server |
| Hardware | Apple M3 Pro, 18 GB unified memory, 6 P-cores + 6 E-cores, **battery power** |
| Workload | Contiguous English Wikipedia text from the project corpus, greedy decoding |
| Decode | Context 128, 512, 1,024, 2,048 tokens; 64 generated tokens; first 4 excluded |
| Prefill | Prompt length 16 to 2,048 tokens, one sequence, fresh KV cache |
| Timing | Per-token timestamps after the token is materialized; pipelined and synchronous loops |
| Design | 16 conditions, 1 warm-up each, 5 repetitions, order shuffled per repetition (seed 1) |
| Statistics | Median and 95 % bootstrap CI (10,000 resamples) |

The protocol and hypotheses were committed before the run: [README.md](README.md),
[pre-registration](../../../docs/preregistration.md).

## Evaluation

### Hypotheses

| ID | Hypothesis | Prediction | Result | Verdict |
|---|---|---|---|---|
| H1a | Decode at batch 1 is memory-bound | 110–175 tokens/s at context 128 | **160.5** [134.6, 164.4] | **Supported** |
| H1b | Context cost is the KV cache read | ≈ 1.0 µs per context token | **1.05 µs** (linear fit, 4 lengths) | **Supported** |
| H1c | Prefill becomes compute-bound above ~60 tokens | Plateau 800–2,100 tokens/s; < +30 % from 512 to 2,048 | **1,880** tokens/s; **+4 %** | **Supported** |

<p align="center"><sub><em>Table 1: Pre-registered hypotheses and outcomes.</em></sub></p>

### Results

<div align="center">
<img src="figures/01_throughput_vs_roofline.svg" width="1000">
</div>
<p align="center"><sub><em>Figure 1: Left, decode throughput versus context length, against the ceiling (dashed) and the bandwidth model (dotted). Right, prefill throughput versus prompt length, against the minimum of the memory and compute ceilings. Error bars: 95 % bootstrap CI.</em></sub></p>

| Phase | Length (tokens) | Method | Median (tokens/s) | 95 % CI |
|---|---|---|---|---|
| Decode | 128 | pipelined | 160.5 | [134.6, 164.4] |
| Decode | 128 | synchronous | 141.4 | [140.3, 142.4] |
| Decode | 512 | pipelined | 149.6 | [143.4, 153.9] |
| Decode | 1,024 | pipelined | 138.6 | [131.9, 139.9] |
| Decode | 2,048 | pipelined | 121.1 | [118.9, 122.0] |
| Prefill | 64 | — | 1,090 | [895, 1,120] |
| Prefill | 512 | — | 1,804 | [1,800, 1,821] |
| Prefill | 2,048 | — | 1,880 | [1,865, 1,885] |

<p align="center"><sub><em>Table 2: Selected results. Full table: <a href="figures/results.md">figures/results.md</a>. Raw data: <a href="../../../results/runtime_baseline/olmoe.json">results/runtime_baseline/olmoe.json</a>.</em></sub></p>

### Decode Follows the Memory Roofline

At 128 tokens of context, the model reads 680 MB per generated token. At 136 GB/s, the physical ceiling
is 200 tokens/s; with experts read at the measured 111 GB/s, the model predicts 174 tokens/s. The
measured **160.5 tokens/s** sits 8 % below the model. The likely remainder, not measured separately,
is the dispatch of about 20 GPU kernels per layer across 16 layers.

The lower bound of the 128-token CI (134.6) comes from a single slow repetition; the four others were
within 162–164 tokens/s.

### Context Cost Is the KV Cache Read

Each token of context adds 131 KB of keys and values that every later step must read. The predicted cost
is 131 KB / 136 GB/s = 0.96 µs per context token. A linear fit of time per token against context length
gives **1.05 µs**: decode slows from 6.2 ms to 8.3 ms per token between 128 and 2,048 tokens of context.

### Prefill Saturates at the Compute Ceiling

Below the ridge point, prefill is limited by reading all experts once (3.8 GB). Above it, the 2.4 GFLOP
per token dominate. Throughput rises from 472 tokens/s at 16 tokens to **1,880 tokens/s** at 2,048,
90 % of the 2,097 tokens/s compute ceiling. The ceiling ignores quadratic attention and the small
per-expert matrices (about L/8 rows each), so it is optimistic.

### Pipelined vs Synchronous Timing

The synchronous loop waits for each token before building the next step. The pipelined loop (the
`mlx-lm` default) builds step *n + 1* while the GPU runs step *n*. The gap, **160.5 versus 141.4
tokens/s at context 128**, is about 0.8 ms per token of CPU graph construction that pipelining hides.
Throughput figures use the pipelined loop; cost attributions use the synchronous loop.

## Limitations

1. **Battery power** (31 % to 30 % during the run). GPU utilization stayed at 98 % and no thermal warning
   was recorded, but performance on AC power was not measured.
2. **No GPU frequency or power telemetry**: `powermetrics` requires passwordless `sudo`, which was not
   available.
3. **One warm-up per condition**, while the pre-registration specified two.
4. **One text source** (English Wikipedia) and greedy decoding. Decode at batch 1 reads 8 experts per
   layer whatever they are, so the text should not matter here; this was not tested.
5. **Single request at a time**: nothing is said about batching, which changes how experts are read
   (see [Batch Scaling](#next-steps)).

## How to Reproduce

```bash
uv sync
uv run python -m scripts.weight_bytes        # bytes per component
uv run python -m scripts.bandwidth           # memory bandwidth
uv run python -m scripts.flops               # compute ceiling
uv run python -m scripts.roofline            # predictions
uv run python -m scripts.runtime_baseline    # measurements → results/runtime_baseline/olmoe.json
uv run python -m scripts.figures_runtime_baseline
```

Run on AC power with Low Power Mode off and as few applications open as possible.

## Next Steps

| Experiment | Question |
|---|---|
| Runtime Baseline, AC power | Do the numbers hold on AC power, with two warm-ups per condition? |
| Computational Sparsity | How much does activating 8 of 64 experts save, compared to all 64 and to a dense 1B model? |
| Batch Scaling | Does MLX re-read each expert for every request below 32 requests per batch? |
