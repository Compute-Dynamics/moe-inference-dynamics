# Expert Activation: Which Experts Work, by Kind of Text

Level 1 · Characterization

By the Compute Dynamics team · 2026-12-19 · code at commit `3fccba6` · pre-registration `1e4dfed`

## Table of Contents
- [TL;DR](#tldr)
- [Introduction](#introduction)
- [Setup](#setup)
- [Evaluation](#evaluation)
  - [Hypotheses](#hypotheses)
  - [Specialized Text Concentrates the Work](#specialized-text-concentrates-the-work)
  - [Prefill and Decode Route the Same Way](#prefill-and-decode-route-the-same-way)
  - [Co-Activation Is Low, With Strong Pairs in Deep Layers](#co-activation-is-low-with-strong-pairs-in-deep-layers)
  - [Vocabulary Specialization Does Not Grow With Depth](#vocabulary-specialization-does-not-grow-with-depth)
- [Limitations](#limitations)
- [How to Reproduce](#how-to-reproduce)
- [Next Steps](#next-steps)

## TL;DR

- **Experts specialize strongly by kind of text.** In layer 8, one expert is selected for **98 %** of
  French Wikipedia tokens, against 12.5 % if routing were uniform. Math reaches **98 %** (layer 9),
  arXiv **87 %** (layer 15), code **86 %** (layer 5). Generic web text (C4) peaks at 41 %.
- **Code and arXiv are more concentrated than generic web text** in 16 and 15 of 16 layers, as the
  OLMoE paper reports (§5.3).
- **Prefill and decode choose the same experts for 99.75–99.86 % of selections**, so routing can be
  analyzed from fast prefill passes and applied to generation.
- **Two paper findings did not replicate.** 1.9 % of expert pairs are co-selected more than half the
  time (prediction: under 1 %), and vocabulary specialization does not grow steadily with depth
  (Spearman ρ = 0.26, prediction: above 0.5).

## Introduction

A Mixture-of-Experts model only pays for the experts it selects. Which experts it selects, and how much
that depends on the input, decides what a cache or an offloading scheme can exploit. This experiment
records every routing decision over six kinds of text and asks whether the specialization reported for
OLMoE-1B-7B-0924 holds for the 0125 checkpoint run in MLX.

## Setup

| Item | Setting |
|---|---|
| Model | `mlx-community/OLMoE-1B-7B-0125-4bit`, 64 experts, top-8, 16 layers |
| Backend | MLX 0.33.0, mlx-lm 0.32.2, router recorded by replacing the MoE block's `__call__` with an identical copy |
| Corpus | 6 domains × 64 sequences × 512 tokens = 196,608 tokens ([manifest](../../../results/corpus_manifest.json)) |
| Domains | `code` (CodeParrot), `arxiv` (arXiv articles), `math` (MATH algebra, problem + solution), `wiki_en`, `wiki_fr` (Wikipedia 2023-11), `c4` (C4 validation) |
| Sampling | Documents shuffled with seed 1234 and capped at 512 tokens, 64–167 documents per domain |
| Passes | Teacher-forced prefill of every sequence; token-by-token decode replay of 2 sequences per domain |
| Recorded | Pre-softmax router logits and top-8 indices, per token, layer and position (Parquet, 415 MB, not versioned) |

**Instrumentation check.** Perplexity on 8 C4 sequences is identical to the last bit with and without
the recorder (2.740448), and 128 generated tokens are identical across all recording conditions
([check](../../../results/proto/hooks.json)). **Accounting check.** 25,165,824 recorded selections =
196,608 tokens × 8 experts × 16 layers.

## Evaluation

### Hypotheses

| ID | Hypothesis | Prediction | Result | Verdict |
|---|---|---|---|---|
| H2a | Specialized domains concentrate expert use more than generic web text | Max specialization higher for code and arXiv than C4 in ≥ 12/16 layers | code **16/16**, arXiv **15/16** | **Supported** |
| H2b | At least one expert exceeds 50 % specialization on code or arXiv | Yes | arXiv, layer 15, expert 17: **87 %** | **Supported** |
| H2c | Prefill and decode route the same tokens to the same experts | ≥ 99 % top-8 overlap | **99.75–99.86 %** | **Supported** |
| H2d | Co-activation is low | Median ≈ 11 %, < 1 % of pairs above 50 % | median 5.3–9.2 %; **1.9 %** of pairs above 50 % | **Not supported** |
| H2e | Vocabulary specialization grows with depth | Spearman ρ > 0.5 | **ρ = 0.26** (p = 0.32) | **Not supported** |

<p align="center"><sub><em>Table 1: Pre-registered hypotheses and outcomes. Raw values: <a href="../../../results/expert_activation/results.json">results/expert_activation/results.json</a>.</em></sub></p>

### Specialized Text Concentrates the Work

**Domain specialization** of an expert is the share of a domain's tokens for which that expert is among
the 8 selected. Uniform routing gives 8/64 = 12.5 %.

<div align="center">
<img src="figures/01_domain_specialization.svg" width="1000">
</div>
<p align="center"><sub><em>Figure 1: Domain specialization of the 64 experts in layers 0, 7 and 15, per domain. Dashed line: uniform routing (12.5 %).</em></sub></p>

<div align="center">
<img src="figures/02_max_specialization_and_vocabulary.svg" width="1000">
</div>
<p align="center"><sub><em>Figure 2: Left, specialization of the most-used expert in each layer, per domain. Right, vocabulary specialization per layer (top-1 expert, input token, token IDs seen at least 8 times).</em></sub></p>

| Domain | Max specialization, lowest layer | Max specialization, highest layer |
|---|---|---|
| `wiki_fr` | 43.5 % | **98.4 %** (layer 8) |
| `math` | 50.4 % | **97.8 %** (layer 9) |
| `arxiv` | 33.6 % | **87.2 %** (layer 15) |
| `code` | 67.4 % | **86.3 %** (layer 5) |
| `wiki_en` | 27.1 % | 51.9 % (layer 11) |
| `c4` | 20.6 % | 40.8 % (layer 6) |

<p align="center"><sub><em>Table 2: Range across the 16 layers of the most-used expert's specialization.</em></sub></p>

French, math and code each have an expert that sees almost every token of the domain. Generic web
text spreads its tokens most evenly, which is what the training load-balancing loss aims for.

### Prefill and Decode Route the Same Way

Feeding a sequence token by token with a KV cache and feeding it all at once should give the same
routing. They agree on **99.75 % (code) to 99.86 % (French)** of expert selections. The residual
0.2 % are likely near-ties flipped by different floating-point reduction orders. This licenses the
fast prefill traces used in this experiment and in [Expert Temporal Locality](../expert-temporal-locality/report.md).

### Co-Activation Is Low, With Strong Pairs in Deep Layers

**Co-activation** of experts *i* and *j* is the share of tokens selecting *i* that also select *j*.
Independent selection gives 7/63 ≈ 11 %. The median over pairs is **5.3–9.2 %**, below independence,
but **1.9 %** of pairs exceed 50 %: 0.1 % in layer 1, rising to 3.6 % in layer 10. Some pairs reach
100 %.

A likely part of the 100 % pairs comes from rarely used experts: an expert selected five times with
the same partner each time scores 100 % on five tokens. This experiment did not filter by expert
frequency.

### Vocabulary Specialization Does Not Grow With Depth

**Vocabulary specialization** of a token ID is the share of its occurrences sent to its most frequent
top-1 expert. It jumps from **39 % (layer 0) to 60 % (layer 2)**, then stays between 48 % and 59 %.
The rank correlation with depth is ρ = 0.26.

The metric differs from the paper's: this report averages over token IDs, the paper averages per
expert. The non-replication may come from the metric rather than the model.

## Limitations

1. **Different checkpoint from the paper** (0125 versus 0924): expert IDs cannot be compared, only
   trends.
2. **64 sequences per domain**: enough for the specialization trends, thin for rare experts and rare
   pairs.
3. **Co-activation is not filtered by frequency**, so the share of strong pairs may be inflated.
4. **Vocabulary metric differs from the paper's**, so H2e is not a strict replication.
5. **Domain choice is provisional** and was not weighted by any target workload.

## How to Reproduce

```bash
uv run python -m scripts.prepare_data       # data/corpus.npz, results/corpus_manifest.json
uv run python -m scripts.proto_hooks        # instrumentation check
uv run python -m scripts.capture_routing    # data/routing/*.parquet
uv run python -m scripts.analyze_routing    # results + figures for this experiment and the next two
```

## Next Steps

| Experiment | Question |
|---|---|
| [Expert Load Imbalance](../expert-load-imbalance/report.md) | How uneven is the load per layer, and over short windows? |
| [Expert Temporal Locality](../expert-temporal-locality/report.md) | How often does a token reuse the experts of the tokens before it? |
| Expert Activation, frequency filter | Do strong pairs survive when only experts selected ≥ 1,000 times are kept? |
