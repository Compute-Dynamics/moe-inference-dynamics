# Expert Load Imbalance: How Evenly the Experts Share the Work

Level 1 · Characterization

By the Compute Dynamics team · 2026-12-19 · code at commit `3fccba6` · pre-registration `1e4dfed`

## Table of Contents
- [TL;DR](#tldr)
- [Introduction](#introduction)
- [Setup](#setup)
- [Evaluation](#evaluation)
  - [Hypotheses](#hypotheses)
  - [Even Overall, With One Hot Expert per Layer](#even-overall-with-one-hot-expert-per-layer)
  - [Specialized Text Is Strongly Imbalanced](#specialized-text-is-strongly-imbalanced)
  - [Short Windows Are More Concentrated, but Less Than Predicted](#short-windows-are-more-concentrated-but-less-than-predicted)
- [Limitations](#limitations)
- [How to Reproduce](#how-to-reproduce)
- [Next Steps](#next-steps)

## TL;DR

- **Generic web text is spread evenly overall, yet every layer has a hot expert.** On C4, normalized
  entropy averages **0.98** (1 = perfectly even), but the busiest expert exceeds twice the mean load
  in **13 of 16 layers**.
- **Specialized text is strongly imbalanced.** The busiest expert carries at least 3× the mean load in
  16/16 layers for code, math and French, and 14/16 for arXiv, with peaks near 8×.
- **Short windows are more concentrated than whole texts, but less than predicted.** Over 64 consecutive
  tokens, inequality is 1.06–1.70× that of the same tokens in shuffled order. The prediction was 2×.
- **Practical consequence:** whenever requests share a step, the hot expert sets the pace. That is the
  case in batched serving, and when experts are spread across devices.

## Introduction

[Expert Activation](../expert-activation/report.md) showed that some experts dominate specific kinds of
text. This experiment measures how uneven the load is per layer, with three metrics that answer
different questions, and whether the load is more concentrated over short stretches of text, which is
what a cache sees.

## Setup

Same routing traces as [Expert Activation](../expert-activation/report.md): 6 domains × 64 sequences ×
512 tokens, teacher-forced prefill, top-8 indices per token and layer.

| Metric | What it measures | Even load | One expert does everything |
|---|---|---|---|
| **Max / mean** | Load of the busiest expert relative to the average | 1 | 8 (with top-8, an expert is at most in every token) |
| **Normalized entropy** | How spread the load is over all 64 experts | 1 | 0 |
| **Gini coefficient** | Inequality of the load distribution | 0 | ≈ 1 |
| **Coefficient of variation** | Standard deviation of the load over its mean | 0 | high |

The **load** of an expert is the number of tokens that select it in that layer.

## Evaluation

### Hypotheses

| ID | Hypothesis | Prediction | Result | Verdict |
|---|---|---|---|---|
| H3a | The training load-balancing loss holds on C4 | Max/mean ≤ 2 in ≥ 14/16 layers; mean entropy ≥ 0.95 | entropy **0.98**, but max/mean ≤ 2 in only **3/16** layers | **Not supported** |
| H3b | Specialized domains are more imbalanced | Max/mean ≥ 3 in ≥ 4 layers for at least one domain | code 16, math 16, `wiki_fr` 16, arXiv 14 layers | **Supported** |
| H3c | Load over 64-token windows is far more concentrated than over the corpus | Window Gini ≥ 2× corpus Gini | **1.15–2.19×** (only C4 ≥ 2); against a shuffled control **1.06–1.70×** | **Not supported** |

<p align="center"><sub><em>Table 1: Pre-registered hypotheses and outcomes. Raw values: <a href="../../../results/expert_load_imbalance/results.json">results/expert_load_imbalance/results.json</a>.</em></sub></p>

### Even Overall, With One Hot Expert per Layer

<div align="center">
<img src="figures/01_imbalance_per_layer.svg" width="1000">
</div>
<p align="center"><sub><em>Figure 1: Left, load of the busiest expert relative to the mean, per layer and domain. Right, normalized entropy of the load.</em></sub></p>

On C4, entropy stays between 0.96 and 0.99 in every layer, yet max/mean ranges from 1.6 to 3.2. The two
metrics do not contradict each other. Entropy summarizes all 64 experts and barely moves when one of them
is hot; max/mean looks only at that one. A serving system that waits for the slowest expert cares about
max/mean.

### Specialized Text Is Strongly Imbalanced

For code, math and French, the busiest expert carries **3.5–7.9× the mean load** depending on the
layer, and entropy falls as low as **0.80–0.83**. Imbalance grows with depth for code and math: entropy
goes from 0.93–0.94 in layer 0 to 0.83–0.85 in layer 13.

### Short Windows Are More Concentrated, but Less Than Predicted

A cache only sees recent tokens. The question is whether a short stretch of text concentrates on fewer
experts than the whole text does.

A Gini coefficient computed on a small sample is inflated even when the underlying distribution is
even: 64 tokens give only 512 selections over 64 experts. The pre-registered comparison with the corpus
Gini does not correct for that. This report adds a **shuffled control**: the same tokens in random
order, cut into the same 64-token windows.

| Domain | Window Gini (median) | Shuffled control | Ratio to control | Corpus Gini | Pre-registered ratio |
|---|---|---|---|---|---|
| `c4` | 0.48 | 0.28 | **1.70** | 0.22 | 2.19 |
| `wiki_en` | 0.50 | 0.36 | **1.39** | 0.31 | 1.65 |
| `wiki_fr` | 0.55 | 0.45 | **1.22** | 0.42 | 1.31 |
| `arxiv` | 0.48 | 0.41 | **1.18** | 0.37 | 1.31 |
| `code` | 0.66 | 0.59 | **1.13** | 0.53 | 1.24 |
| `math` | 0.61 | 0.58 | **1.06** | 0.54 | 1.15 |

<p align="center"><sub><em>Table 2: Concentration of the load over 64 consecutive tokens.</em></sub></p>

Text in order is always more concentrated than the same text shuffled, so the effect is real. It is
largest on generic text (C4, Wikipedia), where the whole-corpus load is even but each passage has its
own topic. It is smallest on math and code, which are already concentrated at the corpus level.

## Limitations

1. **Gini on small windows** is biased upward; only the shuffled-control ratio is a fair measure of
   temporal concentration. The pre-registered criterion did not include that control.
2. **Load counted per layer over a whole domain**, not per batch: the imbalance a batched server would
   see depends on the batch mix, which [Batch Scaling](#next-steps) records.
3. **Same corpus and checkpoint limits** as [Expert Activation](../expert-activation/report.md#limitations).

## How to Reproduce

```bash
uv run python -m scripts.capture_routing
uv run python -m scripts.analyze_routing
```

## Next Steps

| Experiment | Question |
|---|---|
| [Expert Temporal Locality](../expert-temporal-locality/report.md) | Can a small cache exploit the concentration of recent tokens? |
| Batch Scaling | Does a batch of same-domain requests run slower than a mixed batch because of the hot expert? |
