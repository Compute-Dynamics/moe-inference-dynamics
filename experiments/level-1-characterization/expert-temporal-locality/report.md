# Expert Temporal Locality: How Often Tokens Reuse Their Experts

Level 1 · Characterization

By the Compute Dynamics team · 2026-12-19 · code at commit `3fccba6` · pre-registration `1e4dfed`

## Table of Contents
- [TL;DR](#tldr)
- [Introduction](#introduction)
- [Setup](#setup)
- [Evaluation](#evaluation)
  - [Hypotheses](#hypotheses)
  - [Consecutive Tokens Share Their Experts](#consecutive-tokens-share-their-experts)
  - [A Quarter of the Experts Serves More Than Half the Reads](#a-quarter-of-the-experts-serves-more-than-half-the-reads)
  - [Which Cache Policy](#which-cache-policy)
  - [Generated Text Behaves Like Reference Text](#generated-text-behaves-like-reference-text)
- [What This Means for a Model That Does Not Fit in Memory](#what-this-means-for-a-model-that-does-not-fit-in-memory)
- [Limitations](#limitations)
- [How to Reproduce](#how-to-reproduce)
- [Next Steps](#next-steps)

## TL;DR

- **Consecutive tokens reuse 37–47 % of their experts**, against 12.5 % for random routing. A reused
  expert typically comes back **2–3 tokens** later; 89–92 % of reuses happen within 16 tokens.
- **A small cache captures most reads.** Keeping 16 of the 64 experts per layer (25 %) serves
  **53–67 %** of expert reads with LRU eviction; 32 experts serve **77–88 %**.
- **Recommended policy: per-sequence LFU**, 1–5 points above LRU at 12–24 experts per layer depending on
  the domain (2.4–3.3 on average). A static
  cache of the globally most popular experts is much worse: 23 % versus 53 % on generic web text at 16
  experts.
- **An oracle (Belady) is 11–16 points above LRU at 16 experts.** A predictor of the next experts, for
  example from the previous layer's routing, could recover part of that gap.
- **Simulation only.** The SSD-backed cache that validates the simulator is written but was not run.

## Introduction

A Mixture-of-Experts model with hundreds of billions of parameters does not fit in the memory of one
machine. Its experts can live on an SSD or in slower memory, with only some of them resident. That only
works if the experts a token needs are often already resident. This experiment measures how often
consecutive tokens reuse the same experts, and how much a cache of a given size would capture.

## Setup

| Item | Setting |
|---|---|
| Traces | Routing from [Expert Activation](../expert-activation/report.md): reference text (16 sequences × 512 tokens per domain) and model-generated text (8 prompts × 256 sampled tokens per domain, temperature 0.8, seed 7) |
| Cache | One cache per layer and per sequence, capacity C ∈ {8, 12, 16, 24, 32, 48} experts, empty at the start of each sequence (cold misses counted) |
| Demand | All 8 selected experts must be resident for the token, so C ≥ 8 |
| Policies | **LRU**: evict the least recently used. **LFU**: evict the least frequently used in the sequence, ties broken by recency. **Belady**: evict the expert needed furthest in the future (oracle, the best achievable). **Static**: keep the C experts most used over the whole corpus, never change |
| Metric | **Hit rate** = selections already resident / all selections |
| Baseline | Random routing hit rate = C / 64 |

## Evaluation

### Hypotheses

| ID | Hypothesis | Prediction | Result | Verdict |
|---|---|---|---|---|
| H4a | Consecutive tokens reuse experts above chance | Overlap with previous token 25–50 % (chance 12.5 %) | **36.9–46.5 %** | **Supported** |
| H4b | LRU hit rate at C = 16 | ≥ 40 % | **52.7–67.4 %** | **Supported** |
| H4b | LRU hit rate at C = 32 | ≥ 65 % | **76.6–87.9 %** | **Supported** |
| H4b | Belady − LRU at C = 16 | ≥ 10 points | **10.9–15.6 points** | **Supported** |
| H4b | LFU ≥ LRU at small capacities | Yes | Yes, 6/6 domains | **Supported** |
| H4c | A real SSD-backed cache reproduces the simulated hit rate and the time model | Exact hit rate; time within ±20 % | — | **Not run** |

<p align="center"><sub><em>Table 1: Pre-registered hypotheses and outcomes. Raw values: <a href="../../../results/expert_temporal_locality/simulation.json">results/expert_temporal_locality/simulation.json</a>.</em></sub></p>

### Consecutive Tokens Share Their Experts

| Domain | Overlap with previous token | Reused within 1 token | Within 4 | Within 16 | Median reuse distance |
|---|---|---|---|---|---|
| `code` | 46.5 % | 47.0 % | 72.4 % | 92.4 % | 2 tokens |
| `math` | 46.3 % | 48.1 % | 72.1 % | 90.9 % | 2 tokens |
| `wiki_fr` | 40.4 % | 41.2 % | 66.4 % | 90.0 % | 2 tokens |
| `arxiv` | 38.7 % | 38.9 % | 62.8 % | 89.0 % | 3 tokens |
| `wiki_en` | 38.1 % | 38.6 % | 63.9 % | 90.1 % | 3 tokens |
| `c4` | 36.9 % | 37.5 % | 62.2 % | 89.6 % | 3 tokens |

<p align="center"><sub><em>Table 2: Reuse of experts across tokens, same layer, reference text. Overlap = |experts at t ∩ experts at t−1| / 8. Reuse distance = tokens since the same expert was last selected in that layer.</em></sub></p>

The more specialized the text, the more experts it reuses: code and math reuse almost half of their
experts from one token to the next.

### A Quarter of the Experts Serves More Than Half the Reads

<div align="center">
<img src="figures/01_lru_hit_rate.svg" width="1000">
</div>
<p align="center"><sub><em>Figure 1: LRU hit rate as a function of cache capacity per layer, per domain. Left, reference text. Right, text generated by the model. Dashed line: random routing (C/64).</em></sub></p>

At 8 experts, the cache only holds the previous token's experts, so the hit rate equals the overlap. Each
extra slot keeps an expert that is likely to return within a few tokens: at 16 experts per layer, LRU
serves 53 % of reads on C4 and 67 % on code.

### Which Cache Policy

<div align="center">
<img src="figures/02_cache_policies.svg" width="800">
</div>
<p align="center"><sub><em>Figure 2: Hit rate of four policies, averaged over the six domains (reference text).</em></sub></p>

| Capacity (experts per layer) | Static | LRU | LFU | Belady (oracle) | Random |
|---|---|---|---|---|---|
| 8 | 24.7 | 41.2 | 41.2 | 41.2 | 12.5 |
| 12 | 33.5 | 50.9 | 54.0 | 62.5 | 18.8 |
| 16 | 41.4 | 58.9 | **62.2** | 72.8 | 25.0 |
| 24 | 55.2 | 71.6 | **74.0** | 84.2 | 37.5 |
| 32 | 67.1 | 81.0 | **82.7** | 90.6 | 50.0 |
| 48 | 86.7 | 93.6 | 94.1 | 96.8 | 75.0 |

<p align="center"><sub><em>Table 3: Hit rate in %, mean of the six domains.</em></sub></p>

- **LFU beats LRU by 1.3–4.9 points** between 12 and 24 experts (2.4–3.3 on average), with no knowledge
  of the future. The gain is smallest on C4 and largest on French. Within a
  sequence, a frequently used expert is a better bet than a recently used one.
- **A static cache is the worst option** on generic text (C4 at 16 experts: 23 % static versus 53 % LRU).
  Which experts matter changes from passage to passage, which matches the short-window concentration
  measured in [Expert Load Imbalance](../expert-load-imbalance/report.md).
- **Belady leaves 11–16 points on the table** at 16 experts. That is the gain available to a cache that predicts the
  next experts instead of reacting.

### Generated Text Behaves Like Reference Text

On text sampled from the model itself, overlap is 37.6–45.6 % and LRU at 16 experts reaches 58.1 % on
average, against 58.9 % on reference text. The locality is not an artifact of teacher forcing.

## What This Means for a Model That Does Not Fit in Memory

This is an interpretation, not a measurement on a larger model. If a model of the same design keeps 25 %
of its experts per layer resident, more than half of its expert reads would not touch the slow tier,
and an expert evicted too early is likely needed again within a few tokens. Two questions decide whether
that is enough: how long a miss costs (SSD read of an expert, measured by H4c), and whether larger
models reuse experts as much as OLMoE does.

## Limitations

1. **Simulation only.** The cache was simulated on recorded routing. The real SSD-backed cache
   (`scripts/expert_cache_ssd.py`) was not run, so neither the hit rate in practice nor the time saved is
   measured.
2. **One request at a time.** With several requests sharing a cache, reuse across requests adds to
   reuse within a sequence; it was not measured.
3. **Per-layer caches of equal size.** Layers differ in imbalance; a shared budget allocated by layer
   may do better.
4. **Reference traces use 16 of 64 sequences per domain** to keep the simulation fast.
5. **Same corpus and checkpoint limits** as [Expert Activation](../expert-activation/report.md#limitations).

## How to Reproduce

```bash
uv run python -m scripts.capture_routing
uv run python -m scripts.analyze_routing
uv run python -m scripts.expert_cache_ssd     # H4c, not run yet: writes 3.6 GB to data/experts.bin
```

## Next Steps

| Experiment | Question |
|---|---|
| Expert Temporal Locality, H4c | Does an SSD-backed cache match the simulated hit rate, and does `t = t_base + misses × t_miss` predict its speed within 20 %? |
| Expert prefetching | How much of the Belady gap can a predictor from the previous layer's routing recover? |
