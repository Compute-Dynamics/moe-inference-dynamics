# Next-Layer Prediction: Guessing the Experts Before the Layer Runs

Level 1 · Characterization

By the Compute Dynamics team · 2026-12-21 · pre-registration `e76cbbc`

## Table of Contents
- [TL;DR](#tldr)
- [Introduction](#introduction)
- [Setup](#setup)
- [Evaluation](#evaluation)
  - [Hypotheses](#hypotheses)
  - [The Previous Layer Predicts Better Than the Previous Token](#the-previous-layer-predicts-better-than-the-previous-token)
  - [Prefetching Recovers Three Quarters of the Gap to the Oracle](#prefetching-recovers-three-quarters-of-the-gap-to-the-oracle)
  - [Prediction Holds Several Layers Ahead](#prediction-holds-several-layers-ahead)
- [What This Means for a Model That Does Not Fit in Memory](#what-this-means-for-a-model-that-does-not-fit-in-memory)
- [Limitations](#limitations)
- [How to Reproduce](#how-to-reproduce)
- [Next Steps](#next-steps)

## TL;DR

- **The experts of the previous layer predict the next layer's experts better than the previous token
  does.** From the routing decisions alone, **56 %** of the 8 experts are guessed one layer ahead,
  against **42 %** when reusing the previous token's experts and 12.5 % at random.
- **Prefetching the guessed experts lifts a 16-expert cache from 59 % to 70 % hits**, three quarters of
  the way to the oracle (73 %). The cost is **36 % more expert transfers**, but a quarter fewer misses on
  the critical path.
- **Prediction degrades slowly with distance**: 54 % two layers ahead, 51 % four layers ahead. That
  matters because one layer is too short to load experts from an SSD.
- **Combining both signals adds only 2.8 points**, short of the 3 points predicted.

## Introduction

An MoE whose experts do not fit in fast memory pays a slow load every time the router picks a
non-resident expert. [Expert Temporal Locality](../expert-temporal-locality/report.md) showed that an
LRU cache of 16 experts per layer serves 53–67 % of reads and that an oracle would serve 11–16 points
more. This experiment asks how much of that gap a **predictor** can recover, using only routing
decisions the system has already made when it must decide what to load.

## Setup

| Item | Setting |
|---|---|
| Model | `mlx-community/OLMoE-1B-7B-0125-4bit`, 64 experts, top-8, 16 layers |
| Traces | Teacher-forced routing of 6 domains × 64 sequences × 512 tokens ([capture](../expert-activation/report.md#setup)); no new model run |
| Split | Fit on sequences 0–31 of each domain, evaluate on 32–63 |
| Predictors | `temporal` (previous token, same layer), `cross` (same token, previous layer, via a 64 × 64 transition table per layer pair), `combo` (`cross` + 1 × `temporal`; the weight 1 was the best of 5 on the fit split) |
| Cache | 16 experts per layer and sequence, LRU, cold start, layers 1–15 |

**Simulator check.** With prefetching turned off, the new simulator reproduces the LRU hit rate of the
Expert Temporal Locality simulator to 10⁻¹² on every domain (asserted in the script). **Control.** The
random predictor scores **12.50 %**, the expected 8/64.

## Evaluation

### Hypotheses

| ID | Hypothesis | Prediction | Result | Verdict |
|---|---|---|---|---|
| H9a | The previous layer predicts the next layer's experts | `cross` recall@8 between 30 and 60 %, above `temporal` | **55.6 %**, above `temporal` (41.9 %) | **Supported** |
| H9b | Combining both signals helps | `combo` ≥ best single predictor + 3 points | **+2.8 points** (58.4 % vs 55.6 %) | **Not supported** |
| H9c | Prefetching closes part of the gap to the oracle | ≥ +5 hit points, ≥ 1/3 of the LRU–Belady gap | **+10.2 points**, **75 %** of a 13.6-point gap | **Supported** |
| H9d | Prefetching costs bounded extra traffic | Transfers ≤ 1.5 × LRU | **1.36 ×** | **Supported** |

<p align="center"><sub><em>Table 1: Pre-registered hypotheses and outcomes, mean of the 6 domains, evaluation split. Raw values: <a href="../../../results/next_layer_prediction/results.json">results/next_layer_prediction/results.json</a>.</em></sub></p>

### The Previous Layer Predicts Better Than the Previous Token

<div align="center">
<img src="figures/01_recall_per_layer.svg" width="1000">
</div>
<p align="center"><sub><em>Figure 1: Share of the 8 experts each predictor guesses before the layer runs, per layer, mean of the 6 domains. Dashed: random.</em></sub></p>

| Predictor | Recall@8 | Recall@16 |
|---|---|---|
| random (control) | 12.5 % | 25.0 % |
| previous token, same layer | 41.9 % | 50.2 % |
| same token, previous layer | 55.6 % | 76.2 % |
| both | **58.4 %** | **79.0 %** |

<p align="center"><sub><em>Table 2: Recall with 8 and 16 candidates, mean of the 6 domains.</em></sub></p>

The previous layer is the better signal in every layer, and the gap widens with depth: in layers
9–15 it guesses 62–64 % of the experts, while the previous token stays around 37–45 %. In the first
two layers both signals are weak (29–38 %).

Doubling the candidates from 8 to 16 raises the recall of the previous-layer predictor from 56 % to
76 %: most of the experts it misses are its next guesses. The previous-token predictor gains little
(42 % to 50 %), because it only has 8 candidates with a non-zero score; beyond them, choices are random.

By domain, `cross` ranges from **47.5 %** (C4) to **63.6 %** (math). Generic web text is again the
hardest to predict, as it was the most evenly spread in [Expert Load Imbalance](../expert-load-imbalance/report.md).

### Prefetching Recovers Three Quarters of the Gap to the Oracle

<div align="center">
<img src="figures/02_cache_with_prefetch.svg" width="1000">
</div>
<p align="center"><sub><em>Figure 2: Hit rate of a 16-expert cache per layer, layers 1–15, by domain: LRU alone, LRU with the 8 `combo` experts prefetched before each layer, and the Belady oracle (demand loading).</em></sub></p>

| | LRU | LRU + prefetch | Belady |
|---|---|---|---|
| Hit rate | 59.5 % | **69.7 %** | 73.1 % |
| Demand misses per token and layer | 3.24 | **2.43** | — |
| Prefetched experts per token and layer | 0 | 1.97 | — |
| All transfers per token and layer | 3.24 | 4.40 | — |

<p align="center"><sub><em>Table 3: Cache results, mean of the 6 domains.</em></sub></p>

Prefetching moves transfers off the critical path: misses that stall the layer drop by **25 %**, while
total traffic grows by 36 %. The gain is largest where LRU is weakest (arXiv: +13.6 points; C4:
+12.3) and smallest on code (+5.0), whose LRU hit rate was already 67.6 %.

**A bad predictor is worse than none.** Prefetching 8 random experts lowers the hit rate to **49.6 %**
and triples the traffic (10.0 transfers per token and layer): the random guesses evict useful experts.

Belady is the best possible policy **for demand loading**. Prefetching can in principle exceed it; here
it stays 3.4 points below.

### Prediction Holds Several Layers Ahead

| Distance | Recall@8 of the previous-layer predictor |
|---|---|
| 1 layer | 55.6 % |
| 2 layers | 54.2 % |
| 4 layers | 51.4 % |

<p align="center"><sub><em>Table 4: Predicting layer l+h from the experts of layer l, mean of the 6 domains.</em></sub></p>

## What This Means for a Model That Does Not Fit in Memory

One layer is short. At the measured 160.5 tokens/s, a layer takes about 0.39 ms, while 8 experts weigh
28 MB: loading them in that time would take 73 GB/s, far beyond an SSD. So prefetching **one** layer
ahead only hides part of a miss on this machine. Predicting **four** layers ahead keeps 51 % recall,
leaving about 1.6 ms, still short for 28 MB from an SSD but enough to start the loads that matter
most. Predicting further ahead, or predicting fewer but surer experts, is the design space this opens.

For a model like NemoChonk Flash (512 experts, top-10), the uniform baseline falls from 12.5 % to 2 %,
so the same method is worth more there, but none of these numbers transfers directly.

## Limitations

1. **No timing.** Hit rates and transfer counts only; whether a prefetch completes in time depends on
   the storage and is not measured.
2. **Routing decisions only.** Predictors that apply the next layer's router to the current hidden
   state, as some offloading systems do, need hidden states the traces do not contain. They may
   predict better.
3. **Teacher-forced text.** The generated traces (2 sequences per domain) are too short for a held-out
   split; Expert Temporal Locality found generated and reference text behave alike.
4. **One transition table for all domains.** A per-domain table might predict better; not tested.
5. **One cache size (16) and one policy (LRU).** LFU with prefetching was not simulated.
6. **H9b missed by 0.2 points.** The combination helps, but less than predicted; with a different
   weight grid it might cross 3 points, which is why the weight was fixed on the fit split only.

## How to Reproduce

```bash
uv run python -m scripts.prepare_data       # data/corpus.npz
uv run python -m scripts.capture_routing    # data/routing/*.parquet
uv run python -m scripts.next_layer_prediction
```

## Next Steps

| Experiment | Question |
|---|---|
| Expert Temporal Locality, real cache (H4c) | Does an SSD-backed cache reproduce the simulated hit rate, and how long is a miss? |
| Next-layer prediction from hidden states | Does applying the next router to the current hidden state beat 56 %? |
| Prefetch horizon and timing | With the measured miss cost, how many layers ahead must a prefetch start to finish in time? |
