# Slow Link: When Do Routing Regularities Pay Off?

Level 1 · Characterization

By the Compute Dynamics team · 2026-12-24 · pre-registration `b182f90`

## Table of Contents
- [TL;DR](#tldr)
- [Introduction](#introduction)
- [Setup](#setup)
- [Evaluation](#evaluation)
  - [Hypotheses](#hypotheses)
  - [The Next Router Guesses 84 % of the Experts](#the-next-router-guesses-84--of-the-experts)
  - [A Routing-Aware Policy Beats LRU by 4 Points](#a-routing-aware-policy-beats-lru-by-4-points)
  - [Splitting the Budget Across Layers Brings Nothing](#splitting-the-budget-across-layers-brings-nothing)
  - [Prefetching Pays Only on a Fast Link](#prefetching-pays-only-on-a-fast-link)
  - [Memory Budget, Not Policy, Sets the Slowdown](#memory-budget-not-policy-sets-the-slowdown)
- [What This Means for a Model That Does Not Fit in Memory](#what-this-means-for-a-model-that-does-not-fit-in-memory)
- [Limitations](#limitations)
- [How to Reproduce](#how-to-reproduce)
- [Next Steps](#next-steps)

## TL;DR

- **Applying the next layer's router to the current hidden state guesses 84 % of its 8 experts**, against
  56 % for the transition table of [Next-Layer Prediction](../next-layer-prediction/report.md). With 16
  candidates it finds 97 %. Two layers ahead it still guesses 78 %.
- **Prefetching shortens a token only when transfers are cheap compared to compute.** With the best
  predictor and a prefetch size chosen on held-out data, the simulated time per token drops by **15–21 %**
  for *r* between 0.1 and 0.5 (r = expert transfer time ÷ layer compute time), by **10 %** at r = 1,
  **4 %** at r = 2 and **nothing** from r = 5. Prefetching 8 new experts per layer, as pre-registered,
  stops paying at **r ≈ 0.17**: below the 0.5–2 predicted.
- **Memory budget dominates.** With 16 experts per layer (25 % of the model) and r = 1, a token takes
  **3.9×** as long as with every expert in memory, even with the best prefetch. Reaching 1.4× needs
  three quarters of the experts resident.
- **Cheaper levers are small**: a routing-aware eviction policy gains **3.9 hit points** over LRU (supported);
  splitting the budget unevenly across layers gains **0.1** (refuted).

## Introduction

An MoE that does not fit in fast memory must fetch experts over a slower link. Earlier reports measured
the routing regularities a system could exploit: tokens reuse their experts
([Expert Temporal Locality](../expert-temporal-locality/report.md)) and the next layer's experts can be
guessed ([Next-Layer Prediction](../next-layer-prediction/report.md)). Both reported hit rates. A hit
rate does not say whether a token gets faster: prefetching adds transfers, and on a saturated link extra
transfers cost time.

This experiment turns hit rates into time per token. It expresses every result against one ratio,
**r = time to transfer one expert ÷ compute time of one layer**, because two machines mostly differ by
that ratio. Measuring *r* on this Mac needs AC power and comes later; the results below say what each
value of *r* implies.

## Setup

| Item | Setting |
|---|---|
| Model | `mlx-community/OLMoE-1B-7B-0125-4bit`, 64 experts, top-8, 16 layers; one expert = 3,538,944 B |
| Traces | Teacher-forced routing, 6 domains × 64 sequences × 512 tokens; fit on sequences 0–31, evaluate on 32–63 |
| `gate` predictor | Router of layer *l+h* (its normalization, then its gate) applied to layer *l*'s residual stream after attention, before layer *l*'s MoE runs. No fitting |
| Cache | Per sequence and layer, cold start, 16 experts per layer unless stated |
| Time model | Times in units of one layer's compute. Demand misses of layer *l* are issued when *l* starts; prefetches for layer *l+h* right after, ranked by confidence. One link per sequence, served in issue order. A layer starts when its experts have arrived |

**Capture check.** The forward pass that records the residual stream also recomputes the true top-8 of
every layer; it must equal the existing traces. A first version compared an argpartition on fp16 logits
and differed on **0.12 %** of token-layers (near-ties). Computing the top-8 as the router does (precise
softmax, then argpartition) gave **0 mismatches out of 3,145,728**.

**Simulator checks** (asserted in the script). Without prefetch, the time model reduces to
`slowdown = 1 + r × misses per layer` and reproduces the LRU hit rate of the cache simulator to 10⁻¹².
With the EXP-009 prefetch, it reproduces the hit rate of the EXP-009 simulator to 10⁻¹². No policy
exceeds Belady.

**Added, not pre-registered.** The pre-registered prefetch transfers the *n* best experts *that are not
resident*, searching down to the 16th candidate. Next-Layer Prediction instead transfers the experts
missing among the top *n*. Both are reported; the second turned out cheaper.

## Evaluation

### Hypotheses

| ID | Hypothesis | Prediction | Result | Verdict |
|---|---|---|---|---|
| H10a | Link throughput on this Mac | 2–7 GB/s; *r* in [1, 5] | — | **Not run** (needs AC power) |
| H10b | The next router predicts better than the transition table | `gate` recall@8 ≥ `cross` + 10 points | **83.8 %** vs 55.6 % (**+28.2**) | **Supported** |
| H10c | A routing-aware policy beats LRU | best of LFU / `aware` ≥ LRU + 3 points | `aware` **62.5 %** vs 58.6 % (**+3.9**); no policy above Belady (72.5 %) | **Supported** |
| H10d | Splitting the budget by miss-ratio curves helps | ≥ uniform + 2 points | **+0.1** (58.69 % vs 58.60 %) | **Refuted** |
| H10e | Prefetching 8 pays below a break-even *r\** | 0.5 ≤ *r\** ≤ 2; smaller *n* raises *r\** | *r\** = **0.17** (one layer ahead), 0.16 (two); *n* = 4: 0.44, *n* = 2: 1.23 | **Refuted** (break-even lower); the effect of *n* is as predicted |
| H10f | Replaces H5: budget curve | at 256 slots and r ≥ 1, slowdown > 3× | **3.9×** at r = 1 with the best configuration | **Supported** |
| H4c, H10g | Real cache and real prefetch | see pre-registration | — | **Not run** (needs AC power) |

<p align="center"><sub><em>Table 1: Pre-registered hypotheses and outcomes, mean of the 6 domains, evaluation split. Raw values: <a href="../../../results/slow_link/results.json">results/slow_link/results.json</a>.</em></sub></p>

### The Next Router Guesses 84 % of the Experts

<div align="center">
<img src="figures/01_predictors.svg" width="1000">
</div>
<p align="center"><sub><em>Figure 1: Share of the 8 experts guessed before the layer runs, per layer, mean of the 6 domains, evaluation split. Solid: one layer ahead; dashed: two layers ahead.</em></sub></p>

| Predictor | Recall@8, 1 layer ahead | Recall@8, 2 layers ahead | Recall@16, 1 layer ahead |
|---|---|---|---|
| transition table (`cross`) | 55.6 % | 54.2 % | 76.2 % |
| transition table + previous token (`combo`) | 58.4 % | 57.4 % | 79.0 % |
| next router on current state (`gate`) | **83.8 %** | **77.8 %** | **96.6 %** |

<p align="center"><sub><em>Table 2: Recall of each predictor, mean of the 6 domains.</em></sub></p>

The residual stream changes little from one layer to the next, so the next router, fed the current
state, nearly reproduces its own decision. `gate` beats the transition table in every layer: from
61 % at layer 1 to 87–90 % at layers 8–15. It varies little by domain (82.7 % for code to 85.1 % for
English Wikipedia), whereas the transition table ranged from 47.5 % to 63.6 %.

The transition table only sees *which* experts were picked; the router sees the hidden state that
caused the choice. That extra information is worth 28 points.

### A Routing-Aware Policy Beats LRU by 4 Points

| Policy | Hit rate, 16 experts per layer |
|---|---|
| LRU | 58.6 % |
| LFU (counts since sequence start) | 61.7 % |
| `aware` (moving average, decay 0.95, + 0.5 × popularity prior) | **62.5 %** |
| Belady (oracle) | 72.5 % |

<p align="center"><sub><em>Table 3: Eviction policies, all 16 layers, mean of the 6 domains. Decay and prior weight chosen on the fit split among 20 combinations.</em></sub></p>

`aware` closes **28 %** of the gap between LRU and the oracle. It wins on 5 of 6 domains; on arXiv LFU
is 0.3 points ahead. An expert used often in recent tokens is a better bet than the one used last.

### Splitting the Budget Across Layers Brings Nothing

The miss-ratio curves of the fit split move 4 slots from each of layers 1, 4 and 11 to layers 13–15
(allocation 16, 12, 16, 16, 12, 16, 16, 16, 16, 16, 16, 12, 16, 20, 20, 20). On the evaluation split it
gains **0.1 point**. The layers benefit from extra slots at nearly the same rate, so an even split is
already close to optimal for OLMoE.

### Prefetching Pays Only on a Fast Link

<div align="center">
<img src="figures/02_slowdown_vs_r.svg" width="1000">
</div>
<p align="center"><sub><em>Figure 2: Simulated slowdown against r, 16 experts per layer, `gate` one layer ahead, both axes logarithmic. Dashed: lower bound with Belady misses all hidden behind compute.</em></sub></p>

| *r* | LRU, no prefetch | Best prefetch (chosen on fit) | Change | Lower bound |
|---|---|---|---|---|
| 0.1 | 1.33 | 1.13 (8 of top 8) | **−15 %** | 1.00 |
| 0.3 | 1.99 | 1.63 (8 of top 8) | **−18 %** | 1.00 |
| 0.5 | 2.66 | 2.10 (2 new of top 16) | **−21 %** | 1.10 |
| 1 | 4.31 | 3.90 (missing of top 4) | **−10 %** | 2.20 |
| 2 | 7.63 | 7.34 (missing of top 2) | −4 % | 4.40 |
| 5 | 17.56 | 17.57 (missing of top 2) | 0 % | 11.01 |
| 10 | 34.12 | 34.63 (missing of top 2) | +1.5 % | 22.01 |

<p align="center"><sub><em>Table 4: Slowdown (time per token ÷ time with every expert in memory), evaluation split. The configuration was chosen per r on the fit split among 24 prefetch configurations; "no prefetch" was not among the candidates, which is why the change turns slightly positive at r ≥ 5.</em></sub></p>

**Mechanism.** Without prefetch, each miss costs a full transfer on the critical path:
`slowdown = 1 + r × misses`. Prefetching hides a transfer behind compute only if the link is idle. When
*r* is small, the link is idle most of the time and every guessed expert is free; when *r* is large, the
link is busy all the time, and every useless prefetch delays the transfers that matter.

So the right prefetch size shrinks as *r* grows:

| Prefetch configuration (`gate`, one layer ahead) | Transfers per token and layer | Hit rate | Break-even *r\** |
|---|---|---|---|
| none | 3.31 | 58.6 % | — |
| missing among top 2 | 3.41 | 65.5 % | 4.9 |
| missing among top 4 | 3.56 | 72.6 % | 2.6 |
| missing among top 8 | 4.46 | 83.6 % | 0.73 |
| 8 new, searching to the 16th (pre-registered) | 8.19 | 81.0 % | 0.17 |

<p align="center"><sub><em>Table 5: Cost and break-even of each prefetch size. Two layers ahead gives the same pattern with slightly lower break-evens (e.g. 0.56 for missing among top 8).</em></sub></p>

The pre-registered variant is the worst: it always finds 8 non-resident experts to load, so it moves
**2.5×** the traffic of no prefetch. The highest hit rate (83.6 %) does not give the lowest time once
*r* ≥ 0.5. **Hit rate is the wrong objective on a slow link**: the time per token is.

Two layers ahead does not help in this model: it gives more time per transfer, but the predictions
are worse (78 % vs 84 %), and the link, not the lead time, is the limit.

### Memory Budget, Not Policy, Sets the Slowdown

<div align="center">
<img src="figures/03_slowdown_vs_budget.svg" width="1000">
</div>
<p align="center"><sub><em>Figure 3: Slowdown against the number of expert slots in fast memory (16 layers × capacity; 1024 = whole model), LRU (dashed) and the configuration best at r = 1 on the fit split (solid), for three values of r.</em></sub></p>

| Slots (share of the model) | r = 0.3 | r = 1 | r = 3 |
|---|---|---|---|
| 128 (12.5 %) | 2.06 | 5.59 | 16.4 |
| 256 (25 %) | 1.67 | 3.90 | 11.0 |
| 512 (50 %) | 1.32 | 2.27 | 5.6 |
| 768 (75 %) | 1.11 | 1.41 | 2.5 |
| 1024 (100 %) | 1.02 | 1.10 | 1.3 |

<p align="center"><sub><em>Table 6: Slowdown with prefetch (missing among top 4, one layer ahead). At 1024 slots the remaining cost is the first load of each expert per sequence.</em></sub></p>

At r = 1, doubling memory from 25 % to 50 % of the model divides the slowdown by 1.7; the best prefetch
divides it by 1.1. Prediction and policy are refinements; the budget and the link set the order of
magnitude.

## What This Means for a Model That Does Not Fit in Memory

**Placing a machine on the curve needs one number per machine.** One OLMoE layer computes in 0.39 ms.
An expert of 3.54 MB crosses a link of *B* GB/s in 3.54 / *B* ms, so r ≈ 9 / *B*. An SSD around
5 GB/s (to be measured, H10a) would give r ≈ 1.8: prefetching would save about 4 % and a 25 % budget
would run near 7× slower than in-memory decode. A link of 30 GB/s would give r ≈ 0.3, where prefetching
saves about a fifth. These placements are estimates until the link is measured.

**For a large model on GPUs, the question becomes the same ratio with other numbers.** NemoChonk Flash
has 512 experts and top-10, and its experts sit behind PCIe or NVLink rather than an SSD. The finding
that should carry over is the shape: prefetch helps on a fast link with a few confident guesses, and
hurts on a saturated link. The specific break-evens belong to OLMoE.

## Limitations

1. **Simulation only.** The link, the overlap of compute and transfers, and the real prefetch thread
   are not measured. H10a, H4c and H10g wait for AC power.
2. **Simplified link.** One queue per sequence, served in issue order, fixed time per expert, no
   cancellation of useless prefetches, no priority for demand misses. A demand-first queue would lower
   the cost of bad prefetches and raise the break-evens.
3. **A layer is one block.** The model ignores that a prefetch could also overlap the attention of the
   same layer, and that demand misses could start before attention ends.
4. **Teacher-forced text, batch 1, one model.** Part G (a second MoE) is still to be pre-registered.
5. **"No prefetch" was missing from the configuration search**, which is why Table 4 shows small losses
   at r ≥ 5; a system would turn prefetching off there.

## How to Reproduce

```bash
uv run python -m scripts.capture_routing           # once: data/routing/teacher.parquet
uv run python -m scripts.capture_gate_prediction   # ~2 min, data/routing/gate_pred.npz
uv run python -m scripts.slow_link                 # ~12 min, results/slow_link/results.json and figures
```

Runs on battery: no time is measured.

## Next Steps

| Step | Question it answers |
|---|---|
| Link microbenchmark (H10a), on AC power | What is *r* on this Mac, and do concurrent reads raise throughput? |
| Real cache (H4c) | Does the real cache reproduce the simulated hit rate and the time model within ±20 %? |
| Real prefetch thread (H10g) | Does the measured time per token drop at the predicted configuration? |
| Demand-first link in the simulator | How much of the prefetch cost comes from queueing behind useless loads? |
| Second MoE (part G) | Which findings belong to OLMoE, and which carry over? |
