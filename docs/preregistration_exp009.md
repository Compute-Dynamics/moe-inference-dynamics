# Pre-registration of EXP-009 — Next-Layer Expert Prediction

Written **before** any cross-layer statistic was computed on the routing traces. Committed alone, before
the analysis script exists. This file extends [`preregistration.md`](preregistration.md) (`1e4dfed`),
which stays unchanged; the common rules there apply.

**What is already known, and therefore not a prediction.** Expert Temporal Locality measured that
consecutive tokens share 37–47 % of their experts in the same layer, and that an LRU cache of 16
experts per layer serves 53–67 % of reads while Belady serves 11–16 points more.

## Question

When layer *l* has routed a token, how well can we guess the 8 experts layer *l+1* will select for the
same token, early enough to start loading them? This bounds what prefetching can bring to an
offloaded MoE.

## Data and split

- Teacher-forced routing traces (`data/routing/teacher.parquet`), 6 domains × 64 sequences × 512
  tokens, 16 layers.
- **Fit** on sequences 0–31 of every domain, **evaluate** on sequences 32–63. No statistic from the
  evaluation sequences is used to build or tune a predictor.
- Targets: layers 1–15 (layer 0 has no previous layer).

## Predictors (each outputs a score per expert; the top 8 form the prediction)

| Name | Uses | Score of expert *f* at layer *l+1*, token *t* |
|---|---|---|
| `random` (control) | nothing | uniform random |
| `temporal` (known baseline) | experts of token *t−1* at layer *l+1* | 1 if *f* was selected, else 0 (ties broken at random) |
| `cross` | experts of token *t* at layer *l* | Σ over the 8 selected *e* of P(*f* at *l+1* \| *e* at *l*), estimated on the fit split |
| `combo` | both | `cross` + *w* · `temporal`, *w* picked on the fit split from {0.25, 0.5, 1, 2, 4} |

## Hypotheses

- **H9a.** `cross` recall@8 (share of the 8 true experts present in the 8 predicted) lies between
  **30 % and 60 %**, averaged over layers 1–15 and domains. `cross` is **not useful** if it scores below
  `temporal`.
- **H9b.** `combo` recall@8 ≥ max(`temporal`, `cross`) **+ 3 points**.
- **H9c.** In the EXP-004 cache simulation (per sequence and layer, LRU, 16 experts per layer, cold
  start), inserting the 8 `combo` experts into the cache before layer *l+1* runs raises the demand hit
  rate by **≥ 5 points** over LRU alone, i.e. recovers at least one third of the LRU–Belady gap
  measured on the same sequences.
- **H9d (cost).** Prefetching adds transfers: total experts moved per token (demand misses + prefetched
  experts not already cached) stays **≤ 1.5 ×** that of LRU alone.
- **Control.** `random` scores 12.5 % ± 1 point recall@8; otherwise the evaluation is buggy.

Reported without a hypothesis: recall@16 (top-16 candidates), and `cross` recall when predicting layer
*l+2* and *l+4* from layer *l*.

## Scope, stated in advance

- **No timing is measured.** A prediction one layer ahead leaves about 0.39 ms (6.2 ms per token ÷ 16
  layers) to load 8 experts = 28 MB, i.e. 73 GB/s, far above an SSD (a few GB/s). On this machine a
  one-layer-ahead prefetch can only hide part of a miss; the horizon results (*l+2*, *l+4*) say whether
  predicting further ahead is possible.
- Predictors here use **routing decisions only**. Predictors that apply layer *l+1*'s router to the
  hidden state of layer *l* need hidden states, which the traces do not contain; they are out of scope.
- Teacher-forced traces; the generated traces (2 sequences per domain) are too short for a held-out
  split.
