# Pre-registration of EXP-010 — When Do Routing Regularities Pay Off on a Slow Link?

Written **before** any of the statistics below was computed, and before the capture and analysis scripts
exist. Committed alone. It extends [`preregistration.md`](preregistration.md) (`1e4dfed`) and
[`preregistration_exp009.md`](preregistration_exp009.md); both stay unchanged and their common rules apply.

## Question

On a slow storage link, for which values of the ratio

> **r = time to transfer one expert ÷ compute time of one layer**

do routing regularities (temporal reuse, cross-layer predictability) reduce the **real time per token**,
at a fixed memory budget and with outputs identical to the reference model?

Expressing results as a function of *r* makes them portable: a Mac reading experts from its SSD and an
H100 reading them from host memory over PCIe differ mainly by their value of *r*.

**Already known, therefore not predicted** (EXP-004, EXP-009, simulation on teacher-forced traces):
consecutive tokens share 37–47 % of their experts; LRU with 16 experts per layer serves 53–67 % of reads
and Belady 11–16 points more; a transition table guesses 55.6 % of the next layer's experts (recall@8)
and prefetching them lifts the LRU hit rate from 59.5 % to 69.7 % for 1.36× the transfers.

## Data, split and fixed constants

- Routing traces `data/routing/teacher.parquet`: 6 domains × 64 sequences × 512 tokens, 16 layers.
  **Fit** on sequences 0–31, **evaluate** on 32–63, as in EXP-009. Every tuned parameter (weights,
  decay, allocation, prefetch size) is picked on the fit split only.
- Expert block: 3,538,944 B. Layer compute time *c* = 6.23 ms / 16 = 0.39 ms (160.5 tokens/s,
  Runtime Baseline). Simulated results are reported against *r*, so *c* only matters for placing a
  machine on the curve.

## Part A — the link (needs AC power; not run yet)

Microbenchmark of `pread` with `F_NOCACHE` on a 3.6 GB expert file, random offsets, read sizes of 1, 2,
4 and 8 expert blocks, 1, 2, 4 and 8 concurrent readers, ≥ 200 reads per cell, page cache bypassed.

- **H10a.** One block read alone reaches **2–7 GB/s**. Four concurrent readers deliver **≥ 1.5×** the
  single-reader throughput. The resulting *r* on this Mac lies in **[1, 5]**.

## Part B — predictors (simulation, no timing)

New predictor `gate`: apply the router of layer *l+h* (its `post_attention_layernorm` then `gate`) to the
residual stream of layer *l* after attention, before its MoE runs. This is the speculative-loading
scheme of Mixtral-offloading (Eliseev & Mazur, 2023) transposed to OLMoE. It needs no fitting. Captured
by a teacher-forced forward pass; the captured true top-8 must equal the existing traces exactly, else
the capture is misaligned and discarded.

- **H10b.** `gate` recall@8 at *h* = 1 ≥ `cross` (transition table, EXP-009) **+ 10 points**, mean of
  layers 1–15 and domains on the evaluation split. **Refuted** if the margin is below 3 points.
  Reported without a hypothesis: *h* = 2, and recall@16.

## Part C — eviction policies (simulation, no timing)

Per sequence and layer, cold start, 16 experts per layer, demand loading. Policies: LRU, LFU
(EXP-004), `aware` = exponential moving average of selections plus a per-layer popularity prior from
the fit split (decay and prior weight picked on the fit split), Belady (oracle).

- **H10c.** The better of LFU and `aware` ≥ LRU **+ 3 points** of hit rate. **Sanity:** no policy
  exceeds Belady.

## Part D — memory budget across layers (simulation, no timing)

Total budget fixed at 256 expert slots (16 per layer on average). `uniform` = 16 per layer. `mrc` =
greedy allocation by marginal hits on each layer's LRU miss-ratio curve, measured on the fit split,
minimum 8 per layer.

- **H10d.** `mrc` ≥ `uniform` **+ 2 points** of LRU hit rate on the evaluation split.

## Part E — time per token as a function of *r* (simulation)

Event simulation per sequence: one link served in issue order (FIFO), layers run in order, a layer
starts when its experts have arrived. Demand misses of layer *l* are issued when *l* starts. Prefetches
for layer *l+h* are issued right after, ranked by predictor confidence; the *n* best that are not
resident are transferred and inserted into the cache as most recent. Without prefetch the model reduces
to `t_layer = c + misses × r·c`. Reported: slowdown = time per token ÷ (16 *c*), for
r ∈ {0.03, 0.1, 0.3, 1, 3, 10}, *n* ∈ {2, 4, 8}, *h* ∈ {1, 2}. Lower bound: max(16, Belady misses ×
r) × *c*.

- **H10e.** With *n* = 8 and the best predictor, prefetching lowers the slowdown below some
  break-even *r\** and raises it above. Predicted **0.5 ≤ r\* ≤ 2** (a back-of-envelope estimate from
  EXP-009 transfer counts gives about 0.9). Smaller *n* moves *r\** up.
- **H10f (replaces H5).** Curve of slowdown against total budget (128 to 1024 slots) for the best
  configuration. Predicted: at 256 slots (25 % of experts) and r ≥ 1, the slowdown stays **> 3×**
  whatever the policy and prefetch.

## Part F — real system (needs AC power; not run yet)

- **H4c** keeps its original wording (`preregistration.md`): real hit rate equal to the simulator on the
  same trace, outputs equal to the reference, time model within ±20 %.
- **H10g (= H6).** With a background reader thread, measured time per token with prefetch < without,
  at the same budget, on this Mac. Predicted **refuted for n = 8** if H10a places the Mac at r > r\*;
  the decision rule is the measured time, not the hit rate.

## Part G — second model (later, separate pre-registration)

Parts A and B–E repeated on a second MoE that fits in 18 GB, to separate OLMoE-specific findings from
general ones. The model is chosen before any of its traces is captured.

## Scope

Teacher-forced traces only; batch 1; the event simulation ignores attention/MoE overlap inside a layer
and request cancellation. Parts B–E run now on battery because they measure no time; A, F and G wait.
