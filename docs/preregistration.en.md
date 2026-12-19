# Pre-registration of experiments EXP-001 to EXP-008 (English translation)

> **This is a translation.** The reference version is [`preregistration.md`](preregistration.md), in French,
> committed in `1e4dfed` before any experiment was run. This file was written afterwards. It translates
> that text line by line, without changing any prediction, threshold or rule. If the two versions differ,
> the French one governs. Check that the original is unchanged with
> `git diff 1e4dfed -- docs/preregistration.md`, which should print nothing.
>
> The experiment IDs map to the folder names used in the rest of the repository:
>
> | ID | Experiment |
> |---|---|
> | EXP-001 | [Runtime Baseline](../experiments/level-1-characterization/runtime-baseline/) |
> | EXP-002 | [Expert Activation](../experiments/level-1-characterization/expert-activation/) |
> | EXP-003 | [Expert Load Imbalance](../experiments/level-1-characterization/expert-load-imbalance/) |
> | EXP-004 | [Expert Temporal Locality](../experiments/level-1-characterization/expert-temporal-locality/) |
> | EXP-005 | Routing Overhead (not run yet) |
> | EXP-006 | Computational Sparsity (not run yet) |
> | EXP-007 | Batch Scaling (not run yet) |
> | EXP-008 | Workload Interference (not run yet) |

Written **before** any experiment measurement (only the roofline microbenchmarks had been run).
Any later change to this file goes through a separate commit, with its justification.
The predicted numbers come from `docs/roofline.md` and `docs/kernel_reading.md`.

Model: `mlx-community/OLMoE-1B-7B-0125-4bit`. The OLMoE paper analyzes version **0924**: expert IDs are not comparable, only trends are.
Machine: M3 Pro (6P+6E, 18-core GPU), 18 GB, mlx 0.33.0, mlx-lm 0.32.2.

## Common rules

- Warm-up: 2 unmeasured runs per condition. Condition order **interleaved and randomized** (seed fixed and recorded). **≥ 5 repetitions**.
- Main statistic: median, 95 % CI by bootstrap (10,000 resamples).
- Prefill and decode **always separated**. Each decoded token is timestamped after `mx.eval`.
- System context recorded on every run: power source (mains or battery), `pmset -g therm`, GPU utilization (`ioreg`). `powermetrics` (GPU frequency, power) only if `sudo -n` is available.
- Instrumentation: perplexity must be identical with and without hooks (relative |Δ| < 1e-4); its overhead is measured and reported.
- Accounting check: sum of activations = tokens × 8 × 16, on every capture.
- Domains (**provisional** choice, to be validated by the user): `code`, `arxiv`, `math`, `wiki_en`, `c4` (generic web), `wiki_fr`. Data is stored per domain; any weighting is done afterwards.

---

## EXP-001 — Baseline

- **H1a.** Decode at batch 1 is limited by memory bandwidth. **Predicted**: 110 to 175 tok/s at a context of 128 (qmv model: 174); central point ≈ 140 tok/s. **Refuted if** > 200 tok/s (above the physical ceiling, hence a measurement bug) or < 87 tok/s (< 50 % of the model: another factor, dispatch or CPU, dominates).
- **H1b.** The cost of context comes from reading the KV cache. **Predicted**: slope ≈ 1.0 µs per context token (0.131 MB / 136 GB/s). **Refuted if** the slope exceeds 3 µs.
- **H1c.** Prefill becomes compute-bound beyond about 60 tokens. **Predicted**: throughput grows up to L ≈ 64-128 then plateaus between 800 and 2,100 tok/s. **Refuted if** > 2,100 tok/s, or if throughput still grows by more than 30 % between L=512 and L=2048.

## EXP-002 — Expert activation

- **H2a (replication of paper §5.3).** Specialized domains concentrate expert usage more than generic web text. **Predicted**: the maximum specialization per layer (fraction of the domain's tokens routed to the most used expert) is higher for `code` and `arxiv` than for `c4` in ≥ 12 layers out of 16. **Refuted if** < 9 layers.
- **H2b.** At least one (expert, layer) pair exceeds 50 % specialization (4 × the uniform 12.5 %) for `code` or `arxiv`.
- **H2c (control).** For the same tokens, routing in prefill and in decode coincides: overlap of the top-8 sets ≥ 99 %.
- **H2d (replication of §5.2).** Co-activation is low. **Predicted**: median pair co-activation ≈ uniform (7/63 ≈ 11 %), and fewer than 1 % of pairs above 50 %.
- **H2e (replication of §5.4).** Vocabulary specialization (k=1, input token) increases with depth: Spearman's ρ(layer, specialization) > 0.5.

## EXP-003 — Load imbalance

- **H3a.** On `c4`, the training load-balancing loss holds: max/mean ratio ≤ 2.0 in ≥ 14 layers out of 16, mean normalized entropy ≥ 0.95.
- **H3b.** On specialized domains (`code`, `math`, `arxiv`), imbalance is stronger: max/mean ratio ≥ 3 in at least 4 layers for at least one domain.
- **H3c.** Imbalance **at the scale of a window** (64 consecutive tokens) is much stronger than over the whole corpus: median Gini per window ≥ 2 × the corpus Gini. This is what matters for a cache.

## EXP-004 — Temporal locality (key deliverable for 422B)

- **H4a.** Consecutive tokens reuse their experts beyond chance. **Predicted**: |S_t ∩ S_{t−1}| / 8 between 25 % and 50 % (chance: 12.5 %). **Refuted if** ≤ 15 %.
- **H4b.** Hit-rate curves per layer, as a function of capacity C (in experts per layer): at C=16 (25 %), LRU ≥ 40 %; at C=32, LRU ≥ 65 %. Belady beats LRU by at least 10 points at C=16. LFU (cumulative frequencies) ≥ LRU at small capacities on single-domain streams.
- **H4c (simulator validation).** A real cache (experts on SSD read without the page cache via `F_NOCACHE`, slots in unified memory) reproduces **exactly** the simulated hit rate on the same trace (deterministic replay), with logits identical to the reference model. The time model `t_token = t_base + misses × t_miss` (t_miss measured by an SSD read microbenchmark) predicts the measured time within ±20 %.

## EXP-005 — Routing cost

- **H5a.** The router (gate matmul, softmax, argpartition, take) costs < 3 % of the time of a decode step at batch 1. **Refuted if** > 10 %.
- **H5b.** Dispatch (sort, gather, scatter, weighting) costs < 10 % at batch 1 (no sort: T < 8) and grows from T ≥ 8.
- **H5c.** With forced top-1, step time drops towards the "shared" floor: **predicted** ≈ 2.1 ms + overhead ≈ 3 to 4 ms (versus ≈ 7 ms with top-8). Random routing at batch 1 costs the same time as learned routing (±5 %), because the number of experts read is identical.

## EXP-006 — Computational sparsity

- **H6a.** With all 64 experts active (dense variant), expert reads are 8 × larger. **Predicted**: ≈ 34 ms per token (≈ 29 tok/s). Sparsity therefore speeds up decode by a factor of 4.5 to 6.
- **H6b.** Compared with the dense OLMo-2-1B (≈ 800 MB read per token, versus 663 MB for OLMoE), the OLMoE / OLMo-2 decode throughput ratio lies between 0.9 and 1.25 (byte ratio: 1.2; MoE overhead reduces the advantage).
- **H6c.** The sparsity gain **disappears** with batching, because MLX does not deduplicate below 32 tokens: OLMoE throughput gains ≤ 1.6 × from B=1 to B=16, while OLMo-2 gains ≥ 4 ×.

## EXP-007 — Batching

- **H7a.** For T < 32, step time follows the "pairs" model (linear in 8T) rather than the "union" model. **Predicted**: tok/s at B=16 within ±30 % of the pairs model (233 tok/s), and below 60 % of the union model (496 tok/s). Slope break at B=32: tok/s(B=32) ≥ 1.5 × tok/s(B=16).
- **H7b.** The actual union of experts touched is lower than the uniform prediction for a single-domain batch (specialization), and close to it for a mixed batch.

## EXP-008 — Interference

- **H8a.** A concurrent GPU load (another MLX process running continuous matmuls) reduces decode throughput by 40 to 60 % (GPU time sharing).
- **H8b.** A CPU bandwidth "hog" (streaming NumPy copies on 6 threads) reduces decode throughput by at least 15 % (shared DRAM). **Refuted if** < 5 %.
- **H8c.** A pure CPU compute load (integer loops without memory traffic, 6 threads) reduces throughput by < 10 % (only Python dispatch is affected).
