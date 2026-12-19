# Expert Temporal Locality — Protocol

> Level 1 · Characterization

## Question

How often does a token reuse the experts selected by the tokens just before it, and how much of the
expert traffic would a cache of a given size capture?

## Protocol

| Variable | Setting |
|---|---|
| Traces | Reference text: 16 sequences × 512 tokens per domain. Generated text: 8 × 256 sampled tokens per domain |
| Cache | Per layer and per sequence, capacity 8, 12, 16, 24, 32, 48 experts, empty at sequence start |
| Policies | LRU, LFU (per-sequence counts, recency tie-break), Belady (oracle), static (top-C experts of the whole corpus) |
| Real cache (H4c) | Experts in a file on the SSD read with `F_NOCACHE`, LRU slots in unified memory, decode batch 1, teacher-forced replay of 2 sequences × 192 tokens, capacities 8–64 |

## Metrics

| Metric | Definition |
|---|---|
| **Overlap** | \|experts at t ∩ experts at t−1\| / 8, same layer |
| **Reuse distance** | Tokens since the same expert was last selected in that layer |
| **Hit rate** | Selections already resident / all selections, cold misses included |
| **Time model (H4c)** | `t_token = t_base + misses_per_token × t_miss`, with `t_miss` from a cold-read microbenchmark |

## Reproduce

```bash
uv run python -m scripts.analyze_routing      # simulation
uv run python -m scripts.expert_cache_ssd     # real cache, writes 3.6 GB to data/experts.bin
```

## Contents

| Path | Content |
|---|---|
| `results/expert_temporal_locality/simulation.json` | Hit-rate curves, overlap, reuse distance |
| `results/expert_temporal_locality/real_cache.json` | Real cache runs (after H4c) |
| `figures/` | Figures (generated) |
| [`report.md`](report.md) | Analysis of the results |
