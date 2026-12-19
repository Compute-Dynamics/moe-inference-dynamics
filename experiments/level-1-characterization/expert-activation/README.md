# Expert Activation — Protocol

> Level 1 · Characterization

## Question

Which experts does OLMoE select for different kinds of text, and do the routing properties reported in
the OLMoE paper (Muennighoff et al., 2024, §5) hold for the 0125 checkpoint run in MLX?

## Protocol

| Variable | Setting |
|---|---|
| Model | `mlx-community/OLMoE-1B-7B-0125-4bit` |
| Corpus | 6 domains × 64 sequences × 512 tokens, built by `scripts/prepare_data.py` (seed 1234, documents capped at 512 tokens) |
| Domains | `code`, `arxiv`, `math`, `wiki_en`, `c4`, `wiki_fr` (provisional choice) |
| Capture | The MoE block's `__call__` is replaced by an identical copy that records router logits and top-8 indices |
| Passes | Teacher-forced prefill of all sequences; token-by-token decode of 2 sequences per domain; 8 × 256 sampled tokens per domain (temperature 0.8, seed 7) |
| Checks | Perplexity identical with and without capture; selections = tokens × 8 × 16 |

## Metrics

| Metric | Definition |
|---|---|
| **Domain specialization** (expert, domain) | Share of the domain's tokens whose top-8 includes the expert. Uniform: 12.5 % |
| **Max specialization** (layer, domain) | Domain specialization of the most-used expert in the layer |
| **Prefill/decode agreement** | Mean of \|top-8 prefill ∩ top-8 decode\| / 8 over the same tokens |
| **Co-activation** (i, j) | Tokens selecting both i and j / tokens selecting i. Independent: 7/63 ≈ 11 % |
| **Vocabulary specialization** (layer) | For token IDs seen ≥ 8 times, share of occurrences sent to their most frequent top-1 expert, averaged over token IDs |

## Reproduce

```bash
uv run python -m scripts.prepare_data
uv run python -m scripts.proto_hooks
uv run python -m scripts.capture_routing
uv run python -m scripts.analyze_routing
```

## Contents

| Path | Content |
|---|---|
| `data/routing/teacher.parquet`, `generated.parquet` | Raw routing (not versioned, 415 MB) |
| `results/capture/summary.json` | Accounting and prefill/decode agreement |
| `results/expert_activation/results.json` | All metrics |
| `figures/` | Figures (generated) |
| [`report.md`](report.md) | Analysis of the results |
