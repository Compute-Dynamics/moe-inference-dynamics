# Expert Load Imbalance — Protocol

> Level 1 · Characterization

## Question

How evenly do the 64 experts of each layer share the tokens, per kind of text, and is the load more
concentrated over short stretches of text than over the whole corpus?

## Protocol

Same routing traces as [Expert Activation](../expert-activation/README.md) (teacher-forced prefill,
6 domains × 64 × 512 tokens). The **load** of an expert is the number of tokens selecting it in a layer.

## Metrics

| Metric | Definition |
|---|---|
| **Max / mean** | Load of the busiest expert / mean load (bounded by 8 with top-8) |
| **Normalized entropy** | Shannon entropy of the load distribution / ln 64 |
| **Gini** | Gini coefficient of the 64 loads |
| **CV** | Standard deviation / mean of the 64 loads |
| **Window Gini** | Gini of the load over 64 consecutive tokens, median over windows and layers |
| **Shuffled control** | Same, after shuffling the token order within the domain (added after pre-registration) |

## Reproduce

```bash
uv run python -m scripts.analyze_routing
```

## Contents

| Path | Content |
|---|---|
| `results/expert_load_imbalance/results.json` | All metrics per domain and layer |
| `figures/` | Figures (generated) |
| [`report.md`](report.md) | Analysis of the results |
