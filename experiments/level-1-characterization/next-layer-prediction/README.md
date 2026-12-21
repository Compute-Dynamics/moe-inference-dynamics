# Next-Layer Prediction — Protocol

> Level 1 · Characterization

## Question

Once layer *l* has routed a token, how well can the experts that layer *l+1* will select be guessed,
early enough to start loading them? And how much would loading them in advance add to a cache?

## Protocol

| Variable | Setting |
|---|---|
| Traces | Reference text, 6 domains × 64 sequences × 512 tokens, the capture used by [Expert Temporal Locality](../expert-temporal-locality/report.md) |
| Split | Predictors fitted on sequences 0–31 of every domain, evaluated on sequences 32–63 |
| Predicted layers | 1–15 (layer 0 has no previous layer) |
| Predictors | `random` (control); `temporal`: experts of the previous token in the same layer; `cross`: experts of the same token in the previous layer, through a transition table P(*f* at *l+1* \| *e* at *l*) fitted on the fit split; `combo`: `cross` + *w* · `temporal`, *w* chosen on the fit split |
| Cache | Per layer and per sequence, 16 experts, empty at sequence start, LRU eviction. With prefetch, the 8 `combo` experts are inserted as most recent before the layer runs |

Pre-registered in [`docs/preregistration_exp009.md`](../../../docs/preregistration_exp009.md), committed
before the analysis was written.

## Metrics

| Metric | Definition |
|---|---|
| **Recall@k** | Share of the 8 experts the layer actually selects that are among the predictor's top *k* |
| **Hit rate** | Selections already resident when the layer runs / all selections, cold misses included |
| **Transfers per token and layer** | Experts loaded on demand (misses) plus experts prefetched that were not already resident |

## Reproduce

```bash
uv run python -m scripts.next_layer_prediction   # needs data/routing/teacher.parquet (scripts.capture_routing)
```

## Contents

| Path | Content |
|---|---|
| `results/next_layer_prediction/results.json` | Recall per predictor, domain and layer; cache results |
| `figures/` | Figures (generated) |
| [`report.md`](report.md) | Analysis of the results |
