# Slow Link — Protocol

> Level 1 · Characterization

## Question

On a slow storage link, for which values of **r = time to transfer one expert ÷ compute time of one
layer** do routing regularities reduce the time per token, at a fixed memory budget and with outputs
identical to the reference? Parts B–E (simulation) are done; parts A (link microbenchmark), F (real
cache and real prefetch) and G (second model) wait for AC power or a later pre-registration.

## Protocol

| Variable | Setting |
|---|---|
| Traces | Teacher-forced routing, 6 domains × 64 sequences × 512 tokens, 16 layers ([capture](../expert-activation/report.md#setup)) |
| Split | Every tuned parameter chosen on sequences 0–31, results on sequences 32–63 |
| Predictors | `cross` and `combo` from [Next-Layer Prediction](../next-layer-prediction/report.md); `gate`: router of layer *l+h* applied to layer *l*'s residual stream after attention (Mixtral-offloading scheme), captured by `scripts.capture_gate_prediction` |
| Policies | LRU, LFU, `aware` (moving average of selections + per-layer popularity prior), Belady; 16 experts per layer, cold start |
| Layer budget | 256 slots: 16 per layer, or split by the LRU miss-ratio curves of the fit split |
| Time model | Event simulation: one link per sequence served in issue order, a layer starts once its experts have arrived; *r* from 0.01 to 10; prefetch *n* ∈ {2, 4, 8} experts, *h* ∈ {1, 2} layers ahead |

Pre-registered in [`docs/preregistration_exp010.md`](../../../docs/preregistration_exp010.md), committed
before the capture and analysis scripts were written.

## Metrics

| Metric | Definition |
|---|---|
| **Recall@k** | Share of the 8 experts a layer selects that are among the predictor's top *k* |
| **Hit rate** | Selections already resident when the layer runs / all selections, cold misses included |
| **Slowdown** | Simulated time per token ÷ time with every expert in fast memory (16 layer compute times) |
| **Break-even *r\**** | Largest *r* at which prefetching still lowers the slowdown |

## Reproduce

```bash
uv run python -m scripts.capture_gate_prediction   # ~2 min, writes data/routing/gate_pred.npz
uv run python -m scripts.slow_link                 # ~12 min
uv run python -m scripts.ssd_link                  # part A, AC power only: results/slow_link/link.json
```

## Contents

| Path | Content |
|---|---|
| `results/capture/gate_prediction.json` | Capture check: captured routing vs the reference traces |
| `results/slow_link/results.json` | Recall, policies, layer budget, slowdown per *r* and configuration, budget curve |
| `figures/` | Figures (generated) |
| [`report.md`](report.md) | Analysis of the results |
