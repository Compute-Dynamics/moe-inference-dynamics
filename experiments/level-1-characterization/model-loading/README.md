# Model Loading — Protocol

> Level 1 · Characterization

## Question

How long does it take to load OLMoE-1B-7B-4bit until it can answer, which phase takes the time, and how
much memory does the loaded model hold?

## Protocol

| Variable | Setting |
|---|---|
| Model | `mlx-community/OLMoE-1B-7B-0125-4bit`, resolved to its local path, `HF_HUB_OFFLINE=1` |
| Isolation | One fresh Python process per load |
| Repetitions | 5 loads, back to back |
| File cache | Not emptied by default; `--purge` runs `sudo -n purge` before each load if passwordless `sudo` is available |

## Metrics

| Metric | Definition |
|---|---|
| **Build** | `load_model(path, lazy=True)`: config, modules, weight files mapped, no weight bytes copied |
| **Weights** | `mx.eval(model.parameters())`: the weights are read into memory |
| **Tokenizer** | `load_tokenizer(path)` |
| **Read rate** | Weight file size / weights time |
| **MLX active / peak** | `mx.get_active_memory()`, `mx.get_peak_memory()` after loading |
| **Process RSS** | `ps -o rss` of the loading process |

## Reproduce

```bash
uv run python -m scripts.model_loading --runs 5
uv run python -m scripts.model_loading --runs 5 --purge    # cold loads, needs passwordless sudo
```

## Contents

| Path | Content |
|---|---|
| `results/model_loading/results.json` | Every load and the summary |
| [`report.md`](report.md) | Analysis of the results |
