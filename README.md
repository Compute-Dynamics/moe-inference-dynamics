# MoE Inference Dynamics

**Experiments on how a Mixture-of-Experts model runs on Apple Silicon.** OLMoE-1B-7B serves as a
small, fully open stand-in for very large MoE models, to measure what limits inference speed, which
experts work, and how often they are reused.

[![Python](https://img.shields.io/badge/python-3.13-green)](https://www.python.org/)
[![MLX](https://img.shields.io/badge/mlx-0.33.0-green)](https://github.com/ml-explore/mlx)
[![mlx-lm](https://img.shields.io/badge/mlx--lm-0.32.2-green)](https://github.com/ml-explore/mlx-lm)
[![Model: OLMoE-1B-7B 4-bit](https://img.shields.io/badge/model-OLMoE--1B--7B%204--bit-blue)](https://huggingface.co/mlx-community/OLMoE-1B-7B-0125-4bit)
![Hardware: Apple M3 Pro](https://img.shields.io/badge/hardware-Apple%20M3%20Pro-lightgrey)

**[Follow one token](#follow-one-token)** · **[Read the result](#read-the-result)** · **[Run your first experiment](#run-your-first-experiment)** · **[Research plan](#research-plan)**

## Follow one token

OLMoE has 16 layers. Each layer holds 64 small feed-forward networks called **experts**. Here is what
happens to one token during generation.

1. **Route.** In each layer, the **router** scores the 64 experts for this token and keeps the 8 best
   (top-8). The other 56 do no work. The router is `OlmoeSparseMoeBlock.__call__` in
   `mlx_lm/models/olmoe.py` (mlx-lm 0.32.2, installed under `.venv/`).
2. **Read the selected experts.** Each expert weighs **3.54 MB** in 4-bit. Generating one token reads
   8 experts × 16 layers = 453 MB, plus 210 MB of attention and output weights, plus 131 KB per token of
   context. [Measured bytes](results/weight_bytes_olmoe.json)
3. **Combine.** The 8 expert outputs are summed, each weighted by its router probability, and the
   token moves to the next layer.

Because almost nothing is computed per byte read, **decode speed is set by memory bandwidth**: 663 MB
per token at the measured 136 GB/s gives a ceiling of about 200 tokens/s.
[Roofline](docs/roofline.md) · [What the MLX kernels read](docs/kernel_reading.md)

## Read the result

At batch 1 and 128 tokens of context, OLMoE generates **160.5 tokens/s**, 92 % of the bandwidth model.
Reading the prompt plateaus at **1,880 tokens/s**. [Runtime Baseline report](experiments/level-1-characterization/runtime-baseline/report.md)

Routing is far from uniform. In layer 8, one expert is selected for **98 %** of French tokens, against
12.5 % for uniform routing. From one token to the next, **37–47 %** of experts are reused. A cache
holding 16 of the 64 experts per layer would serve **53–67 %** of expert reads.
[Expert Activation](experiments/level-1-characterization/expert-activation/report.md) ·
[Expert Temporal Locality](experiments/level-1-characterization/expert-temporal-locality/report.md)

All runs used an Apple M3 Pro (18 GB) **on battery power**, one request at a time, MLX in-process. The
results describe that setup and the six text domains of the corpus.

## Run your first experiment

On an Apple Silicon Mac with `uv` installed, from the repository root. The first run downloads the model
(about 3.9 GB).

```bash
uv sync
uv run python -m scripts.model_loading --runs 5
uv run python -m scripts.runtime_baseline
uv run python -m scripts.figures_runtime_baseline
```

`runtime_baseline` writes every run and every per-token gap to `results/runtime_baseline/olmoe.json`.
Look for `summary["decode|128|async"]`: median, lower and upper bound of the 95 % CI, in tokens/s.

| Step | Script | Output |
| --- | --- | --- |
| Measure the machine | `weight_bytes`, `bandwidth`, `flops`, `roofline` | `results/*.json` |
| Build the corpus | `prepare_data` | `data/corpus.npz`, `results/corpus_manifest.json` |
| Check the instrumentation | `proto_hooks` | `results/proto/hooks.json` |
| Record routing | `capture_routing` | `data/routing/*.parquet` (not versioned) |
| Analyze routing | `analyze_routing` | `results/expert_*`, figures in `experiments/` |

Run every script as `uv run python -m scripts.<name>`, on AC power with Low Power Mode off.

## Research plan

The first level characterizes inference on one machine. The predictions for every experiment were
committed before the first measurement. [Pre-registration](docs/preregistration.md) (in French) ·
[EXP-009 pre-registration](docs/preregistration_exp009.md) ·
[EXP-010 pre-registration](docs/preregistration_exp010.md) ·
[Level 1 summary](experiments/level-1-characterization/README.md)

| Level | Experiment | Question |
| --- | --- | --- |
| 1. Characterization | [Model Loading](experiments/level-1-characterization/model-loading/report.md) | How long does loading take, and how much memory does the model hold? |
| 1. Characterization | [Runtime Baseline](experiments/level-1-characterization/runtime-baseline/report.md) | Is decode memory-bound, and does a byte count explain its speed? |
| 1. Characterization | [Expert Activation](experiments/level-1-characterization/expert-activation/report.md) | Which experts work, by kind of text? |
| 1. Characterization | [Expert Load Imbalance](experiments/level-1-characterization/expert-load-imbalance/report.md) | How evenly do experts share the load? |
| 1. Characterization | [Expert Temporal Locality](experiments/level-1-characterization/expert-temporal-locality/report.md) | How often do tokens reuse their experts, and what would a cache capture? |
| 1. Characterization | [Next-Layer Prediction](experiments/level-1-characterization/next-layer-prediction/report.md) | Can the next layer's experts be guessed in time to prefetch them? |
| 1. Characterization | [Slow Link](experiments/level-1-characterization/slow-link/report.md) | For which ratio of transfer to compute time do routing regularities shorten a token? (simulation) |
| 1. Characterization | Routing Overhead | How much of a decode step does routing cost? (not run yet) |
| 1. Characterization | Computational Sparsity | What does activating 8 of 64 experts save? (not run yet) |
| 1. Characterization | Batch Scaling | Does batching help an MoE in MLX below 32 requests? (not run yet) |
| 1. Characterization | Workload Interference | How much do concurrent loads slow decode? (not run yet) |

The experiment reports contain the detailed results and figures. The experiment scripts live in
[scripts/](scripts/), and the shared instrumentation in [moedyn/](moedyn/).

## Repository layout

```
moedyn/        shared instrumentation: routing patch, timing, system monitor, statistics, SSD expert cache, figure style
scripts/       one module per measurement or experiment, run as `uv run python -m scripts.<name>`
experiments/   one folder per experiment: README.md (protocol), report.md (results), figures/ (SVG + PNG)
results/       raw measurements as JSON, one folder per experiment; machine and roofline inputs at the top
docs/          roofline, kernel reading, pre-registration (French original + English translation)
data/          corpus and routing captures (Parquet); not versioned, rebuilt by prepare_data and capture_routing
models/        local copy of OLMo-2-1B for the dense comparison; not versioned
```

The [pre-registration](docs/preregistration.md) is frozen at commit `1e4dfed`; an
[English translation](docs/preregistration.en.md) sits next to it and defers to the original.

## Commit convention

Messages follow `type(scope): summary`, in the imperative, with the reason in the body.

| Type | Used for | Example scope |
| --- | --- | --- |
| `exp` | one experiment: its script, results, protocol, report and figures | `model-loading`, `routing` |
| `feat` | shared code used by several experiments | `figures` |
| `refactor` | renames or moves with no change in behavior | `scripts` |
| `docs` | documentation outside a single experiment | `preregistration` |

Experiments are committed one per commit when their files stand alone. Expert Activation, Expert Load
Imbalance and Expert Temporal Locality share one commit because each report links to the other two.

## Where a result comes from

To find the commit that added a result, and its name at that time, use:

```bash
git log --follow --name-status --format='%h %ad %s' --date=short -- results/runtime_baseline/olmoe.json
```

The JSON files in `results/` were **produced by script versions older than the current file names**.
Scripts and result folders were renamed in `79f14a7` (for example `exp001_baseline.py` became
`runtime_baseline.py` and `results/exp001/` became `results/runtime_baseline/`); `git log --follow`
shows both names.

| Result | Added in | Produced by |
| --- | --- | --- |
| `results/weight_bytes_*.json`, `bandwidth.json`, `flops.json`, `roofline.json` | `1e4dfed` | the scripts of the same name in that commit |
| `results/runtime_baseline/olmoe.json` | `3fccba6` (as `results/exp001/`) | `scripts/exp001_baseline.py` at `3fccba6`; `79f14a7` renames it and changes only its output folder |
| `results/expert_activation/`, `expert_load_imbalance/`, `expert_temporal_locality/` | `3fccba6` (as `results/exp002..004/`) | `scripts/analyze_routing.py` at `3fccba6`; rerunning the current version on the same capture gives byte-identical JSON |
| `results/capture/`, `results/proto/`, `corpus_manifest.json` | `3fccba6` | `capture_routing`, `proto_hooks`, `prepare_data` at that commit |
| `results/model_loading/results.json` | `14c47cd` | `scripts/model_loading.py` in the same commit |
| `results/next_layer_prediction/results.json` | the commit that adds `scripts/next_layer_prediction.py` | that script, run on the routing capture of `3fccba6`; pre-registered in `e76cbbc` |
| `results/slow_link/results.json`, `results/capture/gate_prediction.json` | the commit that adds `scripts/slow_link.py` | `capture_gate_prediction` (new forward pass, checked against the capture of `3fccba6`) then `slow_link`; pre-registered in `b182f90` |

Figures are not results: they are redrawn from these JSON files, and the commit that holds a figure
says nothing about when its data was measured.
