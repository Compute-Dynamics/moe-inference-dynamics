# Model Loading: Time and Memory to Get OLMoE Ready

**Loading OLMoE-1B-7B-4bit takes about 1.2 seconds and holds 3.89 GB of MLX memory. Reading the weights takes three quarters of that time. Whether they came from the SSD or the OS file cache is unknown.**

Compute Dynamics · December 19, 2026 · OLMoE-1B-7B-0125-4bit · MLX 0.33.0 · MLX-LM 0.32.2

## Benchmark setup

Each load runs in a fresh Python process, so nothing carries over inside MLX. The model path is resolved
locally with the Hugging Face Hub offline, so no network check is timed. The clock is split into three
phases: building the model and mapping the weight files (`load_model(lazy=True)`), reading the weights
(`mx.eval(model.parameters())`), and loading the tokenizer. Five loads ran back to back on battery power
(99 %), Low Power Mode off. The OS file cache could not be emptied: `sudo purge` needs a password.

[Protocol and reproduction](README.md) · [Measurements](../../../results/model_loading/results.json)

## Reading the weights dominates

| Phase | Median | Min | Max |
| --- | ---: | ---: | ---: |
| Build model, map weight files | 0.012 s | 0.011 s | 0.015 s |
| Read weights (3.89 GB) | **0.92 s** | 0.89 s | 1.11 s |
| Load tokenizer | 0.20 s | 0.14 s | 0.38 s |
| **Total** | **1.22 s** | 1.04 s | 1.50 s |

Building the model only creates the modules and points them at the files. The 3.89 GB are copied when
the parameters are evaluated, at **4.2 GB/s** (median, range 3.5–4.4).

## MLX memory equals the weight size

Active MLX memory after loading is **3.89 GB** in every run, equal to the peak during loading and to the
weight size measured from the checkpoint. Loading allocates nothing beyond the weights.

The resident memory of the process as reported by the OS ranges from **0.48 to 1.33 GB**, below the
weight size and unstable across runs. It does not appear to count the memory MLX allocates for the GPU;
this is an interpretation, not verified. Use the MLX figure to size the model.

## Cold or warm is not known

Back-to-back loads should find the weights in the OS file cache, yet the read rate stays near 4 GB/s and
does not jump to RAM speed. Two explanations remain, not separated here: the copy into MLX buffers limits
the rate, or the weights are re-read from the SSD. The read rate alone cannot tell; an earlier version of
the script that classified runs by read rate was removed for that reason.

The limits of this result are five consecutive loads in one session, battery power, no file-cache purge,
and one model. On a machine with 18 GB of unified memory, the 3.89 GB of weights are taken from the memory
available to every other process.

## Next step

Run `--purge` with passwordless `sudo` to compare a true cold load (file cache emptied) with a warm one.
If cold loads are much slower, the SSD is the limit; if not, the copy into MLX is.
