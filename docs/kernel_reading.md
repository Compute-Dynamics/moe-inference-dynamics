# What the MLX MoE Kernel Actually Reads From Memory

Versions: mlx 0.33.0, mlx-lm 0.32.2. Sources read: `mlx_lm/models/olmoe.py`, `mlx_lm/models/switch_layers.py`
(installed under `.venv/`), and `mlx/backend/metal/quantized.cpp` at tag `v0.33.0`
(`GatherQMM::eval_gpu`, line 2711 onward).

**Status: code reading, not measurement.** The dispatch conditions below are read directly from the
source. What each kernel reads from memory is inferred from the kernel names and a source comment; the
Metal kernels themselves were not read.

## Execution path of one MoE layer

`OlmoeSparseMoeBlock.__call__`:
1. `router_logits = gate(x_flat)`: matmul (T × 2048) · (2048 × 64), fp16, not quantized (1.18 MB for 16 layers).
2. `softmax(precise=True)` over 64 logits, then `argpartition(-p, kth=7)[:, :8]`: the 8 indices are
   **not sorted by score**.
3. `scores = take_along_axis(p, indices)`; `norm_topk_prob=False`, so the scores are **not**
   renormalized to sum to 1.
4. `SwitchGLU(x, indices)`: up, gate, SwiGLU, down, each through `mx.gather_qmm`.
5. `(y * scores).sum(-2)`.

In `SwitchGLU`, `do_sort = indices.size >= 64`, that is T · 8 ≥ 64, so **T ≥ 8 tokens**. Sorting groups
the (token, expert) pairs by expert (`argsort` and a gather of x, then the inverse scatter).

## Dispatch in `GatherQMM::eval_gpu`

Here M = 1 (x is expanded to `(..., 1, 1, D)`) and B = number of (token, expert) pairs = 8T:

| Condition | Kernel | Weight reads |
|---|---|---|
| `M==1 && B>=16 && right_sorted && B/E >= 4` (E = 64 → **B ≥ 256 → T ≥ 32**) | `gather_qmm_rhs` | Sorted pairs of the same expert share a tile: each selected expert is read **once** (≈ union). Inferred from the source comment "reuse reading x and w" |
| otherwise, `M >= vector_limit` | `gather_qmm` | Not reached here (M = 1) |
| otherwise (transposed) | `gather_qmv` | **One matvec per pair**: each pair reads its expert's full matrix |

## Consequences (hypotheses tested by Computational Sparsity and Batch Scaling)

- **Decode, batch 1** (T = 1, 8 pairs): unsorted `gather_qmv`; 8 distinct experts, each read once.
  8 experts × 16 layers = 453 MB. Nothing wasted.
- **Decode, batch 2 to 7**: unsorted `gather_qmv`; if two tokens select the same expert, it is read
  **twice** from DRAM, unless the SLC absorbs the second read (an expert weighs 3.5 MB, and the 8T
  matvecs run in the same dispatch and can overlap).
- **Decode, batch 8 to 31**: sorted, but still `gather_qmv` (B/E < 4). Sorting makes re-reads of the
  same expert **adjacent in time**, which favors SLC hits, with no guaranteed deduplication.
- **Decode at batch ≥ 32, and prefill of ≥ 32 tokens**: `gather_qmm_rhs`; each expert is read about once
  per layer.

**Prediction**: step time is roughly linear in 8T for T < 32 (the "pairs" model), then the slope breaks
at T = 32. The "union" model should only be approached from T ≥ 32. Strong SLC effects would give a curve
between the two. Batch Scaling settles it.

For an MoE offloaded to secondary storage, this means that deduplicating experts across requests must
be done **explicitly**, because the kernel does not do it below about 4 tokens per expert.

## How to verify

- **Timing**: step time for 1, 2, 4 … 64 requests (`scripts/routing_sparsity_batch_timing.py`). Near-linear
  growth up to 31 requests, then a break at 32, confirms this reading.
- **Memory traffic**: a GPU trace in Instruments (Metal System Trace) shows which kernel runs and how
  many bytes it reads.
