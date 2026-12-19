# Roofline Model — OLMoE-1B-7B-0125-4bit on Apple M3 Pro (18 GB)

Reproduce: `uv run python -m scripts.weight_bytes`, `scripts.bandwidth`, `scripts.flops`, `scripts.roofline`.
Every value below is **measured** (files in `results/*.json`), not assumed.

## Measured inputs

| Quantity | Value | Source |
|---|---|---|
| Bytes per expert per layer (gate + up + down; u32 weights + fp16 scales and biases, group 64) | 3,538,944 B (3.54 MB) | `weight_bytes_olmoe.json` |
| All experts (64 × 16) | 3,624 MB (93 % of the model) | same |
| Attention (16 layers) | 151.1 MB | same |
| Output head (not tied to the embedding) | 57.95 MB | same |
| Router (16 × 2048 × 64, fp16) | 1.18 MB | same |
| KV cache per context token (16 layers × K, V × 2048 × fp16) | 131,072 B | config |
| Bandwidth, streaming read (reduction over 2 GiB) | **136.3 GB/s** | `bandwidth.json` |
| Bandwidth, 4-bit matvec 8192 × 2048 | 129.0 GB/s | same |
| Bandwidth, 4-bit matvec of expert shape (1024 × 2048) | **111.2 GB/s** | same |
| Compute, 4-bit matmul 512 × 2048 × 8192 | **4.94 TFLOP/s** | `flops.json` |
| Compute, 4-bit matmul of expert shape 512 × 2048 × 1024 | 3.56 TFLOP/s | same |

136 GB/s is 91 % of the 150 GB/s Apple advertises. It is the ceiling used below.

## Bytes read per token (decode, batch 1, context c)

```
bytes = 210.4 MB (attention + router + output head + norms)
      + 16 layers × 8 experts × 3.54 MB = 453.0 MB
      + c × 0.131 MB (KV cache)
      ≈ 663 MB + 0.131 MB · c
```

| Context | MB per token | Ceiling (136 GB/s) | "qmv" model (experts at 111 GB/s) |
|---|---|---|---|
| 128 | 680 | 200 tokens/s (5.0 ms) | 174 tokens/s (5.7 ms) |
| 512 | 731 | 187 tokens/s | 164 tokens/s |
| 2,048 | 932 | 146 tokens/s | 132 tokens/s |

## Decode at batch B: two competing models (see `kernel_reading.md`)

- **"pairs"** (what the MLX code predicts below 32 tokens): every (token, expert) pair re-reads its
  expert, so 8·B expert reads per layer. Throughput is almost flat: 200 → 286 tokens/s from B = 1 to
  B = 32 (context 128).
- **"union"** (ideal deduplication, uniform routing): only the union of selected experts is read,
  E[|∪|] = 64 · (1 − (56/64)^B). Throughput: 200 → 1,010 tokens/s at B = 32.

The gap between these two curves **is** the question of Computational Sparsity and Batch Scaling.

## Prefill (one sequence of L tokens)

Ridge point between memory and compute: **L ≈ 59 tokens**. Beyond it, prefill is compute-bound, with a
ceiling of about 2,100 tokens/s (2 × 1.18 G active parameters × L / 4.94 TFLOP/s). The ceiling is
optimistic: it ignores quadratic attention and the small per-expert matmuls (about L/8 rows each).

## Model limits

- Ignores kernel launch cost (about 20 kernels × 16 layers per token) and Python overhead.
- Assumes uniform routing for the "union" model; real specialization reduces the union (recorded by
  Batch Scaling).
- Ignores the GPU system-level cache (SLC), which may absorb repeated reads of the same expert.
