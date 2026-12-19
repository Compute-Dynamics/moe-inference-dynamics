"""Roofline model for OLMoE-1B-7B-4bit on this machine, from MEASURED bytes and MEASURED bandwidth/compute.
Inputs: results/weight_bytes_olmoe.json, results/bandwidth.json, results/flops.json.
Model (decode, batch B, context c):
  bytes = attn + router + lm_head + norms                      (read once per step, shared by the batch)
        + E_read(B) * bytes_per_expert                          (expert weights)
        + B * c * kv_bytes_per_token                            (KV cache)
  E_read(B) depends on the MLX kernel path (see docs/kernel_reading.md):
     dispatch-bound bound  ("pairs"): 16 * 8 * B           (each (token, expert) pair re-reads the expert; B < 32)
     ideal dedup           ("union"): 16 * E[|union of 8B draws over 64|]   (uniform routing assumption)
Prefill (L tokens, one sequence): max(bytes/BW, flops/F), bytes with union of experts.
"""
import json
import numpy as np

wb = json.load(open("results/weight_bytes_olmoe.json"))
bw = json.load(open("results/bandwidth.json"))
fl = json.load(open("results/flops.json"))["TFLOPs_median"]
cfg = wb["config"]; g = wb["groups"]
L, E, K, H = cfg["num_hidden_layers"], cfg["num_experts"], cfg["num_experts_per_tok"], cfg["hidden_size"]
bpe = wb["bytes_per_expert_per_layer"]
shared = g["attn"] + g["router"] + g["lm_head"] + g["norms_other"]
kv_per_tok = L * 2 * H * 2  # K and V, fp16, n_kv_heads*head_dim = hidden
BW_stream = bw["reduce_max_2.0GiB"]["GBps_median"] * 1e9
BW_qmv_expert = bw["qmv_1024x2048_x512"]["GBps_median"] * 1e9
F_q4 = fl["q4_mm_512x2048x8192"] * 1e12
# active params for flops: attention + router + 8 experts + lm_head (weights count, not bytes)
attn_params = L * 4 * H * H
expert_params = 3 * H * cfg["intermediate_size"]
active_params = attn_params + L * K * expert_params + L * E * H + H * cfg["vocab_size"]

def exp_union(B):  # expected distinct experts per layer when B tokens each draw 8 distinct of 64 uniformly
    return E * (1 - (1 - K / E) ** B)

def decode(B, c, path):
    n_exp = L * (K * B if path == "pairs" else exp_union(B))
    by = shared + n_exp * bpe + B * c * kv_per_tok
    t_opt = by / BW_stream
    t_real = (shared + B * c * kv_per_tok) / BW_stream + n_exp * bpe / BW_qmv_expert
    return dict(B=B, ctx=c, path=path, bytes_MB=by / 1e6, step_ms_floor=t_opt * 1e3,
                step_ms_qmv=t_real * 1e3, tok_s_ceiling=B / t_opt, tok_s_qmv=B / t_real)

def prefill(Lt):
    by = shared + L * exp_union(Lt) * bpe + Lt * kv_per_tok
    t_mem = by / BW_stream
    t_cmp = 2 * active_params * Lt / F_q4
    return dict(L=Lt, bytes_MB=by / 1e6, t_mem_ms=t_mem * 1e3, t_compute_ms=t_cmp * 1e3,
                bound="compute" if t_cmp > t_mem else "memory", tok_s_ceiling=Lt / max(t_mem, t_cmp))

out = {"inputs": {"bytes_per_expert_layer": bpe, "shared_bytes": shared, "kv_bytes_per_ctx_token": kv_per_tok,
                  "BW_stream_GBps": BW_stream / 1e9, "BW_qmv_expert_GBps": BW_qmv_expert / 1e9,
                  "F_q4_TFLOPs": F_q4 / 1e12, "active_params": active_params,
                  "ridge_tokens": (shared + L * E * bpe) / BW_stream * F_q4 / (2 * active_params)},
       "decode": [decode(B, c, p) for p in ["pairs", "union"] for B in [1, 2, 4, 8, 16, 32] for c in [128, 512, 2048]],
       "prefill": [prefill(x) for x in [16, 32, 64, 128, 256, 512, 1024, 2048]]}
json.dump(out, open("results/roofline.json", "w"), indent=1)
import pandas as pd
print(json.dumps(out["inputs"], indent=1))
print(pd.DataFrame(out["decode"]).round(1).to_string())
print(pd.DataFrame(out["prefill"]).round(1).to_string())
