"""Measure bytes per component from the actual quantized weights (no assumptions)."""
import json, sys
from collections import defaultdict
from mlx_lm import load
from mlx.utils import tree_flatten

repo = sys.argv[1] if len(sys.argv) > 1 else "mlx-community/OLMoE-1B-7B-0125-4bit"
model, tok = load(repo)
cfg = model.args
groups = defaultdict(int)
expert_tensors = {}
for name, arr in tree_flatten(model.parameters()):
    nb = arr.nbytes
    if "switch_mlp" in name:
        groups["experts_total"] += nb
        expert_tensors[name] = (arr.shape, str(arr.dtype), nb)
    elif "embed_tokens" in name:
        groups["embed"] += nb
    elif "lm_head" in name:
        groups["lm_head"] += nb
    elif ".gate." in name:
        groups["router"] += nb
    elif "self_attn" in name:
        groups["attn"] += nb
    else:
        groups["norms_other"] += nb
total = sum(groups.values())
out = {"repo": repo, "total_bytes": total, "groups": dict(groups),
       "config": {k: getattr(cfg, k, None) for k in ["hidden_size","intermediate_size","num_hidden_layers","num_experts","num_experts_per_tok","vocab_size","tie_word_embeddings","norm_topk_prob"]}}
if expert_tensors:
    L, E = cfg.num_hidden_layers, cfg.num_experts
    out["bytes_per_expert_per_layer"] = groups["experts_total"] / (L * E)
    out["expert_tensor_example"] = {k: v for k, v in list(expert_tensors.items())[:9]}
print(json.dumps(out, indent=1, default=str))
