"""EXP-010 part B: speculative router predictions (Mixtral-offloading scheme) on the teacher-forced corpus.
For each layer l and horizon h, apply layer l+h's post_attention_layernorm and gate to layer l's residual
stream after attention (before its MoE). Stores the top-16 experts and their router probabilities per target
layer in data/routing/gate_pred.npz. The captured true top-8 must match data/routing/teacher.parquet exactly.
No timing: runs on battery."""
import json, os
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import olmoe
from moedyn import OLMOE
from moedyn.traces import NL, K, DOMAINS, load as load_traces

HORIZONS, TOP, B = [1, 2], 16, 8
model, _ = load(OLMOE)
data = np.load("data/corpus.npz")
R = load_traces("data/routing/teacher.parquet")
RES = []  # residual stream after attention, one entry per layer of the current forward


def block_call(self, x, mask=None, cache=None):
    r = x + self.self_attn(self.input_layernorm(x), mask, cache)
    RES.append(r)
    return r + self.mlp(self.post_attention_layernorm(r))


olmoe.TransformerBlock.__call__ = block_call
layers = model.layers
out, mismatched = {}, 0
for d in DOMAINS:
    S, T = data[d].shape
    idx = np.full((S, len(HORIZONS), NL, T, TOP), -1, np.int8)
    prob = np.zeros((S, len(HORIZONS), NL, T, TOP), np.float16)
    for s0 in range(0, S, B):
        RES.clear()
        model(mx.array(data[d][s0:s0 + B]))
        for l in range(NL):
            # same computation as the router (softmax precise, then argpartition), so ties break identically
            true = mx.softmax(layers[l].mlp.gate(layers[l].post_attention_layernorm(RES[l])), axis=-1, precise=True)
            top8 = np.sort(np.array(mx.argpartition(-true, kth=K - 1, axis=-1)[..., :K]), -1)
            mismatched += int((top8 != np.sort(R[d]["E"][s0:s0 + B, l], -1)).any(-1).sum())
            for j, h in enumerate(HORIZONS):
                if l + h >= NL:
                    continue
                p = mx.softmax(layers[l + h].mlp.gate(layers[l + h].post_attention_layernorm(RES[l])).astype(mx.float32), axis=-1)
                o = mx.argsort(-p, axis=-1)[..., :TOP]
                mx.eval(o, p)
                idx[s0:s0 + B, j, l + h] = np.array(o)
                prob[s0:s0 + B, j, l + h] = np.array(mx.take_along_axis(p, o, axis=-1))
    out[f"{d}_idx"], out[f"{d}_prob"] = idx, prob
    print(d, "mismatched token-layers so far:", mismatched, flush=True)

summary = {"horizons": HORIZONS, "top": TOP, "true_top8_mismatches": mismatched,
           "token_layers": int(sum(data[d].shape[0] * data[d].shape[1] for d in DOMAINS) * NL)}
json.dump(summary, open("results/capture/gate_prediction.json", "w"), indent=1)
print(summary)
if mismatched:
    raise SystemExit("captured routing differs from teacher.parquet: capture misaligned, not saved")
np.savez_compressed("data/routing/gate_pred.npz", **out)
