"""Prototype: capture method (patch vs gate wrapper) and timing method (sync vs async).
Checks: NLL identical with/without hooks, top-k agreement, overhead. Output: results/proto/hooks.json"""
import json, os, random
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from moedyn import OLMOE, routing, timing
from moedyn.stats import boot_ci
from moedyn.sysmon import Monitor, power_source

os.makedirs("results/proto", exist_ok=True)
model, tok = load(OLMOE)
data = np.load("data/corpus.npz")
seqs = mx.array(data["c4"][:8])

def nll():
    logits = model(seqs)
    l = nn.losses.cross_entropy(logits[:, :-1].astype(mx.float32), seqs[:, 1:], reduction="mean")
    mx.eval(l); return float(l)

out = {"power": power_source()}
base = nll()
routing.install_patch(model)
routing.State.record = True; routing.clear(); routing.begin_step()
patched = nll(); routing.end_step()
idx_patch = [np.array(i) for i in routing.State.indices[0]]
routing.State.record = False; routing.uninstall_patch()
sink = []; routing.install_gate_recorders(model, sink)
gated = nll()
routing.remove_gate_recorders(model)
lg = [np.array(x.astype(mx.float32)) for x in sink]
# offline topk from gate logits (softmax monotone -> topk on logits); set agreement
agree = []
for a, l in zip(idx_patch, lg):
    off = np.argsort(-l, axis=-1)[:, :8]
    agree.append(np.mean([len(set(x) & set(y)) / 8 for x, y in zip(a, off)]))
out["nll"] = {"base": base, "patch": patched, "gate": gated,
              "rel_diff_patch": abs(patched - base) / base, "rel_diff_gate": abs(gated - base) / base}
out["topk_set_agreement_offline_vs_patch"] = float(np.mean(agree))
out["accounting_ok"] = all(a.size == seqs.size * 8 for a in idx_patch) and len(idx_patch) == 16

# overhead + timing method
prompt = mx.array(data["wiki_en"][0][:128])[None]
def run(cond, method, n=128):
    if cond == "patch_rec":
        routing.install_patch(model); routing.State.record = True; routing.clear()
    elif cond == "patch_norec":
        routing.install_patch(model); routing.State.record = False
    elif cond == "gate_rec":
        s = []; routing.install_gate_recorders(model, s)
    last, cache, _ = timing.prefill(model, prompt)
    toks, ts = timing.decode(model, last, cache, n, method=method, record=(cond == "patch_rec"))
    if cond == "patch_rec":
        mx.eval([x for st in routing.State.indices for x in st])
    routing.State.record = False; routing.uninstall_patch(); routing.remove_gate_recorders(model)
    gaps = np.diff([0] + ts)[8:]  # drop first 8 tokens
    return float(len(gaps) / (gaps.sum() / 1e9)), np.array(toks).tolist()

conds = [(c, m) for c in ["none", "patch_norec", "patch_rec", "gate_rec"] for m in ["sync", "async"]]
for c in conds[:2]: run(*c)  # warmup
rng = random.Random(42); res = {f"{c}|{m}": [] for c, m in conds}; ref_tokens = {}
with Monitor() as mon:
    for rep in range(5):
        order = conds[:]; rng.shuffle(order)
        for c, m in order:
            tps, toks = run(c, m); res[f"{c}|{m}"].append(tps); ref_tokens.setdefault(f"{c}|{m}", toks)
out["decode_tok_s"] = {k: {"median_ci": boot_ci(v), "runs": v} for k, v in res.items()}
out["same_tokens_all_conditions"] = len({json.dumps(v) for v in ref_tokens.values()}) == 1
out["sysmon"] = mon.summary()
json.dump(out, open("results/proto/hooks.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "decode_tok_s"}, indent=1))
for k, v in out["decode_tok_s"].items(): print(k, [round(x, 1) for x in v["median_ci"]])
