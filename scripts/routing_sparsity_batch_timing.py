"""EXP-005 (routing ablations), EXP-006 (top-k sweep incl. dense 64, OLMo-2 dense), EXP-007 (batch sweep + expert union).
All decode timings: prompt 128 tokens, greedy, per-token timestamps after materialization, interleaved random order."""
import json, os, random, time, sys
import numpy as np
import mlx.core as mx
from mlx_lm import load
from moedyn import OLMOE, OLMO2, routing, timing
from moedyn.stats import boot_ci
from moedyn.sysmon import Monitor, require_ac

REPS, WARMUP = 5, 2
OUT = "results/batch_scaling"; os.makedirs(OUT, exist_ok=True)
require_ac()
moe, _ = load(OLMOE); dense, _ = load(OLMO2)
routing.install_patch(moe)
data = np.load("data/corpus.npz"); DOMS = list(data.keys())
NL = 16

def prompts(B, mix, rep):
    if mix == "mixed":
        rows = [data[DOMS[i % 6]][(i // 6 + rep * 7) % 64][:128] for i in range(B)]
    else:
        rows = [data["code"][(i + rep * 7) % 64][:128] for i in range(B)]
    return mx.array(np.stack(rows))

def run(model, B, mix, rep, ndec, method="async", mode="learned", k=None, record=False):
    routing.reset_routing(); routing.State.mode = mode; routing.State.k = k
    if mode == "fixed":
        kk = k or 8
        routing.State.fixed = {l: mx.broadcast_to(mx.arange(kk, dtype=mx.uint32) + (l % 8) * 8 % (64 - kk + 1), (B, kk)) for l in range(NL)}
    routing.State.record = False; routing.clear()
    last, cache, _ = timing.prefill(model, prompts(B, mix, rep))
    routing.clear(); routing.State.record = record
    _, ts = timing.decode(model, last, cache, ndec, method=method, record=record)
    gaps = np.diff([0] + ts)[4:] / 1e6
    out = {"step_ms": float(np.median(gaps)), "tok_s": float(B * len(gaps) / (gaps.sum() / 1e3))}
    if record:
        ids = [[np.array(i) for i in st] for st in routing.State.indices]  # steps x layers x (B,8)
        out["union_per_layer_mean"] = float(np.mean([len(np.unique(i)) for st in ids for i in st]))
        out["pairs_per_layer"] = B * 8
    routing.State.record = False; routing.reset_routing()
    return out

conds = []
# EXP-005 / EXP-006 (batch 1)
for method in ["async", "sync"]:
    for mode, k in [("learned", None), ("fixed", None), ("random", None), ("learned", 1), ("learned", 2), ("learned", 4),
                    ("learned", 16), ("learned", 32), ("learned", 64)]:
        conds.append(dict(exp="005_006", model="moe", B=1, mix="mixed", mode=mode, k=k, method=method, ndec=48))
    conds.append(dict(exp="005_006", model="dense", B=1, mix="mixed", mode="learned", k=None, method=method, ndec=48))
# EXP-007 batch sweep
for mdl in ["moe", "dense"]:
    for B in [1, 2, 4, 8, 16, 24, 31, 32, 48, 64]:
        for mix in (["mixed", "same"] if mdl == "moe" else ["mixed"]):
            conds.append(dict(exp="007", model=mdl, B=B, mix=mix, mode="learned", k=None, method="async", ndec=24))

def go(c, rep):
    m = moe if c["model"] == "moe" else dense
    return run(m, c["B"], c["mix"], rep, c["ndec"], c["method"], c["mode"], c["k"], record=(c["model"] == "moe" and c["exp"] == "007"))

for _ in range(WARMUP):
    for c in conds: go(c, 0)
rows = []; rng = random.Random(5)
with Monitor() as mon:
    for rep in range(REPS):
        order = conds[:]; rng.shuffle(order)
        for c in order:
            r = go(c, rep + 1); r.update(c); r["rep"] = rep; r["t"] = time.time(); rows.append(r)
        print("rep", rep, "done", flush=True)
        # save after every repetition, so an interruption keeps the completed ones
        json.dump({"rows": rows, "complete": False, "sysmon": mon.summary()}, open(f"{OUT}/timing_raw.partial.json", "w"))
json.dump({"rows": rows, "complete": True, "sysmon": mon.summary(), "samples": mon.samples}, open(f"{OUT}/timing_raw.partial.json", "w"))
os.replace(f"{OUT}/timing_raw.partial.json", f"{OUT}/timing_raw.json")
print(mon.summary())
