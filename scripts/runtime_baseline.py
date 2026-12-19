"""EXP-001 Baseline: decode tok/s vs context (async + sync), prefill tok/s vs length. Interleaved random order, 5 reps."""
import json, os, random, time, sys
import numpy as np
import mlx.core as mx
from mlx_lm import load
from moedyn import OLMOE, OLMO2, timing
from moedyn.stats import boot_ci
from moedyn.sysmon import Monitor

repo = sys.argv[1] if len(sys.argv) > 1 else OLMOE
tag = "olmoe" if repo == OLMOE else "olmo2"
OUT = "results/runtime_baseline"; os.makedirs(OUT, exist_ok=True)
model, tok = load(repo)
data = np.load("data/corpus.npz")
stream = data["wiki_en"].reshape(-1)  # 32k tokens of contiguous-ish text
REPS, NDEC = 5, 64
conds = [("decode", c, m) for c in [128, 512, 1024, 2048] for m in ["async", "sync"]] + \
        [("prefill", L, None) for L in [16, 32, 64, 128, 256, 512, 1024, 2048]]

def run(kind, n, method, rep):
    off = (rep * 2311) % (len(stream) - 4096)
    if kind == "prefill":
        _, _, dt = timing.prefill(model, mx.array(stream[off: off + n])[None])
        return {"tok_s": n / dt, "seconds": dt}
    last, cache, _ = timing.prefill(model, mx.array(stream[off: off + n])[None])
    _, ts = timing.decode(model, last, cache, NDEC, method=method)
    gaps = np.diff([0] + ts) / 1e6
    return {"tok_s": float((NDEC - 4) / (sum(gaps[4:]) / 1e3)), "ms_per_tok_median": float(np.median(gaps[4:])),
            "gaps_ms": gaps.tolist()}

for c in conds: run(*c, rep=0)  # warmup each condition once
rows = []
rng = random.Random(1)
with Monitor() as mon:
    for rep in range(REPS):
        order = conds[:]; rng.shuffle(order)
        for kind, n, m in order:
            r = run(kind, n, m, rep + 1); r.update(kind=kind, n=n, method=m, rep=rep, t=time.time()); rows.append(r)
summary = {}
for kind, n, m in conds:
    v = [r["tok_s"] for r in rows if (r["kind"], r["n"], r["method"]) == (kind, n, m)]
    summary[f"{kind}|{n}|{m}"] = boot_ci(v)
json.dump({"model": repo, "rows": rows, "summary": summary, "sysmon": mon.summary(), "samples": mon.samples},
          open(f"{OUT}/{tag}.json", "w"))
for k, v in summary.items(): print(k, [round(x, 1) for x in v])
print(mon.summary())
