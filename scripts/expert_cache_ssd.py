"""EXP-004 H4c: real SSD-backed LRU expert cache. Checks (1) hit rate == simulator on the same trace,
(2) logits vs reference model, (3) time model t = t_base + misses * t_miss."""
import json, os, time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from moedyn import OLMOE, offload
from moedyn.stats import boot_ci
from moedyn.sysmon import require_ac

require_ac()

OUT = "results/expert_temporal_locality"; PATH = "data/experts.bin"
model, _ = load(OLMOE)
data = np.load("data/corpus.npz")
meta, total = offload.write_expert_file(model, PATH) if not os.path.exists(PATH) else (None, None)
if meta is None:
    sw = model.layers[0].mlp.switch_mlp
    meta = [(getattr(sw, p)[k].shape[1:], np.array(getattr(sw, p)[k][:1]).dtype.str) for p, k in offload.PARTS]

# reference logits (unmodified model) for teacher-forced sequences
SEQS = [("wiki_en", 3), ("code", 3)]; T = 192
ref = {}
for dom, s in SEQS:
    cache = make_prompt_cache(model); outs = []
    for t in range(T):
        o = model(mx.array(data[dom][s][t:t + 1])[None], cache=cache)[0, -1]; mx.eval(o); outs.append(np.array(o.astype(mx.float32)))
    ref[(dom, s)] = np.stack(outs)

# miss-cost microbenchmark: random cold reads of expert blocks
st = offload.ExpertStore(PATH, meta, capacity=1)
rng = np.random.default_rng(0); tm = []
for _ in range(200):
    l, e = int(rng.integers(16)), int(rng.integers(64)); st.cache.clear()
    t0 = time.perf_counter(); st.get(l, e); tm.append(time.perf_counter() - t0)
t_miss = float(np.median(tm)); ssd_GBps = st.block / t_miss / 1e9

def sim_lru(trace, C):
    hits = misses = 0; caches = [[] for _ in range(16)]
    for tok in trace:
        for l, ids in enumerate(tok):
            for e in ids:
                c = caches[l]
                if e in c: hits += 1; c.remove(e); c.append(e)
                else:
                    misses += 1; c.append(e)
                    if len(c) > C: c.pop(0)
    return hits, misses

offload.install(model, None)
rows = []
for C in [64, 32, 16, 8]:
    for rep in range(3):
        for dom, s in SEQS:
            store = offload.ExpertStore(PATH, meta, capacity=C); offload.OffloadState.store = store; offload.OffloadState.trace = []
            cache = make_prompt_cache(model); outs, ts = [], []
            for t in range(T):
                offload.OffloadState.trace.append([])
                t0 = time.perf_counter_ns()
                o = model(mx.array(data[dom][s][t:t + 1])[None], cache=cache)[0, -1]; mx.eval(o)
                ts.append((time.perf_counter_ns() - t0) / 1e6); outs.append(np.array(o.astype(mx.float32)))
            outs = np.stack(outs); r = ref[(dom, s)]
            sh, sm = sim_lru(offload.OffloadState.trace, C)
            rows.append({"C": C, "rep": rep, "dom": dom, "hits": store.hits, "misses": store.misses,
                         "sim_hits": sh, "sim_misses": sm, "hit_rate": store.hits / (store.hits + store.misses),
                         "ms_per_token_median": float(np.median(ts)), "ms_per_token_mean": float(np.mean(ts)),
                         "ms_tokens": ts, "read_s": store.read_s,
                         "argmax_agree": float((outs.argmax(-1) == r.argmax(-1)).mean()),
                         "max_abs_logit_diff": float(np.abs(outs - r).max())})
            print(C, rep, dom, rows[-1]["hit_rate"], sh == store.hits, rows[-1]["ms_per_token_mean"], rows[-1]["argmax_agree"], flush=True)
# time model: t_base = steady-state per-token time with C=64 measured on tokens after warm-up (no misses)
base = [np.median([x for i, x in enumerate(r["ms_tokens"]) if i >= 96]) for r in rows if r["C"] == 64]
t_base = float(np.median(base))
pred = []
for r in rows:
    p = t_base + (r["misses"] / T) * t_miss * 1e3
    pred.append({"C": r["C"], "dom": r["dom"], "rep": r["rep"], "pred_ms": p, "meas_ms": r["ms_per_token_mean"],
                 "rel_err": (r["ms_per_token_mean"] - p) / p})
json.dump({"t_miss_s": t_miss, "ssd_GBps_eff": ssd_GBps, "block_bytes": st.block, "t_base_ms": t_base,
           "rows": rows, "time_model": pred}, open(f"{OUT}/real_cache.json", "w"))
for p in pred: print(p)
print("t_miss ms", t_miss * 1e3, "GB/s", ssd_GBps, "t_base", t_base)
