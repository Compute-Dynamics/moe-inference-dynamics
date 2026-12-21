"""EXP-005 decomposition microbenchmark: for T tokens through 16 real MoE blocks (real weights), time
(a) router only, (b) experts only given precomputed indices (SwitchGLU incl. sort/scatter when T>=8),
(c) full block, (d) sort+gather+scatter only, (e) score weighting+sum only. Median of 50 reps after warmup."""
import json, os, time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort
from moedyn import OLMOE
from moedyn.sysmon import require_ac

require_ac(); os.makedirs("results/routing_overhead", exist_ok=True)

model, _ = load(OLMOE)
blocks = [l.mlp for l in model.layers]
def tm(fn, reps=50):
    for _ in range(5): mx.eval(fn())
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter_ns(); mx.eval(fn()); ts.append(time.perf_counter_ns() - t0)
    return float(np.median(ts) / 1e6)
res = {}
for T in [1, 4, 8, 32, 128]:
    x = mx.random.normal((T, 2048)).astype(mx.float16)
    idx = [mx.argpartition(-mx.softmax(b.gate(x), axis=1, precise=True), kth=7, axis=-1)[..., :8] for b in blocks]
    sc = [mx.random.uniform(shape=(T, 8)).astype(mx.float16) for _ in blocks]
    ys = [b.switch_mlp(x, i) for b, i in zip(blocks, idx)]
    mx.eval(idx, sc, ys)
    def router():
        out = []
        for b in blocks:
            w = mx.softmax(b.gate(x), axis=1, precise=True)
            i = mx.argpartition(-w, kth=7, axis=-1)[..., :8]
            out.append(mx.take_along_axis(w, i, axis=-1))
        return out
    experts = lambda: [b.switch_mlp(x, i) for b, i in zip(blocks, idx)]
    full = lambda: [b(x[None])[0] for b in blocks]
    def sortonly():
        out = []
        for i in idx:
            xs, ii, inv = _gather_sort(mx.expand_dims(x, (-2, -3)), i); out.append(_scatter_unsort(xs, inv, i.shape))
        return out
    weigh = lambda: [(y * s[..., None]).sum(axis=-2) for y, s in zip(ys, sc)]
    # serialize the 16 layers like the real model would (each layer depends on previous) for the full block:
    def full_chain():
        h = x[None]
        for b in blocks: h = b(h)
        return h
    res[T] = {"router_ms": tm(router), "experts_ms": tm(experts), "full_ms": tm(full), "full_chain_ms": tm(full_chain),
              "sort_gather_scatter_ms": tm(sortonly), "weight_sum_ms": tm(weigh)}
    print(T, {k: round(v, 3) for k, v in res[T].items()}, flush=True)
json.dump(res, open("results/routing_overhead/micro.json", "w"), indent=1)
