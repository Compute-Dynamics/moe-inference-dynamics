"""Measure achievable memory bandwidth on this GPU with MLX.
Two probes: (a) raw streaming reduction over a big buffer, (b) 4-bit quantized matvec
(the actual decode primitive). Reports median and IQR over repetitions."""
import json, time
import numpy as np
import mlx.core as mx

def timeit(fn, reps=30, warm=5):
    for _ in range(warm): mx.eval(fn())
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter_ns(); mx.eval(fn()); ts.append(time.perf_counter_ns() - t0)
    return np.array(ts) / 1e9

res = {}
for gb in [0.25, 1.0, 2.0]:
    n = int(gb * 2**30 / 4)
    a = mx.random.randint(0, 2**31, (n,), dtype=mx.uint32); mx.eval(a)
    t = timeit(lambda: mx.sum(a.astype(mx.uint32), stream=mx.gpu) if False else mx.max(a))
    res[f"reduce_max_{gb}GiB"] = {"bytes": a.nbytes, "GBps_median": a.nbytes / np.median(t) / 1e9,
                                  "GBps_p90": a.nbytes / np.percentile(t, 10) / 1e9}
    del a
# quantized matvec: emulate a stack of 4-bit weights totalling ~1 GiB
for rows, cols, nmat in [(8192, 2048, 64), (1024, 2048, 512)]:
    ws = []
    for _ in range(nmat):
        w = mx.random.normal((rows, cols)).astype(mx.float16)
        q = mx.quantize(w, group_size=64, bits=4); ws.append(q)
    mx.eval(ws)
    x = mx.random.normal((1, cols)).astype(mx.float16)
    nbytes = sum(sum(t.nbytes for t in q) for q in ws)
    def f():
        return [mx.quantized_matmul(x, *q, transpose=True, group_size=64, bits=4) for q in ws]
    t = timeit(f, reps=20)
    res[f"qmv_{rows}x{cols}_x{nmat}"] = {"bytes": nbytes, "GBps_median": nbytes / np.median(t) / 1e9,
                                         "GBps_p90": nbytes / np.percentile(t, 10) / 1e9}
    del ws
print(json.dumps(res, indent=1))
