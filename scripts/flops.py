"""Measure achievable compute (TFLOP/s) for fp16 matmul and 4-bit quantized matmul (prefill primitive)."""
import json, time
import numpy as np
import mlx.core as mx

def timeit(fn, reps=20, warm=5):
    for _ in range(warm): mx.eval(fn())
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter_ns(); mx.eval(fn()); ts.append(time.perf_counter_ns() - t0)
    return np.array(ts) / 1e9

res = {}
for M, K, N in [(4096, 4096, 4096), (512, 2048, 8192), (512, 2048, 1024)]:
    a = mx.random.normal((M, K)).astype(mx.float16); b = mx.random.normal((K, N)).astype(mx.float16)
    w = mx.random.normal((N, K)).astype(mx.float16); q = mx.quantize(w, group_size=64, bits=4)
    mx.eval(a, b, *q)
    fl = 2 * M * K * N
    t = timeit(lambda: a @ b)
    res[f"fp16_mm_{M}x{K}x{N}"] = fl / np.median(t) / 1e12
    t = timeit(lambda: mx.quantized_matmul(a, *q, transpose=True, group_size=64, bits=4))
    res[f"q4_mm_{M}x{K}x{N}"] = fl / np.median(t) / 1e12
print(json.dumps({"TFLOPs_median": res}, indent=1))
