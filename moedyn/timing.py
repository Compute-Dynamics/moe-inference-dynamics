"""Timed prefill and decode with per-token timestamps taken after materialization."""
import time
import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache
from . import routing


def prefill(model, tokens, cache=None, record=False):
    """tokens: mx.array (B, L). Returns (last_logits, cache, seconds)."""
    cache = cache if cache is not None else make_prompt_cache(model)
    if record: routing.begin_step()
    t0 = time.perf_counter_ns()
    logits = model(tokens, cache=cache)
    last = logits[:, -1, :]
    mx.eval(last, [c.state for c in cache])
    dt = (time.perf_counter_ns() - t0) / 1e9
    if record: routing.end_step()
    return last, cache, dt


def decode(model, first_logits, cache, n, method="sync", record=False):
    """Greedy decode n tokens. Returns (tokens (B,n) list, per-token timestamps ns relative to start).
    method="sync": mx.eval each step, then timestamp (strict per-token latency).
    method="async": mlx_lm-style pipelining (async_eval next step before materializing current)."""
    y = mx.argmax(first_logits, axis=-1)
    toks, ts = [], []
    t0 = time.perf_counter_ns()
    if method == "sync":
        mx.eval(y)
        for _ in range(n):
            if record: routing.begin_step()
            logits = model(y[:, None], cache=cache)[:, -1, :]
            y = mx.argmax(logits, axis=-1)
            mx.eval(y)
            ts.append(time.perf_counter_ns() - t0)
            if record: routing.end_step()
            toks.append(y)
    else:
        def step(y):
            if record: routing.begin_step()
            logits = model(y[:, None], cache=cache)[:, -1, :]
            ny = mx.argmax(logits, axis=-1)
            if record: routing.end_step()
            return ny
        nxt = step(y); mx.async_eval(nxt)
        for i in range(n):
            cur = nxt
            if i < n - 1:
                nxt = step(cur); mx.async_eval(nxt)
            mx.eval(cur)
            ts.append(time.perf_counter_ns() - t0)
            toks.append(cur)
    return mx.stack(toks, axis=1), ts
