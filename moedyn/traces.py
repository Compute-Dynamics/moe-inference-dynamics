"""Routing traces (data/routing/*.parquet) and the per-layer expert cache simulator."""
import numpy as np, pyarrow.parquet as pq
NL, NE, K = 16, 64, 8
DOMAINS = ["code", "arxiv", "math", "wiki_en", "c4", "wiki_fr"]

def load(path):
    t = pq.read_table(path)
    dom = t["domain"].to_numpy(zero_copy_only=False); seq = t["seq"].to_numpy(); pos = t["pos"].to_numpy()
    lay = t["layer"].to_numpy(); token = t["token"].to_numpy()
    ex = t["experts"].combine_chunks().flatten().to_numpy().reshape(-1, K).astype(np.int64)
    lg = t["logits"].combine_chunks().flatten().to_numpy().reshape(-1, NE)
    out = {}
    for d in DOMAINS:
        m = dom == d
        seqs = np.unique(seq[m]); T = pos[m].max() + 1
        # dense arrays (S, L, T, 8) and top1 (S,L,T) and tokens (S,T)
        o = np.lexsort((pos[m], lay[m], seq[m]))
        E = ex[m][o].reshape(len(seqs), NL, T, K)
        top1 = lg[m][o].astype(np.float32).argmax(-1).reshape(len(seqs), NL, T)
        tk = token[m][o].reshape(len(seqs), NL, T)[:, 0]
        out[d] = {"E": E, "top1": top1, "tok": tk}
    return out

def masks(E):  # (..., 8) -> one-hot (..., 64) bool
    oh = np.zeros(E.shape[:-1] + (NE,), bool)
    np.put_along_axis(oh, E, True, axis=-1); return oh


def _keep_top(mask, score, n, base=None):
    """Per (seq, layer): `base` plus the n highest-scoring experts of `mask`."""
    cand = np.where(mask, score, -np.inf)
    idx = np.argsort(-cand, axis=-1)[..., :n]
    out = np.zeros_like(mask) if base is None else base.copy()
    np.put_along_axis(out, idx, (np.take_along_axis(cand, idx, -1) > -np.inf) | np.take_along_axis(out, idx, -1), -1)
    return out


def simulate(E, C, policy, static_set=None):
    """E: (S,L,T,8). Per-(seq,layer) cache of C experts (C>=8), demand loading. Returns hit rate."""
    oh = masks(E); S, L, T, _ = oh.shape
    if policy == "static":
        return float((oh & static_set[None, :, None, :]).sum() / oh.sum())
    cache = np.zeros((S, L, NE), bool); hits = 0
    last = np.full((S, L, NE), -1e9); freq = np.zeros((S, L, NE))
    if policy == "belady":
        nxt = np.full((S, L, T, NE), 1e9); cur = np.full((S, L, NE), 1e9)
        for t in range(T - 1, -1, -1):
            nxt[:, :, t] = cur; cur = np.where(oh[:, :, t], t, cur)
    for t in range(T):
        st = oh[:, :, t]
        hits += (st & cache).sum()
        last[st] = t; freq += st
        if policy == "lru": score = last
        elif policy == "lfu": score = freq + last * 1e-6
        else: score = -nxt[:, :, t]
        cache = _keep_top(cache & ~st, score, C - K, st)
    return float(hits / oh.sum())


def simulate_lru(oh, C, prefetch=None):
    """LRU cache of C experts per (seq, layer), cold start, on one-hot selections oh (S,L,T,64).
    If `prefetch` (same shape) is given, those experts are loaded as most recent before each token.
    Returns hit rate and transfers (demand misses, prefetched experts not already resident)."""
    S, L, T, _ = oh.shape
    cache = np.zeros((S, L, NE), bool); last = np.full((S, L, NE), -1e9)
    hits = prefetched = 0
    for t in range(T):
        st = oh[:, :, t]
        if prefetch is not None:
            pf = prefetch[:, :, t] & ~cache
            prefetched += pf.sum()
            last = np.where(pf, t - 0.5, last)
            cache = _keep_top(cache | pf, last, C)
        hits += (st & cache).sum()
        last = np.where(st, t, last)
        cache = _keep_top(cache & ~st, last, C - K, st)
    n = oh.sum()
    return {"hit_rate": float(hits / n), "demand_transfers": int(n - hits), "prefetch_transfers": int(prefetched),
            "transfers_per_token_layer": float((n - hits + prefetched) / (n / K))}
