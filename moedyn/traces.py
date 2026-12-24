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


def transition(oh, h):
    """M[l][e, f] = P(f selected at layer l+h | e selected at layer l), estimated on one-hot oh (S,L,T,64)."""
    M = np.zeros((NL - h, NE, NE))
    for l in range(NL - h):
        a = oh[:, l].reshape(-1, NE).astype(np.float64); b = oh[:, l + h].reshape(-1, NE).astype(np.float64)
        M[l] = (a.T @ b) / np.maximum(a.sum(0), 1)[:, None]
    return M


def _keep_top(mask, score, n, base=None):
    """Per (seq, layer): `base` plus the n highest-scoring experts of `mask`."""
    cand = np.where(mask, score, -np.inf)
    idx = np.argsort(-cand, axis=-1)[..., :n]
    out = np.zeros_like(mask) if base is None else base.copy()
    np.put_along_axis(out, idx, (np.take_along_axis(cand, idx, -1) > -np.inf) | np.take_along_axis(out, idx, -1), -1)
    return out


def simulate(E, C, policy, static_set=None, decay=0.9, prior=None, prior_w=0.0, per_layer=False):
    """E: (S,L,T,8). Per-(seq,layer) cache of C experts (C>=8), demand loading. Returns hit rate
    (per layer if per_layer). `aware` scores experts by an exponential moving average of selections
    (`decay`) plus `prior_w` times a per-layer popularity prior (L, 64) in [0, 1]."""
    oh = masks(E); S, L, T, _ = oh.shape
    if policy == "static":
        return float((oh & static_set[None, :, None, :]).sum() / oh.sum())
    cache = np.zeros((S, L, NE), bool); hits = np.zeros(L)
    last = np.full((S, L, NE), -1e9); freq = np.zeros((S, L, NE))
    if policy == "belady":
        nxt = np.full((S, L, T, NE), 1e9); cur = np.full((S, L, NE), 1e9)
        for t in range(T - 1, -1, -1):
            nxt[:, :, t] = cur; cur = np.where(oh[:, :, t], t, cur)
    for t in range(T):
        st = oh[:, :, t]
        hits += (st & cache).sum((0, 2))
        last[st] = t
        if policy == "lru": score = last
        elif policy == "lfu": freq += st; score = freq + last * 1e-6
        elif policy == "aware":
            freq = decay * freq + (1 - decay) * st
            score = freq + prior_w * prior[None] + last * 1e-6
        else: score = -nxt[:, :, t]
        cache = _keep_top(cache & ~st, score, C - K, st)
    return hits / oh.sum((0, 2, 3)) if per_layer else float(hits.sum() / oh.sum())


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


def simulate_time(oh, C, r, pred=None, n=0, h=1):
    """Time per token with experts on a slow link (EXP-010 part E). One link per sequence, served in issue
    order; layers run in order and a layer starts once its experts have arrived. Times are in units of the
    compute time of one layer; transferring one expert takes r (array of ratios, simulated together).
    Demand misses of layer l are issued when l starts; then the n best-ranked experts of `pred` (S,L,T,top,
    ranked indices for the target layer, -1 = none) for layer l+h that are not resident are transferred and
    inserted as most recent. Returns mean slowdown per r (time / (L*T)), hit rate and transfers."""
    S, L, T, _ = oh.shape; r = np.asarray(r, float); R = len(r); sidx = np.arange(S)
    cache = np.zeros((S, L, NE), bool); last = np.full((S, L, NE), -1e9)
    arr = np.zeros((S, R, L, NE)); now = np.zeros((S, R)); link = np.zeros((S, R))
    hits = demand = pref = 0
    for t in range(T):
        for l in range(L):
            st, c = oh[:, l, t], cache[:, l]
            hit, miss = st & c, st & ~c
            wait = np.where(hit[:, None], arr[:, :, l], -np.inf).max(-1)
            d = miss.sum(-1)[:, None]
            start = np.maximum(now, link)
            link = np.where(d > 0, start + d * r, link)
            ready = np.where(d > 0, link, now)
            arr[:, :, l] = np.where(miss[:, None], ready[..., None], arr[:, :, l])
            hits += hit.sum(); demand += miss.sum()
            if n and l + h < L:
                cand = pred[:, l + h, t]
                resident = np.take_along_axis(cache[:, l + h], np.maximum(cand, 0), -1) | (cand < 0)
                keep = ~resident & (np.cumsum(~resident, -1) <= n)
                k = keep.sum(-1)
                if k.any():
                    s2 = np.maximum(now, link)
                    rows, cols = np.nonzero(keep); e = cand[rows, cols]
                    pos = np.cumsum(keep, -1)[rows, cols]
                    arr[rows, :, l + h, e] = s2[rows] + pos[:, None] * r[None]
                    link = np.where(k[:, None] > 0, s2 + k[:, None] * r, link)
                    pf = np.zeros((S, NE), bool); pf[rows, e] = True
                    last[:, l + h] = np.where(pf, t - 0.5, last[:, l + h])
                    cache[:, l + h] = _keep_top(cache[:, l + h] | pf, last[:, l + h], C)
                    pref += k.sum()
            now = np.maximum(np.maximum(now, wait), ready) + 1
            last[:, l] = np.where(st, t, last[:, l])
            cache[:, l] = _keep_top(c & ~st, last[:, l], C - K, st)
    sel = hits + demand
    return {"slowdown": (now / (L * T)).mean(0), "hit_rate": float(hits / sel),
            "transfers_per_token_layer": float((demand + pref) / (sel / K))}
