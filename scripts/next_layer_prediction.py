"""EXP-009: predict the experts of layer l+1 from routing decisions already made, and simulate prefetching.
Pre-registered in docs/preregistration_exp009.md. Fit on sequences 0-31 of each domain, evaluate on 32-63."""
import json, os
import numpy as np
from moedyn.plot import plt, DOMAINS, SERIES, TEXT2, EXP, save
from moedyn.traces import NL, NE, K, load, masks, simulate, simulate_lru

OUT, FIG = "results/next_layer_prediction", EXP / "next-layer-prediction/figures"
os.makedirs(OUT, exist_ok=True)
C, WEIGHTS, HORIZONS = 16, [0.25, 0.5, 1, 2, 4], [1, 2, 4]
rng = np.random.default_rng(1234)

R = load("data/routing/teacher.parquet")
fit = np.concatenate([masks(R[d]["E"][:32]) for d in DOMAINS])           # (S, L, T, 64) bool
ev = {d: masks(R[d]["E"][32:]) for d in DOMAINS}


def transition(oh, h):
    """M[l][e, f] = P(f selected at layer l+h | e selected at layer l), from the fit split."""
    M = np.zeros((NL - h, NE, NE))
    for l in range(NL - h):
        a = oh[:, l].reshape(-1, NE).astype(np.float64); b = oh[:, l + h].reshape(-1, NE).astype(np.float64)
        M[l] = (a.T @ b) / np.maximum(a.sum(0), 1)[:, None]
    return M


def scores(oh, name, M=None, w=0.0, h=1):
    """Score of every expert at layers h..15, shape (S, L-h, T, 64). Ties are broken by small noise."""
    S, L, T, _ = oh.shape
    s = rng.random((S, L - h, T, NE), dtype=np.float32) * 1e-6
    if name in ("cross", "combo"):
        s += oh[:, : L - h].astype(np.float32) @ M.astype(np.float32)[None]
    if name in ("temporal", "combo"):
        prev = np.zeros_like(oh[:, h:]); prev[:, :, 1:] = oh[:, h:, :-1]
        s += np.float32(1.0 if name == "temporal" else w) * prev
    return s


def topk(s, k):
    return masks(np.argsort(-s, -1)[..., :k])


def recall(pred, true):  # share of the 8 true experts present in the prediction
    return float((pred & true).sum(-1).mean() / K)


M = {h: transition(fit, h) for h in HORIZONS}

# choose w on the fit split only
fit_true = fit[:, 1:]
w_fit = {w: recall(topk(scores(fit, "combo", M[1], w), K), fit_true) for w in WEIGHTS}
W = max(w_fit, key=w_fit.get)

res = {"fit_sequences": "0-31", "eval_sequences": "32-63", "cache_capacity": C, "combo_weight": W,
       "combo_weight_fit_recall": w_fit, "per_domain": {}}
PRED = ["random", "temporal", "cross", "combo"]
for d in DOMAINS:
    oh = ev[d]; true = oh[:, 1:]; r = {}
    sc = {p: scores(oh, p, M[1], W) for p in PRED}
    p8 = {p: topk(sc[p], K) for p in PRED}
    for p in PRED:
        r[p] = {"recall@8": recall(p8[p], true), "recall@16": recall(topk(sc[p], 16), true),
                "recall@8_per_layer": [recall(p8[p][:, l], true[:, l]) for l in range(NL - 1)]}
    r["cross_horizon_recall@8"] = {h: recall(topk(scores(oh, "cross", M[h], h=h), K), oh[:, h:]) for h in HORIZONS}
    # cache on layers 1..15 (layer 0 has no previous layer to predict from)
    lru = simulate_lru(true, C)
    assert abs(lru["hit_rate"] - simulate(R[d]["E"][32:, 1:], C, "lru")) < 1e-12, "simulate_lru != simulate(lru)"
    r["cache"] = {"lru": lru, "belady_hit_rate": simulate(R[d]["E"][32:, 1:], C, "belady"),
                  "lru+prefetch_combo": simulate_lru(true, C, p8["combo"]),
                  "lru+prefetch_random": simulate_lru(true, C, p8["random"])}
    res["per_domain"][d] = r
    print(d, {p: round(r[p]["recall@8"], 3) for p in PRED}, {k: v if isinstance(v, float) else v["hit_rate"] for k, v in r["cache"].items()}, flush=True)

mean = lambda f: float(np.mean([f(res["per_domain"][d]) for d in DOMAINS]))
res["mean"] = {p: {"recall@8": mean(lambda r: r[p]["recall@8"]), "recall@16": mean(lambda r: r[p]["recall@16"])} for p in PRED}
res["mean"]["cross_horizon_recall@8"] = {h: mean(lambda r: r["cross_horizon_recall@8"][h]) for h in HORIZONS}
for k in ["lru", "lru+prefetch_combo", "lru+prefetch_random"]:
    res["mean"][k] = {"hit_rate": mean(lambda r: r["cache"][k]["hit_rate"]),
                      "transfers_per_token_layer": mean(lambda r: r["cache"][k]["transfers_per_token_layer"])}
res["mean"]["belady_hit_rate"] = mean(lambda r: r["cache"]["belady_hit_rate"])
json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)
print(json.dumps(res["mean"], indent=1))

# figures
LAB = {"random": "random (control)", "temporal": "previous token, same layer", "cross": "same token, previous layer", "combo": "both"}
fig, ax = plt.subplots(figsize=(7, 3.6))
for i, p in enumerate(PRED):
    y = np.mean([res["per_domain"][d][p]["recall@8_per_layer"] for d in DOMAINS], 0) * 100
    ax.plot(range(1, NL), y, marker="o", color=SERIES[i] if p != "random" else TEXT2, ls="--" if p == "random" else "-", label=LAB[p])
ax.set_xlabel("predicted layer"); ax.set_ylabel("recall@8 (%)"); ax.set_ylim(0, 100)
ax.set_title("Share of the 8 experts guessed before the layer runs, mean of the 6 domains")
ax.legend(fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.18))
save(fig, FIG, "01_recall_per_layer")

fig, ax = plt.subplots(figsize=(7, 3.4))
x = np.arange(len(DOMAINS)); bars = [("lru", "LRU"), ("lru+prefetch_combo", "LRU + prefetch (both)"), ("belady", "Belady (oracle)")]
for i, (k, lab) in enumerate(bars):
    v = [res["per_domain"][d]["cache"]["belady_hit_rate"] if k == "belady" else res["per_domain"][d]["cache"][k]["hit_rate"] for d in DOMAINS]
    ax.bar(x + (i - 1) * 0.27, np.array(v) * 100, 0.25, color=SERIES[[0, 2, 6][i]], label=lab, edgecolor="white", linewidth=1)
ax.set_xticks(x, DOMAINS); ax.set_ylabel("hit rate (%)"); ax.set_ylim(0, 100)
ax.set_title(f"Cache of {C} experts per layer, layers 1-15")
ax.legend(fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.12))
save(fig, FIG, "02_cache_with_prefetch")
