"""EXP-002 (activation), EXP-003 (imbalance), EXP-004 (locality, cache simulation) from raw routing Parquet."""
import json, os
import numpy as np, pyarrow.parquet as pq
from scipy.stats import spearmanr
from moedyn.plot import plt, DCOL, DOMAINS, TEXT2, SEQ_CMAP
from moedyn.stats import entropy_norm, gini, cv, max_over_mean, boot_ci

NL, NE, K = 16, 64, 8
for d in ["results/expert_activation", "results/expert_load_imbalance", "results/expert_temporal_locality"]: os.makedirs(d, exist_ok=True)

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

R = load("data/routing/teacher.parquet")
G = load("data/routing/generated.parquet")
res2, res3, res4 = {}, {}, {}

# ---------------- EXP-002 ----------------
spec = {}  # domain -> (L,64) fraction of domain tokens routed to expert (k=8)
for d in DOMAINS:
    oh = masks(R[d]["E"])                       # (S,L,T,64)
    spec[d] = oh.mean(axis=(0, 2))              # (L,64)
maxspec = {d: spec[d].max(1) for d in DOMAINS}
res2["max_specialization_per_layer"] = {d: maxspec[d].round(4).tolist() for d in DOMAINS}
res2["H2a_layers_code_gt_c4"] = int((maxspec["code"] > maxspec["c4"]).sum())
res2["H2a_layers_arxiv_gt_c4"] = int((maxspec["arxiv"] > maxspec["c4"]).sum())
best = max(((d, l, int(spec[d][l].argmax()), float(spec[d][l].max())) for d in ["code", "arxiv"] for l in range(NL)), key=lambda x: x[3])
res2["H2b_best_code_or_arxiv"] = {"domain": best[0], "layer": best[1], "expert": best[2], "spec": best[3]}
res2["max_spec_any_domain"] = {d: {"layer": int(maxspec[d].argmax()), "spec": float(maxspec[d].max())} for d in DOMAINS}
# co-activation over all teacher tokens
co_med, co_gt50, co_max = [], [], []
allE = np.concatenate([masks(R[d]["E"]).transpose(0, 2, 1, 3).reshape(-1, NL, NE) for d in DOMAINS])  # (N, L, 64)
for l in range(NL):
    X = allE[:, l].astype(np.float32)
    C = X.T @ X; n = np.diag(C).copy(); co = C / np.maximum(n[:, None], 1); np.fill_diagonal(co, np.nan)
    v = co[~np.isnan(co)]
    co_med.append(float(np.median(v))); co_gt50.append(float((v > 0.5).mean())); co_max.append(float(v.max()))
res2["coactivation"] = {"uniform_expectation": 7 / 63, "median_per_layer": co_med, "frac_pairs_gt50_per_layer": co_gt50,
                        "max_per_layer": co_max, "frac_pairs_gt50_overall": float(np.mean(co_gt50))}
# vocabulary specialization (k=1, input token)
vs = []
toks = np.concatenate([R[d]["tok"].reshape(-1) for d in DOMAINS])
for l in range(NL):
    t1 = np.concatenate([R[d]["top1"][:, l].reshape(-1) for d in DOMAINS])
    key = toks.astype(np.int64) * NE + t1
    u, c = np.unique(key, return_counts=True)
    tid = u // NE
    tot = np.bincount(np.searchsorted(np.unique(tid), tid), weights=c)
    utid = np.unique(tid)
    mx_ = np.zeros(len(utid)); np.maximum.at(mx_, np.searchsorted(utid, tid), c)
    keep = tot >= 8
    vs.append(float((mx_[keep] / tot[keep]).mean()))
rho = spearmanr(np.arange(NL), vs)
res2["vocab_spec_k1_per_layer"] = vs; res2["H2e_spearman"] = {"rho": float(rho.statistic), "p": float(rho.pvalue)}
res2["prefill_vs_decode_agreement"] = json.load(open("results/capture/summary.json"))["prefill_vs_decode_topk_agreement"]

fig, axes = plt.subplots(len(DOMAINS), 3, figsize=(11, 9), sharex=True, sharey=True)
for i, d in enumerate(DOMAINS):
    for j, l in enumerate([0, 7, 15]):
        ax = axes[i, j]; ax.bar(np.arange(NE), spec[d][l] * 100, width=0.8, color=DCOL[d])
        ax.axhline(12.5, color=TEXT2, lw=0.8, ls="--"); ax.set_ylim(0, 100)
        if i == 0: ax.set_title(f"Couche {l}")
        if j == 0: ax.set_ylabel(f"{d}\n%")
for ax in axes[-1]: ax.set_xlabel("expert")
fig.suptitle("EXP-002 — Spécialisation par domaine (k=8) ; tirets = uniforme 12,5 %", x=0.01, ha="left")
fig.savefig("results/expert_activation/domain_specialization.png"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
for d in DOMAINS: ax[0].plot(range(NL), np.array(maxspec[d]) * 100, marker="o", color=DCOL[d], label=d)
ax[0].axhline(12.5, color=TEXT2, lw=0.8, ls="--"); ax[0].set_xlabel("couche"); ax[0].set_ylabel("spécialisation max (%)")
ax[0].legend(ncol=3, fontsize=8); ax[0].set_title("Expert le plus sollicité, par domaine")
ax[1].plot(range(NL), np.array(vs) * 100, marker="o", color=DCOL["code"]); ax[1].set_xlabel("couche")
ax[1].set_ylabel("spécialisation vocab. k=1 (%)"); ax[1].set_title(f"Vocabulaire (ρ={rho.statistic:.2f})")
fig.savefig("results/expert_activation/maxspec_vocab.png"); plt.close(fig)

# ---------------- EXP-003 ----------------
metrics = {}
for d in DOMAINS:
    cnt = masks(R[d]["E"]).sum(axis=(0, 2))  # (L,64)
    metrics[d] = {"entropy_norm": [entropy_norm(c) for c in cnt], "gini": [gini(c) for c in cnt],
                  "cv": [cv(c) for c in cnt], "max_over_mean": [max_over_mean(c) for c in cnt]}
res3["per_domain_layer"] = metrics
res3["H3a_c4_layers_maxmean_le2"] = int(sum(x <= 2 for x in metrics["c4"]["max_over_mean"]))
res3["H3a_c4_mean_entropy"] = float(np.mean(metrics["c4"]["entropy_norm"]))
res3["H3b_layers_maxmean_ge3"] = {d: int(sum(x >= 3 for x in metrics[d]["max_over_mean"])) for d in DOMAINS}
# window-level (64 tokens) gini vs corpus gini
win = {}
for d in DOMAINS:
    oh = masks(R[d]["E"])  # S,L,T,64
    S, _, T, _ = oh.shape
    w = oh.reshape(S, NL, T // 64, 64, NE).sum(3)  # S,L,W,64
    gw = np.array([[gini(w[s, l, k]) for k in range(w.shape[2])] for s in range(S) for l in range(NL)]).ravel()
    rng = np.random.default_rng(0)
    perm = oh[:, :, :, :].transpose(1, 0, 2, 3).reshape(NL, S * T, NE)
    perm = perm[:, rng.permutation(S * T)].reshape(NL, S, T // 64, 64, NE).sum(3)
    gnull = np.array([gini(perm[l, s, k]) for l in range(NL) for s in range(S) for k in range(perm.shape[2])])
    win[d] = {"window_gini_median": float(np.median(gw)), "shuffled_null_window_gini_median": float(np.median(gnull)),
              "ratio_vs_null": float(np.median(gw) / np.median(gnull)), "corpus_gini_mean": float(np.mean(metrics[d]["gini"])),
              "ratio": float(np.median(gw) / np.mean(metrics[d]["gini"]))}
res3["H3c_window64"] = win
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
for d in DOMAINS:
    ax[0].plot(range(NL), metrics[d]["max_over_mean"], marker="o", color=DCOL[d], label=d)
    ax[1].plot(range(NL), metrics[d]["entropy_norm"], marker="o", color=DCOL[d], label=d)
ax[0].set_ylabel("max / moyenne"); ax[1].set_ylabel("entropie normalisée")
for a in ax: a.set_xlabel("couche")
ax[0].legend(ncol=3, fontsize=8); ax[0].set_title("EXP-003 — Charge de l'expert le plus chargé"); ax[1].set_title("Uniformité de la charge (1 = parfait)")
fig.savefig("results/expert_load_imbalance/imbalance.png"); plt.close(fig)

# ---------------- EXP-004 ----------------
def overlap(E):  # (S,L,T,8) -> mean |S_t ∩ S_{t-1}|/8
    oh = masks(E); return float((oh[:, :, 1:] & oh[:, :, :-1]).sum(-1).mean() / K)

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
        score = {"lru": last, "lfu": freq + last * 1e-6, "belady": -nxt[:, :, t] if policy == "belady" else None}[policy]
        cand = np.where(cache & ~st, score, -np.inf)
        keep = np.argsort(-cand, axis=-1)[..., : C - K]
        newc = st.copy()
        valid = np.take_along_axis(cand, keep, -1) > -np.inf
        np.put_along_axis(newc, keep, valid | np.take_along_axis(newc, keep, -1), -1)
        cache = newc
    return float(hits / oh.sum())

CAPS = [8, 12, 16, 24, 32, 48]
glob = sum(masks(R[d]["E"]).sum(axis=(0, 2)) for d in DOMAINS)  # (L,64) global profile
def static_set(C):
    s = np.zeros((NL, NE), bool); np.put_along_axis(s, np.argsort(-glob, 1)[:, :C], True, 1); return s
curves = {}
for src_name, src in [("teacher", R), ("generated", G)]:
    curves[src_name] = {}
    for d in DOMAINS:
        E = src[d]["E"][:16] if src_name == "teacher" else src[d]["E"]
        curves[src_name][d] = {"overlap_prev": overlap(src[d]["E"])}
        for pol in ["lru", "lfu", "belady", "static"]:
            curves[src_name][d][pol] = [simulate(E, C, pol, static_set(C)) for C in CAPS]
        print(src_name, d, curves[src_name][d], flush=True)
res4 = {"capacities_per_layer": CAPS, "random_baseline": [c / NE for c in CAPS], "curves": curves,
        "note": "teacher: 16 seqs x 512 tokens per domain; generated: 8 x 256 sampled (T=0.8). Cache reset per sequence (cold misses counted)."}
# reuse distance distribution (tokens since previous use of same expert, same layer)
rd = {}
for d in DOMAINS:
    oh = masks(R[d]["E"][:16]); S, L, T, _ = oh.shape
    lastu = np.full((S, L, NE), -1); dists = []
    for t in range(T):
        st = oh[:, :, t]; prev = lastu[st]; dists.append(t - prev[prev >= 0]); lastu[st] = t
    dists = np.concatenate(dists)
    rd[d] = {"p_reuse_within_1": float((dists <= 1).mean()), "p_within_4": float((dists <= 4).mean()),
             "p_within_16": float((dists <= 16).mean()), "median": float(np.median(dists))}
res4["reuse_distance_tokens"] = rd

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for ax, src_name in zip(axes, ["teacher", "generated"]):
    for d in DOMAINS:
        ax.plot(CAPS, np.array(curves[src_name][d]["lru"]) * 100, marker="o", color=DCOL[d], label=d)
    ax.plot(CAPS, np.array(CAPS) / NE * 100, color=TEXT2, ls="--", lw=1, label="hasard C/64")
    ax.set_xlabel("capacité du cache (experts par couche)"); ax.set_title(f"LRU — {'texte réel' if src_name=='teacher' else 'texte généré'}")
axes[0].set_ylabel("taux de succès (%)"); axes[0].legend(ncol=2, fontsize=8)
fig.savefig("results/expert_temporal_locality/lru_hit_curves.png"); plt.close(fig)
fig, ax = plt.subplots(figsize=(5.5, 3.4))
pc = {"lru": "#257de0", "lfu": "#f47230", "belady": "#00b894", "static": "#6a4ce2"}
for pol in pc:
    m = np.mean([curves["teacher"][d][pol] for d in DOMAINS], 0)
    ax.plot(CAPS, m * 100, marker="o", color=pc[pol], label=pol)
ax.plot(CAPS, np.array(CAPS) / NE * 100, color=TEXT2, ls="--", lw=1, label="hasard")
ax.set_xlabel("capacité (experts par couche)"); ax.set_ylabel("taux de succès (%)"); ax.legend(fontsize=8)
ax.set_title("EXP-004 — Politiques de cache (moyenne des 6 domaines)")
fig.savefig("results/expert_temporal_locality/policies.png"); plt.close(fig)

json.dump(res2, open("results/expert_activation/results.json", "w"), indent=1)
json.dump(res3, open("results/expert_load_imbalance/results.json", "w"), indent=1)
json.dump(res4, open("results/expert_temporal_locality/simulation.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res2.items() if k not in ["max_specialization_per_layer"]}, indent=1))
print(json.dumps({k: v for k, v in res3.items() if k != "per_domain_layer"}, indent=1))
print(json.dumps(rd, indent=1))
