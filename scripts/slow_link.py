"""EXP-010 parts B-E (simulation, no timing): speculative router predictions, eviction policies, budget split
across layers, and time per token as a function of r = expert transfer time / layer compute time.
Pre-registered in docs/preregistration_exp010.md. Fit on sequences 0-31 of each domain, evaluate on 32-63."""
import json, os
import numpy as np
from moedyn.plot import plt, DOMAINS, SERIES, TEXT2, EXP, save
from moedyn.traces import NL, NE, K, load, masks, simulate, simulate_lru, simulate_time, transition

OUT, FIG = "results/slow_link", EXP / "slow-link/figures"
os.makedirs(OUT, exist_ok=True)
C, HORIZONS, NS, WEIGHTS = 16, [1, 2], [2, 4, 8], [0.25, 0.5, 1, 2, 4]
RS = np.array([0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10])
PRE_RS = [0.03, 0.1, 0.3, 1, 3, 10]
BUDGET_C = [8, 12, 16, 24, 32, 48, 64]
rng = np.random.default_rng(2025)

R = load("data/routing/teacher.parquet"); G = np.load("data/routing/gate_pred.npz")
SPLIT = {"fit": slice(0, 32), "eval": slice(32, 64)}
E = {sp: {d: R[d]["E"][sl] for d in DOMAINS} for sp, sl in SPLIT.items()}
OH = {sp: {d: masks(E[sp][d]) for d in DOMAINS} for sp in SPLIT}
fit_all = np.concatenate([OH["fit"][d] for d in DOMAINS])


# ---------- part B: predictors, as ranked top-16 lists indexed by target layer (-1 where none) ----------
def ranked_gate(sp, d, h):
    return G[f"{d}_idx"][SPLIT[sp], HORIZONS.index(h)].astype(np.int16)


def ranked_combo(oh, M, w, h):
    """Transition table (EXP-009 `cross`) plus w x previous token at the target layer."""
    S, L, T, _ = oh.shape
    s = rng.random((S, L - h, T, NE), dtype=np.float32) * 1e-6 + oh[:, : L - h].astype(np.float32) @ M.astype(np.float32)[None]
    prev = np.zeros_like(oh[:, h:]); prev[:, :, 1:] = oh[:, h:, :-1]
    s += np.float32(w) * prev
    out = np.full((S, L, T, 16), -1, np.int16); out[:, h:] = np.argsort(-s, -1)[..., :16]
    return out


def recall(rank, oh, k, h, per_layer=False):
    hit = np.take_along_axis(oh[:, h:], rank[:, h:, :, :k], -1).sum(-1) / K   # (S, L-h, T)
    return hit.mean((0, 2)).tolist() if per_layer else float(hit.mean())


M = {h: transition(fit_all, h) for h in HORIZONS}
W = {h: max(WEIGHTS, key=lambda w: recall(ranked_combo(fit_all, M[h], w, h), fit_all, K, h)) for h in HORIZONS}
PRED = {sp: {d: {("gate", h): ranked_gate(sp, d, h) for h in HORIZONS} |
                {("combo", h): ranked_combo(OH[sp][d], M[h], W[h], h) for h in HORIZONS} |
                {("cross", h): ranked_combo(OH[sp][d], M[h], 0.0, h) for h in HORIZONS} for d in DOMAINS} for sp in SPLIT}

res = {"fit_sequences": "0-31", "eval_sequences": "32-63", "cache_capacity": C, "combo_weight": W, "r_grid": RS.tolist()}
mean = lambda f: float(np.mean([f(d) for d in DOMAINS]))
res["B_predictors"] = {f"{p}_h{h}": {
    "recall@8": mean(lambda d: recall(PRED["eval"][d][(p, h)], OH["eval"][d], K, h)),
    "recall@16": mean(lambda d: recall(PRED["eval"][d][(p, h)], OH["eval"][d], 16, h)),
    "recall@8_per_layer": np.mean([recall(PRED["eval"][d][(p, h)], OH["eval"][d], K, h, True) for d in DOMAINS], 0).tolist(),
    "recall@8_per_domain": {d: recall(PRED["eval"][d][(p, h)], OH["eval"][d], K, h) for d in DOMAINS}}
    for p in ["cross", "combo", "gate"] for h in HORIZONS}
print("B", {k: round(v["recall@8"], 3) for k, v in res["B_predictors"].items()}, flush=True)

# ---------- part C: eviction policies at C = 16, all 16 layers ----------
prior = fit_all.mean((0, 2))                                                   # (L, 64) selection frequency
grid = [(dc, pw) for dc in [0.5, 0.8, 0.9, 0.95, 0.99] for pw in [0, 0.5, 1, 2]]
fit_aware = {g: mean(lambda d: simulate(E["fit"][d], C, "aware", decay=g[0], prior=prior, prior_w=g[1])) for g in grid}
DC, PW = max(fit_aware, key=fit_aware.get)
pol = {d: {"lru": simulate(E["eval"][d], C, "lru"), "lfu": simulate(E["eval"][d], C, "lfu"),
           "aware": simulate(E["eval"][d], C, "aware", decay=DC, prior=prior, prior_w=PW),
           "belady": simulate(E["eval"][d], C, "belady")} for d in DOMAINS}
res["C_policies"] = {"aware_decay": DC, "aware_prior_weight": PW,
                     "aware_fit_grid": {f"{a}_{b}": v for (a, b), v in fit_aware.items()},
                     "mean": {p: mean(lambda d: pol[d][p]) for p in pol[DOMAINS[0]]}, "per_domain": pol}
assert all(pol[d][p] <= pol[d]["belady"] + 1e-12 for d in DOMAINS for p in pol[d]), "a policy beats Belady"
print("C", res["C_policies"]["mean"], (DC, PW), flush=True)

# ---------- part D: 256 slots split across layers by LRU miss-ratio curves (fit), scored on eval ----------
CS = list(range(8, 65, 4))
mrc = {sp: {c: np.mean([simulate(E[sp][d], c, "lru", per_layer=True) for d in DOMAINS], 0) for c in CS} for sp in SPLIT}
alloc = np.full(NL, 8)
while alloc.sum() < NL * C:
    gain = [mrc["fit"][a + 4][l] - mrc["fit"][a][l] if a < 64 else -1 for l, a in enumerate(alloc)]
    alloc[int(np.argmax(gain))] += 4
score = lambda sp, al: float(np.mean([mrc[sp][a][l] for l, a in enumerate(al)]))
res["D_layer_budget"] = {"slots": int(NL * C), "mrc_allocation": alloc.tolist(),
                         "uniform_eval": score("eval", [C] * NL), "mrc_eval": score("eval", alloc),
                         "uniform_fit": score("fit", [C] * NL), "mrc_fit": score("fit", alloc),
                         "lru_hit_rate_per_layer_eval": {c: mrc["eval"][c].tolist() for c in CS}}
print("D", alloc.tolist(), res["D_layer_budget"]["uniform_eval"], res["D_layer_budget"]["mrc_eval"], flush=True)


# ---------- part E: time per token against r ----------
def run_time(sp, cfg, c=C):
    """cfg = None (no prefetch) or (predictor, h, n, candidates): transfer the n best non-resident experts among
    the top `candidates` of the ranking (pre-registered: candidates = 16; EXP-009 style: candidates = n)."""
    out = []
    for d in DOMAINS:
        if cfg is None:
            out.append(simulate_time(OH[sp][d], c, RS))
        else:
            p, h, n, cand = cfg
            out.append(simulate_time(OH[sp][d], c, RS, PRED[sp][d][(p, h)][..., :cand], n, h))
    return {"slowdown": np.mean([o["slowdown"] for o in out], 0).tolist(),
            "hit_rate": float(np.mean([o["hit_rate"] for o in out])),
            "transfers_per_token_layer": float(np.mean([o["transfers_per_token_layer"] for o in out]))}


# validation: the timing simulator reproduces the cache simulators
for d in DOMAINS[:2]:
    oh, Ed = OH["eval"][d], E["eval"][d]
    a = simulate_time(oh, C, RS); miss = 1 - simulate(Ed, C, "lru")
    assert abs(a["hit_rate"] - (1 - miss)) < 1e-12 and np.allclose(a["slowdown"], 1 + RS * miss * K, rtol=0, atol=1e-9)
    rk = PRED["eval"][d][("combo", 1)][..., :K]
    pf = np.zeros_like(oh); np.put_along_axis(pf[:, 1:], rk[:, 1:], True, -1)
    want = (simulate_lru(oh[:, 1:], C, pf[:, 1:])["hit_rate"] * (NL - 1) + simulate(Ed[:, :1], C, "lru")) / NL
    assert abs(simulate_time(oh, C, RS, rk, K, 1)["hit_rate"] - want) < 1e-12, "timing sim != simulate_lru"

CFGS = [None] + [(p, h, n, cand) for p in ["gate", "combo"] for h in HORIZONS for n in NS for cand in sorted({16, n})]
key = lambda cfg: "none" if cfg is None else f"{cfg[0]}_h{cfg[1]}_n{cfg[2]}_of{cfg[3]}"
TIME = {sp: {key(cfg): run_time(sp, cfg) for cfg in CFGS} for sp in SPLIT}
for k, v in TIME["eval"].items():
    print("E", k, round(v["hit_rate"], 3), round(v["transfers_per_token_layer"], 2), np.round(np.array(v["slowdown"])[[4, 9, 14]], 2), flush=True)

# lower bound: every transfer hidden behind compute, Belady misses
bel = mean(lambda d: simulate(E["eval"][d], C, "belady"))
lower = np.maximum(1, (1 - bel) * K * RS)


def best_prefetch(sp, candidates):
    """Per r, the prefetch configuration with the lowest slowdown on split sp."""
    ks = [k for k in TIME[sp] if k != "none" and k.endswith(tuple(f"of{c}" for c in candidates))]
    return [min(ks, key=lambda k: TIME[sp][k]["slowdown"][i]) for i in range(len(RS))]


def break_even(curve, base):
    """Smallest r (log-interpolated) where prefetch stops beating no prefetch; None if it never does / always does."""
    diff = np.array(curve) - np.array(base)
    if diff[0] >= 0:
        return None
    for i in range(1, len(RS)):
        if diff[i] >= 0:
            f = -diff[i - 1] / (diff[i] - diff[i - 1])
            return float(np.exp(np.log(RS[i - 1]) + f * (np.log(RS[i]) - np.log(RS[i - 1]))))
    return float("inf")


base = TIME["eval"]["none"]["slowdown"]
pred_best = max(["gate", "combo"], key=lambda p: mean(lambda d: recall(PRED["fit"][d][(p, 1)], OH["fit"][d], K, 1)))
r_star = {k: break_even(v["slowdown"], base) for k, v in TIME["eval"].items() if k != "none"}
chosen = best_prefetch("fit", [16, 2, 4, 8])                                    # chosen on fit, scored on eval
res["E_time"] = {"time": TIME, "lower_bound_slowdown": lower.tolist(), "belady_hit_rate": bel,
                 "predictor_chosen_on_fit": pred_best,
                 "r_star_n8": {h: r_star[f"{pred_best}_h{h}_n8_of16"] for h in HORIZONS},
                 "r_star_all": r_star, "best_config_per_r_fit": chosen,
                 "best_slowdown_per_r_eval": [TIME["eval"][k]["slowdown"][i] for i, k in enumerate(chosen)]}
print("E r*", res["E_time"]["r_star_n8"], flush=True)

# ---------- part F (replaces H5): slowdown against total budget ----------
cfg16 = chosen[list(RS).index(1)]
cfg = None if cfg16 == "none" else next(c for c in CFGS if key(c) == cfg16)
res["F_budget"] = {"config": cfg16, "per_layer_capacity": BUDGET_C, "slots": [c * NL for c in BUDGET_C],
                   "lru": {c: run_time("eval", None, c)["slowdown"] for c in BUDGET_C},
                   "prefetch": {c: run_time("eval", cfg, c)["slowdown"] for c in BUDGET_C}}
json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)

# ---------- figures ----------
LAB = {"cross": "transition table (EXP-009)", "combo": "transition table + previous token", "gate": "next router on current state"}
fig, ax = plt.subplots(figsize=(7, 3.6))
for i, p in enumerate(["cross", "combo", "gate"]):
    for h, ls in zip(HORIZONS, ["-", "--"]):
        y = np.array(res["B_predictors"][f"{p}_h{h}"]["recall@8_per_layer"]) * 100
        ax.plot(range(h, NL), y, marker="o" if h == 1 else None, ls=ls, color=SERIES[i], label=f"{LAB[p]}, l+{h}")
ax.axhline(12.5, color=TEXT2, ls=":", lw=1); ax.text(NL - 1, 14, "random", color=TEXT2, ha="right", fontsize=8)
ax.set_xlabel("predicted layer"); ax.set_ylabel("recall@8 (%)"); ax.set_ylim(0, 100)
ax.set_title("Share of the 8 experts guessed before the layer runs (evaluation split)")
ax.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.18))
save(fig, FIG, "01_predictors")

fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(RS, base, color=TEXT2, marker="o", label="LRU, no prefetch")
for i, (k, lab) in enumerate([(f"{pred_best}_h1_n8_of16", "prefetch 8 new (pre-registered)"),
                              (f"{pred_best}_h1_n8_of8", "prefetch missing among top 8"),
                              (f"{pred_best}_h1_n2_of2", "prefetch missing among top 2")]):
    ax.plot(RS, TIME["eval"][k]["slowdown"], color=SERIES[i], marker="o", ms=3, label=lab)
ax.plot(RS, lower, color=SERIES[6], ls="--", label="lower bound (Belady, fully hidden)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("r = expert transfer time / layer compute time"); ax.set_ylabel("slowdown vs all in memory")
ax.set_title(f"Time per token, 16 experts per layer, predictor '{pred_best}' one layer ahead")
ax.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.16))
save(fig, FIG, "02_slowdown_vs_r")

fig, ax = plt.subplots(figsize=(7, 3.6))
for i, r in enumerate([0.3, 1, 3]):
    j = list(RS).index(r)
    ax.plot(res["F_budget"]["slots"], [res["F_budget"]["lru"][c][j] for c in BUDGET_C], color=SERIES[i], ls="--", marker="o", ms=3, label=f"LRU, r={r}")
    ax.plot(res["F_budget"]["slots"], [res["F_budget"]["prefetch"][c][j] for c in BUDGET_C], color=SERIES[i], marker="o", ms=3, label=f"best at r=1 ({cfg16}), r={r}")
ax.set_yscale("log"); ax.set_xlabel("expert slots in fast memory (1024 = whole model)"); ax.set_ylabel("slowdown")
ax.set_title("Slowdown against memory budget")
ax.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.16))
save(fig, FIG, "03_slowdown_vs_budget")
print(json.dumps({k: res[k] for k in ["combo_weight"]} | {"C": res["C_policies"]["mean"], "D": [res["D_layer_budget"][k] for k in ["uniform_eval", "mrc_eval"]],
                  "r_star": res["E_time"]["r_star_n8"], "F_cfg": cfg16}, indent=1))
