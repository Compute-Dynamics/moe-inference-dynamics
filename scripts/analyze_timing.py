"""Analysis + figures for EXP-005/006/007 from results/batch_scaling/timing_raw.json and roofline."""
import json, os
import numpy as np, pandas as pd
from moedyn.plot import plt, TEXT2, SERIES
from moedyn.stats import boot_ci

for d in ["routing_overhead", "computational_sparsity", "batch_scaling"]: os.makedirs(f"results/{d}", exist_ok=True)
raw = json.load(open("results/batch_scaling/timing_raw.json")); df = pd.DataFrame(raw["rows"])
rf = json.load(open("results/roofline.json"))
df["k"] = df["k"].fillna(8).astype(int)
def ci(sel, col="step_ms"): return boot_ci(df.loc[sel, col].values)

# ---- EXP-005 / 006 ----
b1 = (df.exp == "005_006")
out5, out6 = {}, {}
for method in ["async", "sync"]:
    m = b1 & (df.method == method)
    g = lambda mode, k, model="moe": ci(m & (df["mode"] == mode) & (df.k == k) & (df.model == model))
    L, F, Rn = g("learned", 8), g("fixed", 8), g("random", 8)
    out5[method] = {"learned_ms": L, "fixed_ms": F, "random_ms": Rn,
                    "router_cost_ms": L[0] - F[0], "router_frac": (L[0] - F[0]) / L[0],
                    "random_vs_learned_rel": (Rn[0] - L[0]) / L[0],
                    "top1_ms": g("learned", 1)}
    out6[method] = {"k_sweep_ms": {int(k): g("learned", k) for k in [1, 2, 4, 8, 16, 32, 64]},
                    "dense_olmo2_ms": ci(m & (df.model == "dense")),
                    }
    out6[method]["speedup_k8_vs_k64"] = out6[method]["k_sweep_ms"][64][0] / L[0]
    out6[method]["moe_over_dense_throughput"] = out6[method]["dense_olmo2_ms"][0] / L[0]
# linear fit step_ms = a + b*k (async)
ks = np.array([1, 2, 4, 8, 16, 32, 64]); ms = np.array([out6["async"]["k_sweep_ms"][k][0] for k in ks])
b, a = np.polyfit(ks, ms, 1)
bpe = rf["inputs"]["bytes_per_expert_layer"]
out6["fit_async"] = {"intercept_ms": a, "slope_ms_per_k": b, "implied_GBps_expert_reads": 16 * bpe / (b / 1e3) / 1e9}
json.dump(out5, open("results/routing_overhead/results.json", "w"), indent=1)
json.dump(out6, open("results/computational_sparsity/results.json", "w"), indent=1)

fig, ax = plt.subplots(figsize=(5.5, 3.4))
ax.plot(ks, ms, marker="o", color=SERIES[0], label="OLMoE mesuré (async)")
ax.plot(ks, a + b * ks, color=TEXT2, ls="--", lw=1, label=f"ajustement : {a:.2f} + {b:.3f}·k ms")
d = out6["async"]["dense_olmo2_ms"][0]
ax.axhline(d, color=SERIES[1], lw=1.5, label=f"OLMo-2 1B dense : {d:.1f} ms")
ax.set_xscale("log", base=2); ax.set_xticks(ks); ax.set_xticklabels(ks)
ax.set_xlabel("experts actifs par token (k)"); ax.set_ylabel("ms par token (batch 1)")
ax.set_title("EXP-006 — Coût du decode selon le nombre d'experts actifs"); ax.legend(fontsize=8)
fig.savefig("results/computational_sparsity/k_sweep.png"); plt.close(fig)

# ---- EXP-007 ----
e7 = df[df.exp == "007"]
rows = []
for (model, B, mix), g in e7.groupby(["model", "B", "mix"]):
    r = {"model": model, "B": int(B), "mix": mix, "step_ms": boot_ci(g.step_ms.values), "tok_s": boot_ci(g.tok_s.values)}
    if model == "moe": r["union_per_layer"] = float(g.union_per_layer_mean.mean())
    rows.append(r)
# predictions at ctx ~140 (prompt 128 + ~12 decoded): interpolate roofline formulas directly
inp = rf["inputs"]; E, K, L = 64, 8, 16
def pred(B, n_exp_per_layer, ctx=140):
    return ((inp["shared_bytes"] + B * ctx * inp["kv_bytes_per_ctx_token"]) / (inp["BW_stream_GBps"] * 1e9)
            + L * n_exp_per_layer * bpe / (inp["BW_qmv_expert_GBps"] * 1e9)) * 1e3
for r in rows:
    if r["model"] == "moe":
        r["pred_pairs_ms"] = pred(r["B"], min(K * r["B"], 10**9))
        r["pred_union_uniform_ms"] = pred(r["B"], E * (1 - (1 - K / E) ** r["B"]))
        r["pred_union_measured_ms"] = pred(r["B"], r["union_per_layer"])
json.dump(rows, open("results/batch_scaling/results.json", "w"), indent=1)
t = pd.DataFrame([{**r, "step_ms": r["step_ms"][0], "tok_s": r["tok_s"][0]} for r in rows])
print(t.round(2).to_string())

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for (model, mix), col, lab in [(("moe", "mixed"), SERIES[0], "OLMoE, batch mélangé"), (("moe", "same"), SERIES[2], "OLMoE, batch mono-domaine (code)"),
                               (("dense", "mixed"), SERIES[1], "OLMo-2 1B dense")]:
    s = t[(t.model == model) & (t.mix == mix)].sort_values("B")
    ax[0].plot(s.B, s.tok_s, marker="o", color=col, label=lab)
    ax[1].plot(s.B, s.step_ms, marker="o", color=col, label=lab)
s = t[(t.model == "moe") & (t.mix == "mixed")].sort_values("B")
ax[1].plot(s.B, s.pred_pairs_ms, color=TEXT2, ls="--", lw=1, label="modèle « pairs » (relecture par paire)")
ax[1].plot(s.B, s.pred_union_measured_ms, color=TEXT2, ls=":", lw=1.5, label="modèle « union » (union mesurée)")
for a_ in ax: a_.set_xlabel("batch (séquences décodées en parallèle)"); a_.axvline(32, color="#cccccc", lw=0.8)
ax[0].set_ylabel("tokens/s (total)"); ax[1].set_ylabel("ms par étape"); ax[1].set_ylim(0, max(t.step_ms.max(), 1) * 1.6)
ax[0].legend(fontsize=8); ax[1].legend(fontsize=7)
ax[0].set_title("EXP-007 — Débit selon le batch"); ax[1].set_title("Temps d'étape : mesure vs modèles")
fig.savefig("results/batch_scaling/batch.png"); plt.close(fig)
print(json.dumps(out5, indent=1)); print(json.dumps(out6, indent=1))
