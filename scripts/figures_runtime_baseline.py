"""Runtime Baseline figures and results table from results/runtime_baseline/olmoe.json and results/roofline.json."""
import json
import numpy as np
from moedyn.plot import plt, SERIES, TEXT2, EXP, save

d = json.load(open("results/runtime_baseline/olmoe.json")); rf = json.load(open("results/roofline.json"))
S = d["summary"]; inp = rf["inputs"]
OUT = EXP / "runtime-baseline/figures"
ctx = [128, 512, 1024, 2048]
dec = {m: np.array([S[f"decode|{c}|{m}"] for c in ctx]) for m in ["async", "sync"]}
shared, bpe, kv = inp["shared_bytes"], inp["bytes_per_expert_layer"], inp["kv_bytes_per_ctx_token"]
bw, bwq = inp["BW_stream_GBps"] * 1e9, inp["BW_qmv_expert_GBps"] * 1e9
cc = np.linspace(100, 2100, 50)
ceiling = 1 / ((shared + 128 * bpe + cc * kv) / bw)
qmv = 1 / ((shared + cc * kv) / bw + 128 * bpe / bwq)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(cc, ceiling, color=TEXT2, ls="--", lw=1, label="ceiling: bytes / 136 GB/s")
ax[0].plot(cc, qmv, color=TEXT2, ls=":", lw=1.5, label="model: experts read at 111 GB/s")
for m, col, lab in [("async", SERIES[0], "measured, pipelined"), ("sync", SERIES[1], "measured, synchronous")]:
    v = dec[m]
    ax[0].errorbar(ctx, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], marker="o", color=col, label=lab, capsize=3)
ax[0].set_xlabel("context length (tokens)"); ax[0].set_ylabel("decode throughput (tokens/s)")
ax[0].set_ylim(0, 220); ax[0].legend(fontsize=8); ax[0].set_title("Decode, batch 1")
L = [16, 32, 64, 128, 256, 512, 1024, 2048]
p = np.array([S[f"prefill|{x}|None"] for x in L])
pre = {r["L"]: r for r in rf["prefill"]}
ax[1].plot(L, [pre[x]["tok_s_ceiling"] for x in L], color=TEXT2, ls="--", lw=1, label="ceiling: min(memory, compute)")
ax[1].errorbar(L, p[:, 0], yerr=[p[:, 0] - p[:, 1], p[:, 2] - p[:, 0]], marker="o", color=SERIES[0], label="measured", capsize=3)
ax[1].axvline(inp["ridge_tokens"], color="#cccccc", lw=0.8)
ax[1].text(inp["ridge_tokens"] * 1.08, 150, f"ridge ≈ {inp['ridge_tokens']:.0f} tokens", color=TEXT2, fontsize=8)
ax[1].set_xscale("log", base=2); ax[1].set_xticks(L); ax[1].set_xticklabels(L)
ax[1].set_xlabel("prompt length (tokens)"); ax[1].set_ylabel("prefill throughput (tokens/s)")
ax[1].set_ylim(0, 2300); ax[1].legend(fontsize=8, loc="center right"); ax[1].set_title("Prefill, one sequence")
save(fig, OUT, "01_throughput_vs_roofline")

rows = ["| Phase | Length (tokens) | Method | Median (tok/s) | 95 % CI |", "|---|---|---|---|---|"]
for c in ctx:
    for m in ["async", "sync"]:
        v = S[f"decode|{c}|{m}"]
        rows.append(f"| Decode | {c} | {'pipelined' if m == 'async' else 'synchronous'} | {v[0]:.1f} | [{v[1]:.1f}, {v[2]:.1f}] |")
for x in L:
    v = S[f"prefill|{x}|None"]
    rows.append(f"| Prefill | {x} | — | {v[0]:.0f} | [{v[1]:.0f}, {v[2]:.0f}] |")
open(OUT / "results.md", "w").write("\n".join(rows) + "\n")
ms = 1e3 / dec["async"][:, 0]
slope = np.polyfit(ctx, ms, 1)[0] * 1e3
print("context slope us/token:", round(slope, 3)); print("\n".join(rows))
