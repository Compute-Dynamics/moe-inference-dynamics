"""Capture raw routing (pre-softmax logits + top-8 indices) for EXP-002/003/004.
1) teacher-forced prefill over all domains (6 x 64 x 512 tokens)
2) token-by-token decode replay of 2 seqs/domain -> prefill vs decode agreement (H2c)
3) sampled generation (T=0.8, seed fixed) 8 prompts/domain x 256 tokens -> decode-time routing traces
Outputs Parquet in data/routing/ (not versioned: large) + summary in results/capture/."""
import json, os, time
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from moedyn import OLMOE, routing

os.makedirs("data/routing", exist_ok=True); os.makedirs("results/capture", exist_ok=True)
model, tok = load(OLMOE)
routing.install_patch(model); routing.State.record = True
data = np.load("data/corpus.npz"); DOMS = list(data.keys())
NL = 16

def write(path, recs):
    cols = {k: [] for k in ["domain", "seq", "pos", "layer", "token"]}
    idx_all, lg_all = [], []
    for dom, s, toks, idx, lg in recs:  # idx: (L,T,8) lg: (L,T,64)
        Lyr, T, _ = idx.shape
        cols["domain"] += [dom] * (Lyr * T); cols["seq"] += [s] * (Lyr * T)
        cols["pos"] += list(np.tile(np.arange(T), Lyr)); cols["layer"] += list(np.repeat(np.arange(Lyr), T))
        cols["token"] += list(np.tile(toks, Lyr))
        idx_all.append(idx.reshape(-1, 8).astype(np.int8)); lg_all.append(lg.reshape(-1, 64).astype(np.float16))
    idx_all = np.concatenate(idx_all); lg_all = np.concatenate(lg_all)
    t = pa.table({**{k: pa.array(v) for k, v in cols.items()},
                  "experts": pa.FixedSizeListArray.from_arrays(pa.array(idx_all.reshape(-1)), 8),
                  "logits": pa.FixedSizeListArray.from_arrays(pa.array(lg_all.reshape(-1)), 64)})
    pq.write_table(t, path, compression="zstd")
    return idx_all.shape[0]

summary = {}
# 1) teacher forcing
t0 = time.time(); recs = []; total_acts = 0
for dom in DOMS:
    for s in range(0, 64, 8):
        x = mx.array(data[dom][s:s + 8])
        routing.clear(); routing.begin_step(); y = model(x); routing.end_step()
        lgs = [l.astype(mx.float32) for l in routing.State.logits[0]]; ids = routing.State.indices[0]
        mx.eval(y, lgs, ids)
        ids = np.stack([np.array(i).reshape(8, 512, 8) for i in ids], 1)   # (B, L, T, 8)
        lgs = np.stack([np.array(l).reshape(8, 512, 64) for l in lgs], 1)
        for b in range(8):
            recs.append((dom, s + b, data[dom][s + b], ids[b], lgs[b])); total_acts += ids[b].size
n = write("data/routing/teacher.parquet", recs)
summary["teacher"] = {"rows": n, "activations": total_acts, "expected": 6 * 64 * 512 * 8 * NL,
                      "accounting_ok": total_acts == 6 * 64 * 512 * 8 * NL, "seconds": time.time() - t0}
teacher_idx = {(r[0], r[1]): r[3] for r in recs}
del recs

# 2) decode replay agreement
agree = {}
for dom in DOMS:
    a = []
    for s in [0, 1]:
        cache = make_prompt_cache(model); routing.clear()
        toks = data[dom][s]
        for t in range(512):
            routing.begin_step(); o = model(mx.array(toks[t:t + 1])[None], cache=cache); routing.end_step()
            mx.eval(o, routing.State.indices[-1])
        dec = np.stack([np.stack([np.array(i).reshape(8) for i in st]) for st in routing.State.indices], 1)  # (L,T,8)
        ref = teacher_idx[(dom, s)]
        a.append(np.mean([len(set(dec[l, t]) & set(ref[l, t])) / 8 for l in range(NL) for t in range(512)]))
    agree[dom] = float(np.mean(a))
summary["prefill_vs_decode_topk_agreement"] = agree

# 3) sampled generation
mx.random.seed(7); recs = []
for dom in DOMS:
    for s in range(8):
        prompt = data[dom][s][:64]; cache = make_prompt_cache(model)
        routing.clear(); routing.State.record = False
        o = model(mx.array(prompt)[None], cache=cache)[:, -1]; routing.State.record = True
        y = mx.random.categorical(o / 0.8); out_toks = []
        for t in range(256):
            routing.begin_step(); o = model(y[:, None], cache=cache)[:, -1]; routing.end_step()
            out_toks.append(int(y.item()))
            y = mx.random.categorical(o / 0.8)
        lgs = [[l.astype(mx.float32) for l in st] for st in routing.State.logits]
        mx.eval(lgs)
        ids = np.stack([np.stack([np.array(i).reshape(8) for i in st]) for st in routing.State.indices], 1)
        lg = np.stack([np.stack([np.array(l).reshape(64) for l in st]) for st in lgs], 1)
        recs.append((dom, s, np.array(out_toks), ids, lg))
summary["generated_rows"] = write("data/routing/generated.parquet", recs)
summary["generated_sample"] = {dom: tok.decode(r[2][:60].tolist()) for dom, _, *r in [(x[0], x[1], x[2]) for x in recs[::8]]} if False else \
    {r[0]: tok.decode(r[2][:60].tolist()) for r in recs[::8]}
json.dump(summary, open("results/capture/summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(summary, indent=1, ensure_ascii=False))
