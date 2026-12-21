"""EXP-008: decode throughput under concurrent load. Hogs run as separate processes and report their own throughput."""
import json, os, random, subprocess, sys, time, signal
import numpy as np
import mlx.core as mx
from mlx_lm import load
from moedyn import OLMOE, timing
from moedyn.stats import boot_ci
from moedyn.sysmon import Monitor, require_ac

require_ac()

HOG = {
 "gpu": "import mlx.core as mx,time,sys\na=mx.random.normal((4096,4096)).astype(mx.float16);n=0;t=time.time()\nwhile True:\n  mx.eval(a@a);n+=1\n  if time.time()-t>2: print('TFLOPs',n*2*4096**3/(time.time()-t)/1e12,flush=True);n=0;t=time.time()",
 "cpu_mem": "import numpy as np,time\na=np.ones(64*2**20,np.float32);b=np.empty_like(a);n=0;t=time.time()\nwhile True:\n  np.copyto(b,a);n+=1\n  if time.time()-t>2: print('GBps',n*2*a.nbytes/(time.time()-t)/1e9,flush=True);n=0;t=time.time()",
 "cpu_compute": "import time\nx=0;n=0;t=time.time()\nwhile True:\n  for i in range(100000): x=(x*1103515245+12345)&0xffffffff\n  n+=1\n  if time.time()-t>2: print('Mops',n*0.1/(time.time()-t),flush=True);n=0;t=time.time()",
}
NPROC = {"gpu": 1, "cpu_mem": 6, "cpu_compute": 6}
model, _ = load(OLMOE)
data = np.load("data/corpus.npz")

def decode_tps(rep):
    p = mx.array(data["wiki_en"][rep % 64][:128])[None]
    last, cache, _ = timing.prefill(model, p)
    _, ts = timing.decode(model, last, cache, 96, method="async")
    g = np.diff([0] + ts)[4:] / 1e9
    return float(len(g) / g.sum())

def with_hog(kind, rep):
    procs = []
    if kind != "none":
        for _ in range(NPROC[kind]):
            procs.append(subprocess.Popen([sys.executable, "-c", HOG[kind]], stdout=subprocess.PIPE, text=True))
        time.sleep(3.0)
    tps = decode_tps(rep)
    hog_rate = []
    for p in procs:
        p.send_signal(signal.SIGTERM)
        out = p.communicate()[0].split()
        hog_rate.append(float(out[-1]) if len(out) >= 2 else None)
    return tps, hog_rate

decode_tps(0)
conds = ["none", "gpu", "cpu_mem", "cpu_compute"]
rows = []; rng = random.Random(8)
with Monitor() as mon:
    for rep in range(6):
        order = conds[:]; rng.shuffle(order)
        for c in order:
            tps, hr = with_hog(c, rep); rows.append({"cond": c, "rep": rep, "tok_s": tps, "hog_rates": hr})
            print(c, rep, round(tps, 1), hr, flush=True)
# hogs alone (their solo throughput, for context)
solo = {}
for k in ["gpu", "cpu_mem"]:
    ps = [subprocess.Popen([sys.executable, "-c", HOG[k]], stdout=subprocess.PIPE, text=True) for _ in range(NPROC[k])]
    time.sleep(7); [p.send_signal(signal.SIGTERM) for p in ps]
    solo[k] = [float(p.communicate()[0].split()[-1]) for p in ps]
summ = {c: boot_ci([r["tok_s"] for r in rows if r["cond"] == c]) for c in conds}
base = summ["none"][0]
res = {"summary": summ, "drop_vs_none": {c: 1 - summ[c][0] / base for c in conds}, "hogs_solo": solo,
       "rows": rows, "sysmon": mon.summary(), "samples": mon.samples}
os.makedirs("results/workload_interference", exist_ok=True)
json.dump(res, open("results/workload_interference/results.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k in ["summary", "drop_vs_none", "hogs_solo"]}, indent=1))
