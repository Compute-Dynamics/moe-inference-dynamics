"""EXP-010 part A (H10a): throughput of the expert link on this Mac. Random pread of 1, 2, 4 and 8 expert blocks
with F_NOCACHE (page cache bypassed), from 1, 2, 4 and 8 concurrent readers. Derives r = expert transfer time /
layer compute time. Needs AC power. Uses the expert file of scripts.expert_cache_ssd (written there if absent)."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from moedyn import offload
from moedyn.sysmon import require_ac

require_ac()
PATH = sys.argv[1] if len(sys.argv) > 1 else "data/experts.bin"
READS = int(os.environ.get("LINK_READS", 200))
BLOCK, LAYER_MS = 3_538_944, 6.23 / 16             # expert bytes; layer compute time (160.5 tokens/s / 16 layers)
if not os.path.exists(PATH):
    from mlx_lm import load
    from moedyn import OLMOE
    offload.write_expert_file(load(OLMOE)[0], PATH)
n_blocks = os.path.getsize(PATH) // BLOCK
fd = offload._nocache_fd(PATH, os.O_RDONLY)
rng = np.random.default_rng(0)


def cell(size, readers):
    offs = rng.integers(0, n_blocks - size, READS) * BLOCK
    lat = np.zeros(READS)

    def one(i):
        t0 = time.perf_counter(); os.pread(fd, size * BLOCK, int(offs[i])); lat[i] = time.perf_counter() - t0

    t0 = time.perf_counter()
    with ThreadPoolExecutor(readers) as ex:
        list(ex.map(one, range(READS)))
    wall = time.perf_counter() - t0
    gbps = READS * size * BLOCK / wall / 1e9
    return {"blocks": size, "readers": readers, "reads": READS, "GBps": gbps,
            "latency_ms_median": float(np.median(lat) * 1e3), "latency_ms_p95": float(np.percentile(lat, 95) * 1e3),
            "r": BLOCK / (gbps * 1e9) * 1e3 / LAYER_MS}


rows = [cell(s, k) for s in [1, 2, 4, 8] for k in [1, 2, 4, 8]]
for r in rows:
    print(r["blocks"], r["readers"], round(r["GBps"], 2), "GB/s  r =", round(r["r"], 2), flush=True)
os.makedirs("results/slow_link", exist_ok=True)
json.dump({"path_blocks": int(n_blocks), "block_bytes": BLOCK, "layer_ms": LAYER_MS, "rows": rows},
          open("results/slow_link/link.json" if len(sys.argv) == 1 else "/tmp/link_test.json", "w"), indent=1)
