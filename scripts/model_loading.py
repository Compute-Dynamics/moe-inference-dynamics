"""Model Loading: time and memory of loading the model, split by phase.

Each run happens in a fresh Python process, so nothing carries over from a previous load inside MLX.
The OS file cache, however, does carry over between processes. Without `--purge` (needs passwordless sudo)
there is no way to know whether the weights came from the SSD or from the file cache: the read rate alone
does not tell (observed: ~3-5 GB/s even on back-to-back runs, so the copy into MLX buffers may be the limit).

Phases (all with the model path resolved locally, no network):
  build_s      load_model(lazy=True): read config, create the modules, map the .safetensors files (no weight bytes copied)
  weights_s    mx.eval(model.parameters()): the 3.9 GB of weights are actually read into memory
  tokenizer_s  load_tokenizer
Memory after loading:
  mlx_active_GB   memory held by MLX arrays (weights + buffers), mx.get_active_memory()
  mlx_peak_GB     peak MLX memory during loading, mx.get_peak_memory()
  rss_GB          resident memory of the whole process as seen by the OS (Python, libraries, tokenizer included)

Usage: uv run python -m scripts.model_loading [--runs 5] [--model <repo or path>] [--purge]
  --purge runs `sudo -n purge` before each run to empty the OS file cache (cold load).
          Without passwordless sudo it is skipped and reported.
"""
import argparse, json, os, subprocess, sys, time

OUT = "results/model_loading"


def child(model):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import mlx.core as mx
    from mlx_lm.utils import hf_repo_to_path, load_model, load_tokenizer
    from pathlib import Path

    path = Path(model) if Path(model).exists() else hf_repo_to_path(model)
    weight_bytes = sum(f.stat().st_size for f in path.glob("model*.safetensors"))
    mx.reset_peak_memory()

    t0 = time.perf_counter()
    m, config = load_model(path, lazy=True)
    t1 = time.perf_counter()
    mx.eval(m.parameters())
    t2 = time.perf_counter()
    load_tokenizer(path, eos_token_ids=config.get("eos_token_id"))
    t3 = time.perf_counter()

    rss_kb = int(subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout.strip())
    print(json.dumps({
        "build_s": t1 - t0, "weights_s": t2 - t1, "tokenizer_s": t3 - t2, "total_s": t3 - t0,
        "weight_file_GB": weight_bytes / 1e9, "read_GBps": weight_bytes / (t2 - t1) / 1e9,
        "mlx_active_GB": mx.get_active_memory() / 1e9, "mlx_peak_GB": mx.get_peak_memory() / 1e9,
        "rss_GB": rss_kb * 1024 / 1e9,
    }))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--model", default=None)
    ap.add_argument("--purge", action="store_true")
    ap.add_argument("--child", action="store_true")
    a = ap.parse_args()
    from moedyn import OLMOE
    model = a.model or OLMOE
    if a.child:
        return child(model)

    import numpy as np
    from moedyn.sysmon import power_source

    can_purge = subprocess.run("sudo -n true", shell=True, capture_output=True).returncode == 0
    rows = []
    for i in range(a.runs):
        purged = False
        if a.purge and can_purge:
            purged = subprocess.run("sudo -n purge", shell=True).returncode == 0
        r = subprocess.run([sys.executable, "-m", "scripts.model_loading", "--child", "--model", model],
                           capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(r.stderr)
        row = json.loads(r.stdout.strip().splitlines()[-1])
        row.update(run=i, purged=purged, power=power_source(), t=time.time())
        rows.append(row)
        print(f"run {i}: total {row['total_s']:.2f}s (build {row['build_s']:.2f}, weights {row['weights_s']:.2f}, "
              f"tokenizer {row['tokenizer_s']:.2f}) read {row['read_GBps']:.1f} GB/s; "
              f"MLX {row['mlx_active_GB']:.2f} GB, RSS {row['rss_GB']:.2f} GB", flush=True)

    keys = ["build_s", "weights_s", "tokenizer_s", "total_s", "read_GBps", "mlx_active_GB", "mlx_peak_GB", "rss_GB"]
    summary = {k: {"median": float(np.median([r[k] for r in rows])), "min": float(min(r[k] for r in rows)),
                   "max": float(max(r[k] for r in rows))} for k in keys}
    os.makedirs(OUT, exist_ok=True)
    json.dump({"model": model, "purge_requested": a.purge, "purge_available": can_purge,
               "summary": summary, "rows": rows}, open(f"{OUT}/results.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    if a.purge and not can_purge:
        print("NOTE: --purge requested but sudo needs a password; all runs may be warm (file cache).")


if __name__ == "__main__":
    main()
