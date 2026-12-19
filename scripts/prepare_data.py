"""Build fixed per-domain token sequences (packed docs, EOS-separated). Output: data/corpus.npz + data/manifest.json."""
import json, hashlib, itertools
import numpy as np
from datasets import load_dataset
from mlx_lm.utils import load_tokenizer
from huggingface_hub import snapshot_download

N_SEQ, SEQ_LEN = 64, 512
SOURCES = {
    "code":    ("codeparrot/codeparrot-clean-valid", None, "train", lambda r: r["content"]),
    "arxiv":   ("ccdv/arxiv-summarization", None, "test", lambda r: r["article"]),
    "math":    ("EleutherAI/hendrycks_math", "algebra", "test", lambda r: r["problem"] + "\n\nSolution: " + r["solution"]),
    "wiki_en": ("wikimedia/wikipedia", "20231101.en", "train", lambda r: r["text"]),
    "c4":      ("allenai/c4", "en", "validation", lambda r: r["text"]),
    "wiki_fr": ("wikimedia/wikipedia", "20231101.fr", "train", lambda r: r["text"]),
}
tok = load_tokenizer(snapshot_download("mlx-community/OLMoE-1B-7B-0125-4bit"))
eos = tok.eos_token_id
out, manifest = {}, {}
for dom, (name, cfg, split, get) in SOURCES.items():
    ds = load_dataset(name, cfg, split=split, streaming=True)
    ds = ds.shuffle(seed=1234, buffer_size=2000)
    buf, ndocs = [], 0
    for r in ds:
        t = get(r)
        if not t or len(t) < 200: continue
        buf.extend(tok.encode(t)[: SEQ_LEN] + [eos]); ndocs += 1  # cap doc length so one doc doesn't fill everything
        if len(buf) >= N_SEQ * SEQ_LEN: break
    arr = np.array(buf[: N_SEQ * SEQ_LEN], dtype=np.int32).reshape(N_SEQ, SEQ_LEN)
    out[dom] = arr
    manifest[dom] = {"dataset": name, "config": cfg, "split": split, "docs": ndocs,
                     "sha256": hashlib.sha256(arr.tobytes()).hexdigest()[:16]}
    print(dom, manifest[dom], flush=True)
import os; os.makedirs("data", exist_ok=True)
np.savez("data/corpus.npz", **out)
json.dump({"n_seq": N_SEQ, "seq_len": SEQ_LEN, "shuffle_seed": 1234, "domains": manifest}, open("results/corpus_manifest.json", "w"), indent=1)
