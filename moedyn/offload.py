"""Real expert cache for EXP-004/H4c: expert weights live in a file on the SSD (read with F_NOCACHE, bypassing
the page cache); each layer keeps C experts resident in unified memory, LRU eviction. Decode batch 1 only.
The router decision must be materialized per layer (it decides what to fetch) — inherent to offloading."""
import fcntl, os, time
from collections import OrderedDict
import numpy as np
import mlx.core as mx
from mlx_lm.models import olmoe
from mlx_lm.models.activations import swiglu

PARTS = [(p, k) for p in ["gate_proj", "up_proj", "down_proj"] for k in ["weight", "scales", "biases"]]


def _nocache_fd(path, flags):
    fd = os.open(path, flags, 0o644); fcntl.fcntl(fd, fcntl.F_NOCACHE, 1); return fd


def write_expert_file(model, path):
    """Layout: [layer][expert] blocks; each block = 9 tensors concatenated in PARTS order."""
    meta = []
    fd = _nocache_fd(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    off = 0
    for l, layer in enumerate(model.layers):
        sw = layer.mlp.switch_mlp
        arrs = [np.array(getattr(sw, p)[k]) for p, k in PARTS]
        if l == 0:
            meta = [(a.shape[1:], a.dtype.str) for a in arrs]
        for e in range(arrs[0].shape[0]):
            blob = b"".join(a[e].tobytes() for a in arrs)
            os.pwrite(fd, blob, off); off += len(blob)
    os.close(fd)
    return meta, off


class ExpertStore:
    def __init__(self, path, meta, n_experts=64, capacity=16):
        self.fd = _nocache_fd(path, os.O_RDONLY)
        self.meta = meta
        self.sizes = [int(np.prod(s)) * np.dtype(d).itemsize for s, d in meta]
        self.block = sum(self.sizes); self.E = n_experts; self.C = capacity
        self.cache = {}  # layer -> OrderedDict(expert -> tensors)
        self.hits = self.misses = 0; self.read_s = 0.0

    def get(self, l, e):
        od = self.cache.setdefault(l, OrderedDict())
        if e in od:
            od.move_to_end(e); self.hits += 1; return od[e]
        self.misses += 1
        t0 = time.perf_counter()
        buf = os.pread(self.fd, self.block, (l * self.E + e) * self.block)
        tensors, o = [], 0
        for (shape, dt), sz in zip(self.meta, self.sizes):
            tensors.append(mx.array(np.frombuffer(buf, dtype=dt, count=sz // np.dtype(dt).itemsize, offset=o).reshape(shape)))
            o += sz
        mx.eval(tensors)
        self.read_s += time.perf_counter() - t0
        od[e] = tensors
        while len(od) > self.C:
            od.popitem(last=False)
        return tensors


class OffloadState:
    store = None
    trace = []   # per token: list per layer of 8 expert ids


def _offload_call(self, x):
    B, L, D = x.shape
    assert B * L == 1, "offload path supports decode batch 1"
    x_flat = x.reshape(-1, D)
    w = mx.softmax(self.gate(x_flat), axis=1, precise=True)
    idx = mx.argpartition(-w, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
    sc = mx.take_along_axis(w, idx, axis=-1)
    mx.eval(idx, sc)
    ids = np.array(idx)[0].tolist()
    OffloadState.trace[-1].append(ids)
    y = mx.zeros_like(x_flat)
    for j, e in enumerate(ids):
        gw, gs, gb, uw, us, ub, dw, ds, db = OffloadState.store.get(self._layer_id, e)
        g = mx.quantized_matmul(x_flat, gw, gs, gb, transpose=True, group_size=64, bits=4)
        u = mx.quantized_matmul(x_flat, uw, us, ub, transpose=True, group_size=64, bits=4)
        h = swiglu(g, u)
        y = y + sc[:, j:j + 1] * mx.quantized_matmul(h, dw, ds, db, transpose=True, group_size=64, bits=4)
    return y.reshape(B, L, D)


def install(model, store):
    for i, layer in enumerate(model.layers):
        layer.mlp._layer_id = i
    OffloadState.store = store
    olmoe.OlmoeSparseMoeBlock.__call__ = _offload_call
