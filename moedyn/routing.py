"""Router instrumentation and routing overrides for mlx_lm's OLMoE.

Two capture methods (prototyped and compared in scripts/proto_hooks.py):
  - "patch": replace OlmoeSparseMoeBlock.__call__ with an identical re-implementation that records
             router logits + top-k indices, and optionally overrides routing (EXP-005/006).
  - "gate":  wrap each layer's `gate` Linear; records logits only, top-k recomputed offline.
"""
from contextlib import contextmanager
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import olmoe

_ORIG_CALL = olmoe.OlmoeSparseMoeBlock.__call__


class State:
    record = False
    logits = []      # list per forward of list per layer: (T, 64)
    indices = []
    _cur_l, _cur_i = None, None
    mode = "learned"  # learned | random | fixed | topk
    k = None          # override top-k
    fixed = None      # dict layer -> mx.array (T,k) used when mode == "fixed"
    rng_key = None
    timers = None


def _patched_call(self, x):
    B, L, D = x.shape
    x_flat = x.reshape(-1, D)
    k = State.k or self.top_k
    if State.mode == "fixed":
        indices = State.fixed[self._layer_id]
        scores = mx.full(indices.shape, 1.0 / k, dtype=x.dtype)
        router_logits = None
    else:
        router_logits = self.gate(x_flat)
        routing_weights = mx.softmax(router_logits, axis=1, precise=True)
        if State.mode == "random":
            noise = mx.random.uniform(shape=routing_weights.shape)
            indices = mx.stop_gradient(mx.argpartition(-noise, kth=k - 1, axis=-1)[..., :k])
        elif k == self.num_experts:
            indices = mx.broadcast_to(mx.arange(k, dtype=mx.uint32), routing_weights.shape)
        else:
            indices = mx.stop_gradient(mx.argpartition(-routing_weights, kth=k - 1, axis=-1)[..., :k])
        scores = mx.take_along_axis(routing_weights, indices, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
    if State.record:
        State._cur_l.append(router_logits)
        State._cur_i.append(indices)
    y = self.switch_mlp(x_flat, indices)
    y = (y * scores[..., None]).sum(axis=-2)
    return y.reshape(B, L, D)


def install_patch(model):
    for i, layer in enumerate(model.layers):
        layer.mlp._layer_id = i
    olmoe.OlmoeSparseMoeBlock.__call__ = _patched_call


def uninstall_patch():
    olmoe.OlmoeSparseMoeBlock.__call__ = _ORIG_CALL


def reset_routing():
    State.mode, State.k, State.fixed = "learned", None, None


def begin_step():
    State._cur_l, State._cur_i = [], []


def end_step():
    State.logits.append(State._cur_l); State.indices.append(State._cur_i)


def clear():
    State.logits, State.indices = [], []


class GateRecorder(nn.Module):
    """Method B: wraps the gate Linear."""
    def __init__(self, gate, sink):
        super().__init__()
        self.inner = gate
        self.sink = sink

    def __call__(self, x):
        y = self.inner(x)
        self.sink.append(y)
        return y


def install_gate_recorders(model, sink):
    for layer in model.layers:
        layer.mlp.gate = GateRecorder(layer.mlp.gate, sink)


def remove_gate_recorders(model):
    for layer in model.layers:
        if isinstance(layer.mlp.gate, GateRecorder):
            layer.mlp.gate = layer.mlp.gate.inner
