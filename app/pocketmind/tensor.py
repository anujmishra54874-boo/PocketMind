"""A small reverse-mode automatic differentiation engine on top of NumPy.

It implements exactly the operations a transformer language model needs, each
with a hand-written backward pass.  The gradients are checked against finite
differences in tests/test_core.py.
"""
from __future__ import annotations

import threading

import numpy as np

DTYPE = np.float32
_state = threading.local()


def grad_enabled() -> bool:
    return getattr(_state, "enabled", True)


class no_grad:
    """Turn off graph building for the current thread."""

    def __enter__(self):
        self.previous = grad_enabled()
        _state.enabled = False

    def __exit__(self, *exc):
        _state.enabled = self.previous


class Tensor:
    __slots__ = ("data", "grad", "requires_grad", "_parents", "_backward")

    def __init__(self, data, requires_grad=False, _parents=(), _backward=None):
        # NumPy returns scalars (not arrays) for 0-d maths; keep their precision.
        if isinstance(data, (np.ndarray, np.generic)):
            self.data = np.asarray(data)
        else:
            self.data = np.asarray(data, dtype=DTYPE)
        self.grad = None
        self.requires_grad = requires_grad
        self._parents = _parents
        self._backward = _backward

    @property
    def shape(self):
        return self.data.shape

    def accumulate(self, gradient) -> None:
        # Never modify in place: the same array can be shared by two parents.
        self.grad = gradient if self.grad is None else self.grad + gradient

    def backward(self, gradient=None) -> None:
        order, seen, stack = [], set(), [(self, False)]
        while stack:  # iterative topological sort (deep graphs, no recursion)
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for parent in node._parents:
                if parent.requires_grad and id(parent) not in seen:
                    stack.append((parent, False))
        self.grad = np.ones_like(self.data) if gradient is None else gradient
        for node in reversed(order):
            if node._backward is not None and node.grad is not None:
                node._backward(node.grad)
                node.grad = None  # free intermediate gradients and the graph
                node._parents = ()
                node._backward = None


def _node(data, parents, backward) -> Tensor:
    if grad_enabled() and any(p.requires_grad for p in parents):
        return Tensor(data, True, parents, backward)
    return Tensor(data)


def _unbroadcast(gradient, shape):
    if gradient.shape == shape:
        return gradient
    extra = gradient.ndim - len(shape)
    if extra:
        gradient = gradient.sum(axis=tuple(range(extra)))
    axes = tuple(i for i, n in enumerate(shape) if n == 1 and gradient.shape[i] != 1)
    if axes:
        gradient = gradient.sum(axis=axes, keepdims=True)
    return gradient


def add(a: Tensor, b: Tensor) -> Tensor:
    def backward(g):
        if a.requires_grad:
            a.accumulate(_unbroadcast(g, a.shape))
        if b.requires_grad:
            b.accumulate(_unbroadcast(g, b.shape))

    return _node(a.data + b.data, (a, b), backward)


def sub(a: Tensor, b: Tensor) -> Tensor:
    return add(a, scale(b, -1.0))


def mul(a: Tensor, b: Tensor) -> Tensor:
    def backward(g):
        if a.requires_grad:
            a.accumulate(_unbroadcast(g * b.data, a.shape))
        if b.requires_grad:
            b.accumulate(_unbroadcast(g * a.data, b.shape))

    return _node(a.data * b.data, (a, b), backward)


def scale(a: Tensor, factor: float) -> Tensor:
    def backward(g):
        a.accumulate(g * DTYPE(factor))

    return _node(a.data * DTYPE(factor), (a,), backward)


def _batched_matmul(a: Tensor, b: Tensor) -> Tensor:
    """(..., steps, inner) times a weight matrix, done as one large product."""
    inner, outer = b.shape
    lead = a.shape[:-1]
    flat = a.data.reshape(-1, inner)

    def backward(g):
        g = g.reshape(-1, outer)
        if a.requires_grad:
            a.accumulate((g @ b.data.T).reshape(a.shape))
        if b.requires_grad:
            b.accumulate(flat.T @ g)

    return _node((flat @ b.data).reshape(*lead, outer), (a, b), backward)


def matmul(a: Tensor, b: Tensor) -> Tensor:
    if b.data.ndim == 2 and a.data.ndim > 2:
        return _batched_matmul(a, b)

    def backward(g):
        if a.requires_grad:
            a.accumulate(_unbroadcast(g @ np.swapaxes(b.data, -1, -2), a.shape))
        if b.requires_grad:
            b.accumulate(_unbroadcast(np.swapaxes(a.data, -1, -2) @ g, b.shape))

    return _node(a.data @ b.data, (a, b), backward)


def reshape(a: Tensor, shape) -> Tensor:
    def backward(g):
        a.accumulate(g.reshape(a.shape))

    return _node(a.data.reshape(shape), (a,), backward)


def transpose(a: Tensor, axes) -> Tensor:
    inverse = np.argsort(axes)

    def backward(g):
        a.accumulate(g.transpose(inverse))

    return _node(a.data.transpose(axes), (a,), backward)


def total(a: Tensor) -> Tensor:
    def backward(g):
        a.accumulate(np.full(a.shape, g, dtype=a.data.dtype))

    return _node(np.asarray(a.data.sum(), dtype=a.data.dtype), (a,), backward)


def mean(a: Tensor) -> Tensor:
    return scale(total(a), 1.0 / a.data.size)


def relu(a: Tensor) -> Tensor:
    def backward(g):
        a.accumulate(g * (a.data > 0))

    return _node(np.maximum(a.data, 0), (a,), backward)


def silu(a: Tensor) -> Tensor:
    x = np.clip(a.data, DTYPE(-60.0), DTYPE(60.0))
    sigmoid = DTYPE(1.0) / (DTYPE(1.0) + np.exp(-x))
    out = a.data * sigmoid

    def backward(g):
        a.accumulate(g * (sigmoid + out * (DTYPE(1.0) - sigmoid)))

    return _node(out, (a,), backward)


def log_sigmoid(a: Tensor) -> Tensor:
    def backward(g):
        x = np.clip(a.data, DTYPE(-60.0), DTYPE(60.0))
        a.accumulate(g * (DTYPE(1.0) / (DTYPE(1.0) + np.exp(x))))

    return _node(-np.logaddexp(0.0, -a.data).astype(a.data.dtype), (a,), backward)


def scatter_add(index: np.ndarray, values: np.ndarray, rows: int) -> np.ndarray:
    """Sum rows of `values` into `rows` buckets (much faster than np.add.at)."""
    out = np.zeros((rows, values.shape[1]), dtype=values.dtype)
    order = np.argsort(index, kind="stable")
    ordered = index[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    out[ordered[starts]] = np.add.reduceat(values[order], starts, axis=0)
    return out


def embedding(weight: Tensor, index: np.ndarray) -> Tensor:
    def backward(g):
        weight.accumulate(
            scatter_add(index.reshape(-1), g.reshape(-1, weight.shape[1]), weight.shape[0])
        )

    return _node(weight.data[index], (weight,), backward)


def rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-5) -> Tensor:
    inverse = DTYPE(1.0) / np.sqrt(np.mean(x.data * x.data, axis=-1, keepdims=True) + DTYPE(eps))
    normed = x.data * inverse

    def backward(g):
        if weight.requires_grad:
            weight.accumulate((g * normed).reshape(-1, weight.shape[0]).sum(axis=0))
        if x.requires_grad:
            gw = g * weight.data
            x.accumulate(inverse * (gw - normed * np.mean(gw * normed, axis=-1, keepdims=True)))

    return _node(normed * weight.data, (x, weight), backward)


def rotate_pairs(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    first, second = x[..., :half], x[..., half:]
    out = np.empty_like(x)
    np.multiply(first, cos, out=out[..., :half])
    out[..., :half] -= second * sin
    np.multiply(first, sin, out=out[..., half:])
    out[..., half:] += second * cos
    return out


def rope(x: Tensor, cos: np.ndarray, sin: np.ndarray) -> Tensor:
    """Rotary position embedding applied to queries or keys."""

    def backward(g):
        x.accumulate(rotate_pairs(g, cos, -sin))  # inverse rotation

    return _node(rotate_pairs(x.data, cos, sin), (x,), backward)


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(axis=-1, keepdims=True)
    np.exp(shifted, out=shifted)
    shifted /= shifted.sum(axis=-1, keepdims=True)
    return shifted


_FUTURE_CACHE: dict[int, np.ndarray] = {}


def causal_mask(steps: int) -> np.ndarray:
    mask = _FUTURE_CACHE.get(steps)
    if mask is None:
        mask = np.triu(np.ones((steps, steps), dtype=bool), 1)
        if len(_FUTURE_CACHE) < 256:
            _FUTURE_CACHE[steps] = mask
    return mask


def causal_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Scaled dot-product attention where a token only sees earlier tokens."""
    steps, width = q.shape[-2], q.shape[-1]
    factor = DTYPE(1.0 / np.sqrt(width))
    k_t = np.swapaxes(k.data, -1, -2)
    scores = (q.data @ k_t) * factor
    scores[..., causal_mask(steps)] = DTYPE(-1e30)
    weights = softmax(scores)

    def backward(g):
        if v.requires_grad:
            v.accumulate(np.swapaxes(weights, -1, -2) @ g)
        if q.requires_grad or k.requires_grad:
            g_weights = g @ np.swapaxes(v.data, -1, -2)
            g_weights -= (g_weights * weights).sum(axis=-1, keepdims=True)
            g_weights *= weights
            g_weights *= factor
            if q.requires_grad:
                q.accumulate(g_weights @ k.data)
            if k.requires_grad:
                k.accumulate(np.swapaxes(g_weights, -1, -2) @ q.data)

    return _node(weights @ v.data, (q, k, v), backward)


def _log_probs(logits: np.ndarray, targets: np.ndarray):
    """Return (probabilities, log probability of each target)."""
    peak = logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits - peak)
    norm = probs.sum(axis=-1, keepdims=True)
    probs /= norm
    picked = np.take_along_axis(logits, targets[..., None], axis=-1)
    log_prob = picked - peak - np.log(norm)
    return probs, log_prob[..., 0]


def cross_entropy(logits: Tensor, targets: np.ndarray, weights: np.ndarray) -> Tensor:
    """Weighted mean negative log likelihood; weight 0 ignores a position."""
    probs, log_prob = _log_probs(logits.data, targets)
    weight_sum = max(float(weights.sum()), 1e-8)
    share = (weights / weight_sum).astype(logits.data.dtype)

    def backward(g):
        grad = probs * share[..., None]
        flat = grad.reshape(-1, grad.shape[-1])
        flat[np.arange(flat.shape[0]), targets.reshape(-1)] -= share.reshape(-1)
        grad *= g
        logits.accumulate(grad)

    loss = -(log_prob * share).sum()
    return _node(np.asarray(loss, dtype=logits.data.dtype), (logits,), backward)


def sequence_log_prob(logits: Tensor, targets: np.ndarray, weights: np.ndarray) -> Tensor:
    """Total log probability of each row (used by preference training)."""
    probs, log_prob = _log_probs(logits.data, targets)
    weights = weights.astype(logits.data.dtype)

    def backward(g):
        row = weights * g[:, None]
        grad = -probs * row[..., None]
        flat = grad.reshape(-1, grad.shape[-1])
        flat[np.arange(flat.shape[0]), targets.reshape(-1)] += row.reshape(-1)
        logits.accumulate(grad)

    return _node((log_prob * weights).sum(axis=-1), (logits,), backward)
