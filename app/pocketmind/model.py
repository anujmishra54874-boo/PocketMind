"""The GPT itself: a decoder-only transformer built the way current models are.

Token embeddings, rotary positions, RMSNorm before each block, multi-head
causal self-attention, a SwiGLU feed-forward network, residual connections and
an output layer that shares weights with the embeddings.  Optional LoRA
adapters allow cheap fine-tuning.
"""
from __future__ import annotations

import io
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import tensor as T
from .config import atomic_write_bytes


@dataclass
class ModelConfig:
    vocab_size: int
    dim: int = 128
    n_layers: int = 4
    n_heads: int = 4
    ff_dim: int = 0
    context: int = 160
    rope_theta: float = 10000.0

    def __post_init__(self):
        if not self.ff_dim:
            self.ff_dim = max(32, int(round(self.dim * 8 / 3 / 16)) * 16)
        if self.dim % self.n_heads or (self.dim // self.n_heads) % 2:
            raise ValueError("dim must divide into heads of even size")


PRESETS = {
    "nano": {"dim": 96, "n_layers": 3, "n_heads": 3, "context": 128},
    "small": {"dim": 128, "n_layers": 4, "n_heads": 4, "context": 160},
    "pro": {"dim": 192, "n_layers": 4, "n_heads": 6, "context": 160},
    "medium": {"dim": 192, "n_layers": 6, "n_heads": 6, "context": 256},
    "large": {"dim": 256, "n_layers": 8, "n_heads": 8, "context": 384},
}

LINEARS = ("wq", "wk", "wv", "wo", "w1", "w2", "w3")
LORA_TARGETS = ("wq", "wk", "wv", "wo", "w1", "w3")


_ROPE_CACHE: dict[tuple[int, int, int, float], tuple[np.ndarray, np.ndarray]] = {}


def rope_tables(config: ModelConfig, start: int, length: int):
    head = config.dim // config.n_heads
    key = (head, start, length, float(config.rope_theta))
    cached = _ROPE_CACHE.get(key)
    if cached is not None:
        return cached
    frequencies = 1.0 / config.rope_theta ** (np.arange(0, head, 2) / head)
    angles = np.outer(np.arange(start, start + length), frequencies)
    pair = (np.cos(angles).astype(T.DTYPE), np.sin(angles).astype(T.DTYPE))
    if len(_ROPE_CACHE) < 512:
        _ROPE_CACHE[key] = pair
    return pair


class GPT:
    def __init__(self, config: ModelConfig, seed: int = 0):
        self.config = config
        self.lora_rank = 0
        self.lora_alpha = 0.0
        rng = np.random.default_rng(seed)
        d, f = config.dim, config.ff_dim

        def normal(shape, std=0.02):
            return T.Tensor((rng.standard_normal(shape) * std).astype(T.DTYPE), True)

        def ones(size):
            return T.Tensor(np.ones(size, dtype=T.DTYPE), True)

        deep = 0.02 / np.sqrt(2 * config.n_layers)
        p = {"tok_emb": normal((config.vocab_size, d))}
        for i in range(config.n_layers):
            p[f"l{i}.attn_norm"] = ones(d)
            p[f"l{i}.wq"] = normal((d, d))
            p[f"l{i}.wk"] = normal((d, d))
            p[f"l{i}.wv"] = normal((d, d))
            p[f"l{i}.wo"] = normal((d, d), deep)
            p[f"l{i}.ffn_norm"] = ones(d)
            p[f"l{i}.w1"] = normal((d, f))
            p[f"l{i}.w3"] = normal((d, f))
            p[f"l{i}.w2"] = normal((f, d), deep)
        p["norm"] = ones(d)
        self.params = p

    def num_parameters(self) -> int:
        return int(sum(t.data.size for t in self.params.values()))

    # ---- LoRA ---------------------------------------------------------
    def add_lora(self, rank: int = 8, alpha: float = 16.0, seed: int = 0) -> None:
        """Freeze the base weights and attach small trainable adapters."""
        rng = np.random.default_rng(seed)
        if not self.lora_rank:
            self.lora_rank, self.lora_alpha = rank, alpha
            for i in range(self.config.n_layers):
                for name in LORA_TARGETS:
                    rows, cols = self.params[f"l{i}.{name}"].shape
                    a = (rng.standard_normal((rows, rank)) / rank).astype(T.DTYPE)
                    self.params[f"l{i}.{name}.lora_a"] = T.Tensor(a, True)
                    self.params[f"l{i}.{name}.lora_b"] = T.Tensor(np.zeros((rank, cols), T.DTYPE), True)
        for key, value in self.params.items():
            value.requires_grad = ".lora_" in key

    def merge_lora(self) -> None:
        """Fold the adapters into the base weights and train everything again."""
        if self.lora_rank:
            for i in range(self.config.n_layers):
                for name in LORA_TARGETS:
                    key = f"l{i}.{name}"
                    self.params[key].data = self.weight(key)
                    del self.params[f"{key}.lora_a"], self.params[f"{key}.lora_b"]
            self.lora_rank, self.lora_alpha = 0, 0.0
        for value in self.params.values():
            value.requires_grad = True

    def trainable(self) -> dict:
        return {k: v for k, v in self.params.items() if v.requires_grad}

    def weight(self, key: str) -> np.ndarray:
        """Effective weight matrix including any adapter."""
        base = self.params[key].data
        a = self.params.get(f"{key}.lora_a")
        if a is None:
            return base
        b = self.params[f"{key}.lora_b"]
        return base + (a.data @ b.data) * T.DTYPE(self.lora_alpha / self.lora_rank)

    # ---- training forward pass ----------------------------------------
    def _linear(self, x: T.Tensor, key: str) -> T.Tensor:
        out = T.matmul(x, self.params[key])
        a = self.params.get(f"{key}.lora_a")
        if a is not None:
            low = T.matmul(T.matmul(x, a), self.params[f"{key}.lora_b"])
            out = T.add(out, T.scale(low, self.lora_alpha / self.lora_rank))
        return out

    def forward(self, tokens: np.ndarray) -> T.Tensor:
        """tokens (batch, steps) -> logits (batch, steps, vocab)."""
        cfg, p = self.config, self.params
        batch, steps = tokens.shape
        heads, width = cfg.n_heads, cfg.dim // cfg.n_heads
        cos, sin = rope_tables(cfg, 0, steps)

        def split(x):
            return T.transpose(T.reshape(x, (batch, steps, heads, width)), (0, 2, 1, 3))

        x = T.embedding(p["tok_emb"], tokens)
        for i in range(cfg.n_layers):
            h = T.rms_norm(x, p[f"l{i}.attn_norm"])
            q = T.rope(split(self._linear(h, f"l{i}.wq")), cos, sin)
            k = T.rope(split(self._linear(h, f"l{i}.wk")), cos, sin)
            v = split(self._linear(h, f"l{i}.wv"))
            out = T.transpose(T.causal_attention(q, k, v), (0, 2, 1, 3))
            x = T.add(x, self._linear(T.reshape(out, (batch, steps, cfg.dim)), f"l{i}.wo"))
            h = T.rms_norm(x, p[f"l{i}.ffn_norm"])
            gated = T.mul(T.silu(self._linear(h, f"l{i}.w1")), self._linear(h, f"l{i}.w3"))
            x = T.add(x, self._linear(gated, f"l{i}.w2"))
        x = T.rms_norm(x, p["norm"])
        return T.matmul(x, T.transpose(p["tok_emb"], (1, 0)))

    # ---- fast inference with a key/value cache -------------------------
    def new_session(self) -> "Session":
        return Session(self)

    # ---- storage ------------------------------------------------------
    def save(self, path: Path) -> None:
        buffer = io.BytesIO()
        arrays = {k: v.data for k, v in self.params.items()}
        meta = {"config": asdict(self.config), "lora_rank": self.lora_rank, "lora_alpha": self.lora_alpha}
        arrays["__meta__"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        np.savez(buffer, **arrays)
        atomic_write_bytes(Path(path), buffer.getvalue())

    @classmethod
    def load(cls, path: Path) -> "GPT":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(data["__meta__"].tobytes().decode("utf-8"))
            model = cls.__new__(cls)
            model.config = ModelConfig(**meta["config"])
            model.lora_rank = meta["lora_rank"]
            model.lora_alpha = meta["lora_alpha"]
            model.params = {
                k: T.Tensor(np.array(data[k], dtype=T.DTYPE), True) for k in data.files if k != "__meta__"
            }
        if model.lora_rank:
            for key, value in model.params.items():
                value.requires_grad = ".lora_" in key
        return model

    def copy(self) -> "GPT":
        clone = GPT.__new__(GPT)
        clone.config = self.config
        clone.lora_rank, clone.lora_alpha = self.lora_rank, self.lora_alpha
        clone.params = {k: T.Tensor(v.data.copy(), v.requires_grad) for k, v in self.params.items()}
        return clone


class Session:
    """Incremental decoding: earlier tokens are cached, not recomputed."""

    def __init__(self, model: GPT):
        self.model = model
        cfg = model.config
        width = cfg.dim // cfg.n_heads
        shape = (cfg.n_heads, cfg.context, width)
        self.keys = [np.zeros(shape, T.DTYPE) for _ in range(cfg.n_layers)]
        self.values = [np.zeros(shape, T.DTYPE) for _ in range(cfg.n_layers)]
        self.length = 0
        self.weights = {
            f"l{i}.{n}": model.weight(f"l{i}.{n}") for i in range(cfg.n_layers) for n in LINEARS
        }

    def feed(self, ids, attention: list | None = None) -> np.ndarray:
        """Process new token ids and return the logits after the last one."""
        cfg, p, w = self.model.config, self.model.params, self.weights
        ids = np.asarray(ids, dtype=np.int64)
        count, start = len(ids), self.length
        end = start + count
        if end > cfg.context:
            raise ValueError("context window is full")
        heads, width = cfg.n_heads, cfg.dim // cfg.n_heads
        cos, sin = rope_tables(cfg, start, count)
        future = np.arange(end)[None, :] > (start + np.arange(count))[:, None]

        def norm(x, key):
            return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5) * p[key].data

        def split(x):
            return x.reshape(count, heads, width).transpose(1, 0, 2)

        x = p["tok_emb"].data[ids]
        for i in range(cfg.n_layers):
            h = norm(x, f"l{i}.attn_norm")
            q = T.rotate_pairs(split(h @ w[f"l{i}.wq"]), cos, sin)
            self.keys[i][:, start:end] = T.rotate_pairs(split(h @ w[f"l{i}.wk"]), cos, sin)
            self.values[i][:, start:end] = split(h @ w[f"l{i}.wv"])
            keys, values = self.keys[i][:, :end], self.values[i][:, :end]
            scores = (q @ keys.transpose(0, 2, 1)) * T.DTYPE(1.0 / np.sqrt(width))
            scores[:, future] = -1e30
            probs = T.softmax(scores)
            if attention is not None:
                attention.append(probs.mean(axis=0))  # average over heads
            out = (probs @ values).transpose(1, 0, 2).reshape(count, cfg.dim)
            x = x + out @ w[f"l{i}.wo"]
            h = norm(x, f"l{i}.ffn_norm")
            up = h @ w[f"l{i}.w1"]
            gate = up / (1.0 + np.exp(-np.clip(up, -60, 60)))
            x = x + (gate * (h @ w[f"l{i}.w3"])) @ w[f"l{i}.w2"]
        self.length = end
        return norm(x[-1], "norm") @ p["tok_emb"].data.T
