"""A trained brain: tokenizer + GPT + text generation."""
from __future__ import annotations

import codecs
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import tensor as T
from .config import read_json, write_json
from .model import GPT, ModelConfig
from .tokenizer import ASSISTANT, BOS, EOS, PAD, SYSTEM, USER, BPETokenizer

NEVER_GENERATE = [PAD, BOS, SYSTEM, USER, ASSISTANT]


@dataclass
class Generation:
    text: str
    token_ids: list = field(default_factory=list)
    prompt_tokens: int = 0
    avg_logprob: float = 0.0
    seconds: float = 0.0
    stopped_by: str = "end"  # end | length


def sample_token(logits, *, temperature, top_k, top_p, penalty, recent, rng):
    """Pick the next token; returns (token id, its log probability)."""
    logits = logits.astype(np.float64)
    if penalty != 1.0 and recent:
        ids = np.unique(np.asarray(recent))
        values = logits[ids]
        logits[ids] = np.where(values > 0, values / penalty, values * penalty)
    logits[NEVER_GENERATE] = -np.inf
    shifted = logits - logits.max()
    log_probs = shifted - math.log(np.exp(shifted).sum())
    if temperature <= 1e-4:
        choice = int(np.argmax(logits))
        return choice, float(log_probs[choice])
    scaled = shifted / temperature
    if 0 < top_k < len(scaled):
        cutoff = np.partition(scaled, -top_k)[-top_k]
        scaled[scaled < cutoff] = -np.inf
    probs = np.exp(scaled)
    probs /= probs.sum()
    if top_p < 1.0:  # nucleus: smallest set of tokens with that much probability
        order = np.argsort(-probs)
        keep = int(np.searchsorted(np.cumsum(probs[order]), top_p)) + 1
        probs[order[keep:]] = 0.0
        probs /= probs.sum()
    choice = int(rng.choice(len(probs), p=probs))
    return choice, float(log_probs[choice])


class Brain:
    def __init__(self, model: GPT, tokenizer: BPETokenizer, meta: dict | None = None):
        self.model = model
        self.tokenizer = tokenizer
        self.meta = meta or {}

    @staticmethod
    def exists(folder: Path) -> bool:
        return (Path(folder) / "model.npz").exists() and (Path(folder) / "tokenizer.json").exists()

    @classmethod
    def new(cls, texts, preset: dict, vocab_size: int = 1500, seed: int = 0) -> "Brain":
        tokenizer = BPETokenizer.train(texts, vocab_size)
        config = ModelConfig(vocab_size=tokenizer.vocab_size, **preset)
        return cls(GPT(config, seed), tokenizer, {"created": time.strftime("%Y-%m-%d %H:%M"), "history": []})

    @classmethod
    def load(cls, folder: Path) -> "Brain":
        folder = Path(folder)
        return cls(
            GPT.load(folder / "model.npz"),
            BPETokenizer.load(folder / "tokenizer.json"),
            read_json(folder / "meta.json", {}),
        )

    def save(self, folder: Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(folder / "tokenizer.json")
        self.model.save(folder / "model.npz")
        write_json(folder / "meta.json", self.meta)

    def describe(self) -> dict:
        cfg = self.model.config
        return {
            "parameters": self.model.num_parameters(),
            "vocab": cfg.vocab_size,
            "dim": cfg.dim,
            "layers": cfg.n_layers,
            "heads": cfg.n_heads,
            "context": cfg.context,
            "lora_rank": self.model.lora_rank,
            **{k: self.meta.get(k) for k in ("created", "history", "eval")},
        }

    # ---- prompts and generation -----------------------------------------
    def encode_prompt(self, messages, reserve: int) -> list[int]:
        """Chat template.  Old turns are dropped first when space runs out."""
        markers = {"system": SYSTEM, "user": USER, "assistant": ASSISTANT}
        turns = [[markers[r]] + self.tokenizer.encode(t) + [EOS] for r, t in messages]
        room = self.model.config.context - reserve - 2
        kept: list[list[int]] = []
        used = 0
        for turn in reversed(turns):
            if used + len(turn) > room:
                break
            kept.insert(0, turn)
            used += len(turn)
        if not kept and turns:  # one huge message: keep its end
            last = turns[-1]
            kept = [[last[0]] + last[-max(room - 1, 1):]]
        return [BOS] + [token for turn in kept for token in turn] + [ASSISTANT]

    def generate(self, messages, *, max_new_tokens=80, temperature=0.4, top_k=40, top_p=0.9,
                 repetition_penalty=1.1, seed=None, on_text=None, should_stop=None) -> Generation:
        started = time.time()
        context = self.model.config.context
        max_new_tokens = max(1, min(max_new_tokens, context - 8))
        prompt = self.encode_prompt(messages, reserve=max_new_tokens)
        rng = np.random.default_rng(seed)
        session = self.model.new_session()
        logits = session.feed(prompt)
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        produced, log_probs, pieces = [], [], []
        stopped_by = "length"
        while len(produced) < max_new_tokens:
            token, log_prob = sample_token(
                logits, temperature=temperature, top_k=top_k, top_p=top_p,
                penalty=repetition_penalty, recent=produced[-64:], rng=rng,
            )
            log_probs.append(log_prob)
            if token == EOS:
                stopped_by = "end"
                break
            produced.append(token)
            piece = decoder.decode(self.tokenizer.pieces[token])
            if piece:
                pieces.append(piece)
                if on_text:
                    on_text(piece)
            if should_stop and should_stop():
                stopped_by = "end"
                break
            if session.length >= context:
                break
            logits = session.feed([token])
        tail = decoder.decode(b"", final=True)
        if tail:
            pieces.append(tail)
            if on_text:
                on_text(tail)
        return Generation(
            text="".join(pieces).strip(),
            token_ids=produced,
            prompt_tokens=len(prompt),
            avg_logprob=float(np.mean(log_probs)) if log_probs else 0.0,
            seconds=time.time() - started,
            stopped_by=stopped_by,
        )

    # ---- looking inside -------------------------------------------------
    def inspect(self, text: str, top: int = 8) -> dict:
        """Tokens, attention and next-token odds for the X-ray screen."""
        ids = ([BOS, USER] + self.tokenizer.encode(text) + [EOS, ASSISTANT])[-min(64, self.model.config.context):]
        attention: list = []
        with T.no_grad():
            logits = self.model.new_session().feed(ids, attention=attention).astype(np.float64)
        logits[NEVER_GENERATE] = -np.inf
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        best = np.argsort(-probs)[:top]
        return {
            "tokens": [{"id": int(i), "text": self.tokenizer.token_label(int(i))} for i in ids],
            "next": [{"text": self.tokenizer.token_label(int(i)), "p": float(probs[i])} for i in best],
            "attention": [np.round(layer, 4).tolist() for layer in attention],
        }
