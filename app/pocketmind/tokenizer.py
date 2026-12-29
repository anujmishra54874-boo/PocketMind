"""Byte-level Byte Pair Encoding (BPE), the tokenizer family GPT models use.

Because it starts from raw bytes it can encode any text in any language or
script without unknown tokens; training only teaches it to use fewer tokens.
"""
from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .config import atomic_write_text

SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|system|>", "<|user|>", "<|assistant|>"]
PAD, BOS, EOS, SYSTEM, USER, ASSISTANT = range(len(SPECIAL_TOKENS))
BYTE_OFFSET = len(SPECIAL_TOKENS)

# Contractions, words, single digits, punctuation runs, whitespace.
_SPLIT = re.compile(r"'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")


def _merge(word: tuple, pair: tuple, new_id: int) -> tuple:
    out, i, size = [], 0, len(word)
    while i < size:
        if i + 1 < size and word[i] == pair[0] and word[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None):
        self.merges = [tuple(m) for m in (merges or [])]
        self.ranks = {}
        self.pieces = [b""] * BYTE_OFFSET + [bytes([i]) for i in range(256)]
        for rank, (left, right) in enumerate(self.merges):
            new_id = BYTE_OFFSET + 256 + rank
            self.ranks[(left, right)] = (rank, new_id)
            self.pieces.append(self.pieces[left] + self.pieces[right])
        self._cache: dict[str, tuple] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.pieces)

    # ---- training -----------------------------------------------------
    @classmethod
    def train(cls, texts, vocab_size: int = 1500, min_count: int = 2) -> "BPETokenizer":
        counts = Counter()
        for text in texts:
            counts.update(_SPLIT.findall(text))
        words, freqs = [], []
        for chunk, freq in counts.items():
            words.append(tuple(b + BYTE_OFFSET for b in chunk.encode("utf-8")))
            freqs.append(freq)

        pair_counts: Counter = Counter()
        where = defaultdict(set)
        for index, word in enumerate(words):
            for pair in zip(word, word[1:]):
                pair_counts[pair] += freqs[index]
                where[pair].add(index)

        # Max-heap with lazy deletion: stale entries are skipped when popped.
        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(heap)
        merges: list[tuple[int, int]] = []
        while heap and BYTE_OFFSET + 256 + len(merges) < vocab_size:
            negative, pair = heapq.heappop(heap)
            current = pair_counts.get(pair, 0)
            if current != -negative:
                if current > 0:
                    heapq.heappush(heap, (-current, pair))
                continue
            if current < min_count:
                break
            new_id = BYTE_OFFSET + 256 + len(merges)
            merges.append(pair)
            changed = set()
            for index in list(where[pair]):
                old = words[index]
                new = _merge(old, pair, new_id)
                if new == old:
                    continue
                freq = freqs[index]
                for p in zip(old, old[1:]):
                    pair_counts[p] -= freq
                    changed.add(p)
                for p in zip(new, new[1:]):
                    pair_counts[p] += freq
                    where[p].add(index)
                    changed.add(p)
                words[index] = new
            pair_counts.pop(pair, None)
            where.pop(pair, None)
            for p in changed:
                if pair_counts.get(p, 0) > 0:
                    heapq.heappush(heap, (-pair_counts[p], p))
        return cls(merges)

    # ---- encoding -----------------------------------------------------
    def _encode_chunk(self, chunk: str) -> tuple:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        word = tuple(b + BYTE_OFFSET for b in chunk.encode("utf-8", errors="replace"))
        while len(word) > 1:
            best = min(zip(word, word[1:]), key=lambda p: self.ranks.get(p, (1 << 30,))[0])
            if best not in self.ranks:
                break
            word = _merge(word, best, self.ranks[best][1])
        if len(self._cache) < 100_000:
            self._cache[chunk] = word
        return word

    def encode(self, text: str) -> list[int]:
        """Encode user text.  Special tokens typed by a user stay plain text."""
        ids: list[int] = []
        for chunk in _SPLIT.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def decode_bytes(self, ids) -> bytes:
        size = len(self.pieces)
        return b"".join(self.pieces[i] for i in ids if BYTE_OFFSET <= i < size)

    def decode(self, ids) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def token_label(self, token_id: int) -> str:
        if token_id < BYTE_OFFSET:
            return SPECIAL_TOKENS[token_id]
        return self.pieces[token_id].decode("utf-8", errors="backslashreplace")

    # ---- storage ------------------------------------------------------
    def save(self, path: Path) -> None:
        atomic_write_text(Path(path), json.dumps({"type": "byte-bpe", "merges": self.merges}))

    @classmethod
    def load(cls, path: Path) -> "BPETokenizer":
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return cls([tuple(m) for m in data["merges"]])
