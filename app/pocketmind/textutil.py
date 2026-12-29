"""Small language helpers shared by search, memory, clustering and routing."""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

# Letters and digits in any script, including Indian vowel signs.
_WORD = re.compile(
    r"(?:[^\W_]|[\u0300-\u036f\u0900-\u0963\u0966-\u097f\u0980-\u0dff\u0e00-\u0e7f\u200c\u200d])+"
    r"(?:['\u2019][^\W_]+)*"
)
_SENTENCE = re.compile(r"(?<=[.!?\u0964])\s+|\n+")

# Grammar words that carry little meaning.
STOPWORDS = frozenset(
    "a an the is are am was were be been being do does did of to in on for at by with about from "
    "and or but so if then than that this these those it its as can could would will shall should "
    "may might must please kindly what which".split()
)
# Searching also ignores pronouns and question words.
SEARCH_STOPWORDS = STOPWORDS | frozenset(
    "i you he she we they me my your our their his her them us how why when where who whom whose "
    "tell know say there here also just very some any all have has had into out up over".split()
)
_SPELLING = {"favourite": "favorite", "colour": "color", "grey": "gray", "neighbour": "neighbor",
             "organisation": "organization", "mum": "mom"}
_CONTRACTIONS = {
    "what's": "what is", "whats": "what is", "who's": "who is", "where's": "where is", "how's": "how is",
    "it's": "it is", "i'm": "i am", "you're": "you are", "don't": "do not", "doesn't": "does not",
    "can't": "can not", "won't": "will not", "isn't": "is not", "aren't": "are not", "that's": "that is",
    "there's": "there is", "i've": "i have", "i'll": "i will", "let's": "let us",
}
_LEAD_INS = ("can you please tell me", "can you tell me", "could you tell me", "would you tell me",
             "please tell me", "tell me", "do you know", "i want to know", "please", "hey", "ok so", "okay so")


def words(text: str) -> list[str]:
    return _WORD.findall(text.casefold().replace("\u2019", "'"))


def stem(word: str) -> str:
    """Very light English stemming: mostly plurals."""
    word = _SPELLING.get(word, word)
    if word.endswith("'s"):
        word = word[:-2]
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "shes", "ches", "xes", "zes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def search_terms(text: str) -> list[str]:
    return [stem(w) for w in words(text) if w not in SEARCH_STOPWORDS]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text) if s.strip()]


def clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "\u2026"


# ---- matching a question against remembered questions --------------------------
def question_form(text: str) -> str:
    """Normalize the many ways of typing one question."""
    out = []
    for word in words(text):
        out.extend(_CONTRACTIONS.get(word, word).split())
    text = " ".join(out)
    changed = True
    while changed:
        changed = False
        for lead in _LEAD_INS:
            if text.startswith(lead + " "):
                text = text[len(lead) + 1 :]
                changed = True
    text = re.sub(r"^how (do i|can i|to|should i|do we|can we) ", "how ", text)
    text = re.sub(r" please$", "", text)
    return " ".join(w for w in text.split() if w not in ("a", "an", "the"))


def question_key(form: str) -> tuple:
    return tuple(stem(w) for w in form.split() if w not in STOPWORDS)


def _near(a: str, b: str) -> bool:
    """True when two long words differ by one typo."""
    if min(len(a), len(b)) < 5 or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        swapped = len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]
        return len(diff) == 1 or swapped
    short, long = sorted((a, b), key=len)
    i = 0
    while i < len(short) and short[i] == long[i]:
        i += 1
    return short[i:] == long[i + 1 :]


def question_similarity(first: str, second: str) -> float:
    """0..1.  Deliberately strict: a wrong remembered answer is worse than none."""
    a, b = question_form(first), question_form(second)
    if not a or not b:
        return 1.0 if first.strip().casefold() == second.strip().casefold() else 0.0
    if a == b:
        return 1.0
    key_a, key_b = question_key(a), question_key(b)
    set_a, set_b = set(key_a), set(key_b)
    ordered = {"than", "vs", "versus", "before", "after", "from"}
    if ordered & (set(a.split()) | set(b.split())) and key_a != key_b:
        return 0.0
    if len(set_a) >= 2 and set_a == set_b:
        return 0.96
    if len(set_a) >= 3 and len(set_a) == len(set_b):
        missing, extra = set_a - set_b, list(set_b - set_a)
        if len(missing) == len(extra) == 1 and _near(next(iter(missing)), extra[0]):
            return 0.9
    if len(set_a) >= 6 and len(set_b) >= 6 and len(set_a & set_b) / len(set_a | set_b) >= 0.85:
        return 0.86
    return 0.0


# ---- summarizing ---------------------------------------------------------------
def summarize(text: str, max_sentences: int = 5) -> str:
    """Pick the most central sentences (TextRank)."""
    parts = [s for s in sentences(text) if len(s.split()) >= 4][:600]
    if len(parts) <= max_sentences:
        return "\n".join(parts) if parts else clip(text, 600)
    bags = [Counter(search_terms(s)) for s in parts]
    vocab = {w: i for i, w in enumerate(sorted({w for bag in bags for w in bag}))}
    if not vocab:
        return "\n".join(parts[:max_sentences])
    frequency = Counter(w for bag in bags for w in bag)
    matrix = np.zeros((len(parts), len(vocab)), dtype=np.float32)
    for row, bag in enumerate(bags):
        for word, count in bag.items():
            matrix[row, vocab[word]] = count * math.log(1 + len(parts) / frequency[word])
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9
    graph = matrix @ matrix.T
    np.fill_diagonal(graph, 0)
    graph /= graph.sum(axis=1, keepdims=True) + 1e-9
    rank = np.full(len(parts), 1 / len(parts))
    for _ in range(50):
        rank = 0.15 / len(parts) + 0.85 * (graph.T @ rank)
    chosen = sorted(np.argsort(-rank, kind="stable")[:max_sentences])
    return "\n".join(parts[i] for i in chosen)


def text_stats(text: str) -> dict:
    found = words(text)
    common = Counter(w for w in found if w not in SEARCH_STOPWORDS).most_common(5)
    return {
        "characters": len(text),
        "words": len(found),
        "sentences": len(sentences(text)),
        "reading_minutes": max(1, round(len(found) / 200)) if found else 0,
        "common": [w for w, _ in common],
    }
