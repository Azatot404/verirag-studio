from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Tuple

TOKEN_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9_]+")


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


class BM25Index:
    """Okapi BM25 lexical index over chunk texts."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: Dict[str, List[str]] = {}
        self._tf: Dict[str, Counter[str]] = {}
        self._df: Counter[str] = Counter()
        self._avgdl: float = 0.0

    def rebuild(self, items: List[Tuple[str, str]]) -> None:
        self._docs.clear()
        self._tf.clear()
        self._df.clear()

        total_len = 0
        for chunk_id, text in items:
            tokens = tokenize(text)
            self._docs[chunk_id] = tokens
            tf = Counter(tokens)
            self._tf[chunk_id] = tf
            for term in tf:
                self._df[term] += 1
            total_len += len(tokens)

        self._avgdl = total_len / len(items) if items else 0.0

    def score(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        if not self._docs:
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        n_docs = len(self._docs)
        scores: List[Tuple[str, float]] = []

        for chunk_id, tokens in self._docs.items():
            dl = len(tokens)
            if dl == 0:
                continue
            tf_map = self._tf[chunk_id]
            s = 0.0
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / (self._avgdl or 1.0)))
                s += idf * (tf * (self.k1 + 1.0)) / denom
            if s > 0.0:
                scores.append((chunk_id, s))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
