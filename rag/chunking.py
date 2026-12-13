"""Semantic chunking.

Algorithm
---------
1. Split text into sentences.
2. Embed every sentence together with `buffer_size` neighbours on each side
   (a sliding window gives smoother, less noisy similarity signals).
3. Compute the cosine distance between consecutive windows.
4. Place a breakpoint wherever the distance is above the `breakpoint_percentile`
   percentile -> topic shifts become chunk boundaries.
5. Enforce size limits: merge tiny groups, split oversized ones.
6. Optionally prepend `overlap_sentences` sentences of the previous chunk for context.
"""
from __future__ import annotations

import re
from typing import Callable

import numpy as np

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_PARA_SPLIT = re.compile(r"\n\s*\n")

EmbedFn = Callable[[list[str]], np.ndarray]  # must return L2-normalised rows


def _chars(sentences: list[str]) -> int:
    return sum(len(s) for s in sentences) + max(len(sentences) - 1, 0)


def split_sentences(text: str, max_chars: int = 1800) -> list[str]:
    sentences: list[str] = []
    for para in _PARA_SPLIT.split(text):
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        for s in _SENT_SPLIT.split(para):
            s = s.strip()
            if not s:
                continue
            while len(s) > max_chars:  # hard-split pathological sentences
                cut = s.rfind(" ", 0, max_chars)
                cut = cut if cut > 0 else max_chars
                sentences.append(s[:cut].strip())
                s = s[cut:].strip()
            if s:
                sentences.append(s)
    return sentences


class SemanticChunker:
    def __init__(
        self,
        embed_fn: EmbedFn,
        *,
        breakpoint_percentile: float = 90.0,
        buffer_size: int = 1,
        min_chunk_chars: int = 300,
        max_chunk_chars: int = 1800,
        overlap_sentences: int = 1,
    ):
        self.embed_fn = embed_fn
        self.percentile = breakpoint_percentile
        self.buffer = buffer_size
        self.min_chars = min_chunk_chars
        self.max_chars = max_chunk_chars
        self.overlap = overlap_sentences

    # ------------------------------------------------------------------ public
    def split(self, text: str) -> list[str]:
        sentences = split_sentences(text, self.max_chars)
        if not sentences:
            return []
        if len(sentences) < 3:
            return [" ".join(sentences)]
        groups = self._semantic_groups(sentences)
        groups = self._enforce_sizes(groups)
        return self._render(groups)

    # ------------------------------------------------------------------ internals
    def _semantic_groups(self, sentences: list[str]) -> list[list[str]]:
        n, b = len(sentences), self.buffer
        windows = [" ".join(sentences[max(0, i - b) : min(n, i + b + 1)]) for i in range(n)]
        emb = self.embed_fn(windows)
        distances = 1.0 - np.einsum("ij,ij->i", emb[:-1], emb[1:])
        threshold = np.percentile(distances, self.percentile)

        groups: list[list[str]] = []
        current = [sentences[0]]
        for i, d in enumerate(distances):
            if d > threshold:
                groups.append(current)
                current = []
            current.append(sentences[i + 1])
        groups.append(current)
        return groups

    def _enforce_sizes(self, groups: list[list[str]]) -> list[list[str]]:
        # 1) split oversized groups
        sized: list[list[str]] = []
        for g in groups:
            cur: list[str] = []
            for s in g:
                if cur and _chars(cur + [s]) > self.max_chars:
                    sized.append(cur)
                    cur = []
                cur.append(s)
            if cur:
                sized.append(cur)

        # 2) merge undersized groups into neighbours (without exceeding max)
        merged: list[list[str]] = []
        for g in sized:
            if merged and _chars(merged[-1]) < self.min_chars and _chars(merged[-1] + g) <= self.max_chars:
                merged[-1] = merged[-1] + g
            else:
                merged.append(g)
        if len(merged) > 1 and _chars(merged[-1]) < self.min_chars and _chars(merged[-2] + merged[-1]) <= self.max_chars:
            merged[-2] = merged[-2] + merged.pop()
        return merged

    def _render(self, groups: list[list[str]]) -> list[str]:
        chunks = []
        for i, g in enumerate(groups):
            prefix = groups[i - 1][-self.overlap :] if (i > 0 and self.overlap > 0) else []
            chunks.append(" ".join(prefix + g))
        return chunks
