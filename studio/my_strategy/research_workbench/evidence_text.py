"""Local, versioned text embeddings for stock evidence and Chinese queries."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from hashlib import blake2s
import re

import numpy as np

TEXT_DIMENSION = 64
TEXT_VERSION = "evidence-text-hash-v1"

_ALIASES = {
    "wyckoff": ("威科夫", "维科夫", "wyckoff"),
    "wyckoff:spring": ("spring", "弹簧", "下破回收", "假跌破"),
    "wyckoff:upthrust": ("upthrust", "上冲回落", "假突破"),
    "wyckoff:breakout": ("breakout", "放量突破", "向上突破"),
    "wyckoff:breakdown": ("breakdown", "放量跌破", "向下跌破"),
    "chan": ("缠论", "czsc"),
    "chan:pen_up": ("向上笔", "上涨笔", "上升笔"),
    "chan:pen_down": ("向下笔", "下跌笔", "下降笔"),
    "chan:fractal_top": ("顶分型",),
    "chan:fractal_bottom": ("底分型",),
    "chan:zone": ("中枢",),
    "chan:divergence_top": ("顶背驰",),
    "chan:divergence_bottom": ("底背驰",),
    "ict": ("ict", "smc"),
    "ict:fvg": ("fvg", "公允价值缺口", "公平价值缺口"),
    "ict:fvg_bullish": ("多头fvg", "看涨fvg", "多头缺口", "看涨缺口", "bullish fvg"),
    "ict:fvg_bearish": ("空头fvg", "看跌fvg", "空头缺口", "看跌缺口", "bearish fvg"),
    "ict:fvg_active": ("未回补", "活跃缺口"),
}
_TOKEN = re.compile(r"[a-z]+|[\u3400-\u9fff]+")


@lru_cache(maxsize=4096)
def _slot(token: str) -> tuple[int, float]:
    digest = blake2s(token.encode("utf-8"), digest_size=2).digest()
    return digest[0] % TEXT_DIMENSION, 1.0 if digest[1] & 1 else -1.0


def _tokenize(text: str) -> tuple[set[str], set[str]]:
    text = text.casefold()
    words = set(_TOKEN.findall(text))
    concepts = {
        concept for concept, aliases in _ALIASES.items()
        if any(alias in (words if alias.isascii() and alias.isalpha() else text) for alias in aliases)
    }
    terms = {
        item
        for word in words
        for item in (
            (word,) if word.isascii() or len(word) == 1
            else tuple(word[index:index + 2] for index in range(len(word) - 1))
        )
    }
    return terms, concepts


def encode_text(text: str, tags: Sequence[str] = ()) -> np.ndarray:
    """Return a normalized deterministic vector from lexical terms and event concepts."""
    terms, concepts = _tokenize(text)
    for tag in tags:
        concepts.add(tag)
        concepts.add(tag.split(":", 1)[0])
        if tag.startswith("ict:fvg"):
            concepts.add("ict:fvg")
    vector = np.zeros(TEXT_DIMENSION, dtype="<f4")
    for tokens, weight in ((terms, 1.0), (concepts, 4.0)):
        for token in sorted(tokens):
            index, sign = _slot(token)
            vector[index] += sign * weight
    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector /= norm
    return vector
