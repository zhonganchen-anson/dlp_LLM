"""Keyword-based heuristics for business sensitivity."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List


@dataclass
class KeywordHit:
    keyword: str
    source: str
    location: str
    snippet: str


def _snippet(text: str, start: int, end: int, window: int = 60) -> str:
    left = max(0, start - window)
    right = min(len(text), end + window)
    return text[left:right].replace("\n", " ").strip()


def find_keyword_hits(
    text: str,
    keywords: Iterable[str],
    source: str,
    location: str,
) -> List[KeywordHit]:
    hits: List[KeywordHit] = []
    for keyword in keywords:
        pattern = re.compile(rf"\b{re.escape(keyword)}\b", flags=re.IGNORECASE)
        for match in pattern.finditer(text):
            hits.append(
                KeywordHit(
                    keyword=keyword,
                    source=source,
                    location=location,
                    snippet=_snippet(text, match.start(), match.end()),
                )
            )
    return hits

