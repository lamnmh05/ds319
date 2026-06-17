from __future__ import annotations

import re
import unicodedata
from typing import Any

import pandas as pd

from .filters import apply_metadata_filter


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().replace("đ", "d")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def keyword_search(
    query: str,
    df: pd.DataFrame,
    top_k: int = 5,
    filter_spec: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rows = df.to_dict("records")
    rows = apply_metadata_filter(rows, filter_spec or {})
    query_norm = normalize_text(query)
    query_tokens = set(query_norm.split())
    results = []
    for row in rows:
        text_norm = normalize_text(row["search_text"])
        text_tokens = set(text_norm.split())
        overlap = len(query_tokens & text_tokens)
        phrase_bonus = 2 if query_norm and query_norm in text_norm else 0
        score = overlap + phrase_bonus
        if score > 0:
            results.append(_result_row(row, score))
    results.sort(key=lambda item: (-item["score"], item["id"]))
    return _with_rank(results[:top_k])


def _result_row(row: dict[str, Any], score: float) -> dict[str, Any]:
    return {
        "id": row["id"],
        "title": row["title"],
        "type": row["type"],
        "category": row["category"],
        "date": row["date"],
        "source": row["source"],
        "score": round(float(score), 4),
    }


def _with_rank(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for i, item in enumerate(results, start=1):
        item["rank"] = i
    return results
