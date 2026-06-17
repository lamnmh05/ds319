from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


REQUIRED_DOC_FIELDS = {
    "id",
    "title",
    "type",
    "extension",
    "category",
    "date",
    "desc",
    "textData",
    "transcript",
    "people",
    "organizations",
    "tags",
    "source",
    "metadata",
}

REQUIRED_QUERY_FIELDS = {
    "query_id",
    "query",
    "group",
    "expected_item_ids",
    "expected_top1_id",
    "suggested_filter",
    "reason",
}


def load_json(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON array")
    return data


def load_docs(path: str | Path = "lab5/data/docs.json") -> list[dict[str, Any]]:
    docs = load_json(path)
    _validate_required_fields(docs, REQUIRED_DOC_FIELDS, "doc")
    return docs


def load_queries(path: str | Path = "lab5/data/query.json") -> list[dict[str, Any]]:
    queries = load_json(path)
    _validate_required_fields(queries, REQUIRED_QUERY_FIELDS, "query")
    return queries


def _validate_required_fields(
    rows: list[dict[str, Any]], required: set[str], row_name: str
) -> None:
    missing: list[str] = []
    for i, row in enumerate(rows):
        row_id = row.get("id") or row.get("query_id") or str(i)
        for field in sorted(required - set(row)):
            missing.append(f"{row_name} {row_id}: {field}")
    if missing:
        raise ValueError("Missing fields: " + "; ".join(missing[:10]))


def build_search_dataframe(docs: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for doc in docs:
        flat = dict(doc)
        metadata = doc.get("metadata") or {}
        for key in ["semester", "location", "priority", "deadline"]:
            flat[key] = metadata.get(key, "")
        flat["search_text"] = build_search_text(doc)
        rows.append(flat)
    return pd.DataFrame(rows)


def build_search_text(doc: dict[str, Any]) -> str:
    parts: list[str] = []
    for field in ["title", "desc", "category", "textData", "transcript"]:
        value = doc.get(field)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    for field in ["people", "organizations", "tags"]:
        value = doc.get(field)
        if isinstance(value, list):
            parts.extend(str(item).strip() for item in value if str(item).strip())
    return "\n".join(parts)


def flatten_metadata(doc: dict[str, Any]) -> dict[str, str]:
    metadata = doc.get("metadata") or {}
    flat = {
        "id": doc["id"],
        "title": doc["title"],
        "type": doc["type"],
        "extension": doc["extension"],
        "category": doc["category"],
        "date": doc["date"],
        "source": doc["source"],
        "semester": metadata.get("semester", ""),
        "location": metadata.get("location", ""),
        "priority": metadata.get("priority", ""),
        "deadline": metadata.get("deadline", ""),
    }
    return {key: str(value) for key, value in flat.items()}


def missing_rate(df: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    rows = []
    for field in fields:
        series = df[field] if field in df else pd.Series([], dtype=object)
        missing = series.apply(_is_missing).sum() if len(series) else len(df)
        rows.append(
            {
                "field": field,
                "missing_count": int(missing),
                "missing_rate": round(float(missing) / len(df), 3) if len(df) else 0,
            }
        )
    return pd.DataFrame(rows)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, list):
        return len(value) == 0
    if isinstance(value, dict):
        return len(value) == 0
    return False
