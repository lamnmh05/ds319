from __future__ import annotations

from typing import Any


def apply_metadata_filter(rows: list[dict[str, Any]], filter_spec: dict[str, Any]) -> list[dict[str, Any]]:
    if not filter_spec:
        return rows
    return [row for row in rows if match_metadata_filter(row, filter_spec)]


def match_metadata_filter(row: dict[str, Any], filter_spec: dict[str, Any]) -> bool:
    for key, expected in filter_spec.items():
        value = _get_value(row, key)
        if isinstance(expected, dict):
            if not _match_range(str(value or ""), expected):
                return False
        elif str(value).lower() != str(expected).lower():
            return False
    return True


def _get_value(row: dict[str, Any], key: str) -> Any:
    if key.startswith("metadata."):
        metadata = row.get("metadata") or {}
        return metadata.get(key.split(".", 1)[1], "")
    return row.get(key, "")


def _match_range(value: str, rule: dict[str, Any]) -> bool:
    if "$gte" in rule and value < str(rule["$gte"]):
        return False
    if "$lte" in rule and value > str(rule["$lte"]):
        return False
    return True
