from __future__ import annotations

from typing import Any, Callable

import pandas as pd


SearchFn = Callable[[str, int, dict[str, Any] | None], list[dict[str, Any]]]


def evaluate_rankings(
    queries: list[dict[str, Any]],
    search_fn: SearchFn,
    top_k: int = 5,
    use_filters: bool = False,
) -> pd.DataFrame:
    rows = []
    for query in queries:
        filter_spec = query.get("suggested_filter") if use_filters else None
        results = search_fn(query["query"], top_k, filter_spec)
        retrieved_ids = [item["id"] for item in results]
        expected_top1 = query["expected_top1_id"]
        expected_ids = set(query["expected_item_ids"])
        rows.append(
            {
                "query_id": query["query_id"],
                "group": query["group"],
                "query": query["query"],
                "expected_top1_id": expected_top1,
                "top1_id": retrieved_ids[0] if retrieved_ids else "",
                "top5_ids": ", ".join(retrieved_ids[:5]),
                "hit@1": int(bool(retrieved_ids) and retrieved_ids[0] == expected_top1),
                "hit@5": int(any(item_id in expected_ids for item_id in retrieved_ids[:5])),
            }
        )
    return pd.DataFrame(rows)


def summarize_hits(results: pd.DataFrame, method_name: str) -> pd.DataFrame:
    by_group = (
        results.groupby("group")[["hit@1", "hit@5"]]
        .mean()
        .reset_index()
        .assign(method=method_name)
    )
    overall = pd.DataFrame(
        [
            {
                "group": "overall",
                "hit@1": results["hit@1"].mean(),
                "hit@5": results["hit@5"].mean(),
                "method": method_name,
            }
        ]
    )
    return pd.concat([overall, by_group], ignore_index=True)[
        ["method", "group", "hit@1", "hit@5"]
    ].round(3)
