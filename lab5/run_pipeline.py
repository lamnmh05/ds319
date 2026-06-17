from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from smart_search import (
    SemanticSearcher,
    build_search_dataframe,
    evaluate_rankings,
    keyword_search,
    load_docs,
    load_queries,
    summarize_hits,
)
from smart_search.data import missing_rate
from smart_search.vector_db import build_chroma_collection, chroma_search


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    docs = load_docs(DATA_DIR / "docs.json")
    queries = load_queries(DATA_DIR / "query.json")
    df = build_search_dataframe(docs)

    write_dataset_outputs(df)

    eval_queries = queries[:10]
    keyword_results = evaluate_rankings(
        eval_queries,
        lambda query, top_k, filter_spec: keyword_search(query, df, top_k, filter_spec),
    )
    keyword_results.to_csv(OUTPUT_DIR / "keyword_eval.csv", index=False, encoding="utf-8-sig")

    local_files_only = os.environ.get("HF_HUB_OFFLINE") == "1"
    semantic = SemanticSearcher(local_files_only=local_files_only).fit(df)
    semantic_results = evaluate_rankings(
        eval_queries,
        lambda query, top_k, filter_spec: semantic.search(query, top_k, filter_spec),
    )
    semantic_results.to_csv(OUTPUT_DIR / "semantic_eval.csv", index=False, encoding="utf-8-sig")

    all_keyword = evaluate_rankings(
        queries,
        lambda query, top_k, filter_spec: keyword_search(query, df, top_k, filter_spec),
    )
    all_semantic = evaluate_rankings(
        queries,
        lambda query, top_k, filter_spec: semantic.search(query, top_k, filter_spec),
    )
    filtered_semantic = evaluate_rankings(
        queries,
        lambda query, top_k, filter_spec: semantic.search(query, top_k, filter_spec),
        use_filters=True,
    )

    collection = build_chroma_collection(docs, df)
    chroma_sample = pd.DataFrame(chroma_search(queries[0]["query"], collection, top_k=5))
    chroma_sample.to_csv(OUTPUT_DIR / "chroma_sample.csv", index=False, encoding="utf-8-sig")

    metadata_queries = [item for item in queries if item["group"] == "metadata_filter"]
    metadata_filter_results = evaluate_rankings(
        metadata_queries,
        lambda query, top_k, filter_spec: semantic.search(query, top_k, filter_spec),
        use_filters=True,
    )
    metadata_filter_results.to_csv(
        OUTPUT_DIR / "metadata_filter_eval.csv", index=False, encoding="utf-8-sig"
    )

    summary = pd.concat(
        [
            summarize_hits(all_keyword, "keyword"),
            summarize_hits(all_semantic, "semantic_cosine"),
            summarize_hits(filtered_semantic, "semantic_with_metadata_filter"),
        ],
        ignore_index=True,
    )
    summary.to_csv(OUTPUT_DIR / "hit_summary.csv", index=False, encoding="utf-8-sig")


def write_dataset_outputs(df: pd.DataFrame) -> None:
    overview = pd.DataFrame(
        [
            {"metric": "items", "value": len(df)},
            {"metric": "fields", "value": len(df.columns)},
            {"metric": "items_with_deadline", "value": int((df["deadline"] != "").sum())},
            {
                "metric": "media_items",
                "value": int(df["type"].isin(["image", "audio", "video"]).sum()),
            },
        ]
    )
    overview.to_csv(OUTPUT_DIR / "dataset_overview.csv", index=False, encoding="utf-8-sig")
    df["type"].value_counts().rename_axis("type").reset_index(name="count").to_csv(
        OUTPUT_DIR / "type_counts.csv", index=False, encoding="utf-8-sig"
    )
    df["extension"].value_counts().rename_axis("extension").reset_index(name="count").to_csv(
        OUTPUT_DIR / "extension_counts.csv", index=False, encoding="utf-8-sig"
    )
    df["category"].value_counts().rename_axis("category").reset_index(name="count").to_csv(
        OUTPUT_DIR / "category_counts.csv", index=False, encoding="utf-8-sig"
    )
    missing_rate(
        df,
        ["title", "desc", "textData", "transcript", "people", "organizations", "tags", "deadline"],
    ).to_csv(OUTPUT_DIR / "missing_rate.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
