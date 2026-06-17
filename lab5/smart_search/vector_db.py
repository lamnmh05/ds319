from __future__ import annotations

from typing import Any

import pandas as pd

from .data import flatten_metadata


def build_chroma_collection(
    docs: list[dict[str, Any]],
    df: pd.DataFrame,
    collection_name: str = "student_archive_pa2",
):
    import chromadb

    client = chromadb.Client()
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(collection_name)
    doc_by_id = {doc["id"]: doc for doc in docs}
    collection.add(
        ids=df["id"].tolist(),
        documents=df["search_text"].tolist(),
        metadatas=[flatten_metadata(doc_by_id[item_id]) for item_id in df["id"]],
    )
    return collection


def chroma_search(
    query: str,
    collection,
    top_k: int = 5,
    where: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    results = collection.query(query_texts=[query], n_results=top_k, where=where)
    output = []
    for i, item_id in enumerate(results["ids"][0], start=1):
        metadata = results["metadatas"][0][i - 1]
        distance = results["distances"][0][i - 1] if "distances" in results else None
        output.append(
            {
                "rank": i,
                "id": item_id,
                "title": metadata.get("title", ""),
                "type": metadata.get("type", ""),
                "category": metadata.get("category", ""),
                "date": metadata.get("date", ""),
                "source": metadata.get("source", ""),
                "distance": distance,
            }
        )
    return output
