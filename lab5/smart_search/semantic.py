from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .filters import apply_metadata_filter


class SemanticSearcher:
    def __init__(
        self,
        model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
        local_files_only: bool = False,
    ):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, local_files_only=local_files_only)
        self.df: pd.DataFrame | None = None
        self.embeddings: np.ndarray | None = None

    def fit(self, df: pd.DataFrame) -> "SemanticSearcher":
        self.df = df.reset_index(drop=True).copy()
        embeddings = self.model.encode(
            self.df["search_text"].tolist(),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self.embeddings = np.asarray(embeddings)
        return self

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_spec: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if self.df is None or self.embeddings is None:
            raise RuntimeError("SemanticSearcher.fit must be called first")
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        scores = self.embeddings @ query_embedding
        rows = self.df.assign(score=scores).to_dict("records")
        rows = apply_metadata_filter(rows, filter_spec or {})
        rows.sort(key=lambda item: (-float(item["score"]), item["id"]))
        results = [
            {
                "id": row["id"],
                "title": row["title"],
                "type": row["type"],
                "category": row["category"],
                "date": row["date"],
                "source": row["source"],
                "score": round(float(row["score"]), 4),
                "rank": i,
            }
            for i, row in enumerate(rows[:top_k], start=1)
        ]
        return results
