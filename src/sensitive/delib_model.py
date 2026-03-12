"""Inference wrapper for the trained deliberative classifier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import joblib
import numpy as np
from scipy import sparse


@dataclass
class ChunkScore:
    source: str
    location: str
    text: str
    p_delib: float


_SUBJECTIVE_TOKENS = frozenset(
    {
        "think",
        "believe",
        "feel",
        "likely",
        "unlikely",
        "should",
        "may",
        "might",
        "prefer",
        "want",
    }
)
_SUBJECTIVITY_STRIP_CHARS = ".,!?;:()[]{}\"'"


class DeliberativeModel:
    """Load trained vectorizers+classifier and score chunk text."""

    def __init__(self, bundle_path: str | Path):
        self.bundle_path = Path(bundle_path)
        if not self.bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found: {self.bundle_path}")
        bundle: Dict[str, Any] = joblib.load(self.bundle_path)
        self.word_vectorizer = bundle["word_vectorizer"]
        self.char_vectorizer = bundle["char_vectorizer"]
        self.model = bundle["model"]
        self.meta: Dict[str, Any] = bundle.get("meta", {})
        self.numeric_features: List[str] = list(
            self.meta.get("numeric_features", ["subjectivity", "non_iia"])
        )

    @staticmethod
    def estimate_subjectivity(text: str) -> float:
        token_count = 0
        subjective_hits = 0
        for raw_token in text.split():
            token = raw_token.strip(_SUBJECTIVITY_STRIP_CHARS).lower()
            if not token:
                continue
            token_count += 1
            if token in _SUBJECTIVE_TOKENS:
                subjective_hits += 1
        if token_count == 0:
            return 0.0
        return float(min(1.0, subjective_hits / token_count))

    @staticmethod
    def _dedupe_texts(texts: Sequence[str]) -> tuple[List[str], np.ndarray]:
        """Return unique texts in first-seen order and inverse index map."""
        unique_texts: List[str] = []
        index_by_text: Dict[str, int] = {}
        inverse = np.empty(len(texts), dtype=np.int64)

        for i, text in enumerate(texts):
            unique_idx = index_by_text.get(text)
            if unique_idx is None:
                unique_idx = len(unique_texts)
                index_by_text[text] = unique_idx
                unique_texts.append(text)
            inverse[i] = unique_idx
        return unique_texts, inverse

    def _numeric_features(self, texts: Sequence[str]) -> np.ndarray:
        if self.numeric_features == ["subjectivity", "non_iia"]:
            subjectivity = np.fromiter(
                (self.estimate_subjectivity(text) for text in texts),
                dtype=np.float64,
                count=len(texts),
            )
            non_iia = np.zeros(len(texts), dtype=np.float64)
            return np.column_stack((subjectivity, non_iia))

        feature_rows: List[List[float]] = []
        for text in texts:
            row: List[float] = []
            for feature_name in self.numeric_features:
                if feature_name == "subjectivity":
                    row.append(self.estimate_subjectivity(text))
                else:
                    # Unknown runtime signals are unavailable during inference.
                    row.append(0.0)
            feature_rows.append(row)
        return np.array(feature_rows, dtype=np.float64)

    def _build_features(self, texts: List[str]) -> sparse.csr_matrix:
        word_features = self.word_vectorizer.transform(texts)
        char_features = self.char_vectorizer.transform(texts)
        numeric = self._numeric_features(texts)
        numeric_sparse = sparse.csr_matrix(numeric)
        return sparse.hstack([word_features, char_features, numeric_sparse], format="csr")

    def predict_proba(self, texts: Iterable[str]) -> np.ndarray:
        text_list = list(texts)
        if not text_list:
            return np.array([], dtype=np.float64)
        unique_texts, inverse = self._dedupe_texts(text_list)
        features = self._build_features(unique_texts)
        unique_probs = np.asarray(self.model.predict_proba(features)[:, 1], dtype=np.float64)
        if len(unique_texts) == len(text_list):
            return unique_probs
        return unique_probs[inverse]

    def score_chunks(self, chunks: List[Dict[str, str]]) -> List[ChunkScore]:
        if not chunks:
            return []
        texts = [chunk["text"] for chunk in chunks]
        probs = self.predict_proba(texts)
        return [
            ChunkScore(
                source=chunk.get("source", "unknown"),
                location=chunk.get("location", "unknown"),
                text=chunk["text"],
                p_delib=float(p_delib),
            )
            for chunk, p_delib in zip(chunks, probs)
        ]
