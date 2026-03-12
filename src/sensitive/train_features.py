"""Dataset parsing and feature assembly for deliberative classifier training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
from scipy import sparse


@dataclass
class FoiaSample:
    label: str
    text: str
    always_deliberative: int
    non_iia: float
    sentiment: float
    subjectivity: float


def _to_int(raw: str) -> int:
    raw = raw.strip()
    if raw == "":
        return 0
    try:
        return int(float(raw))
    except ValueError:
        return 0


def _to_float(raw: str) -> float:
    raw = raw.strip()
    if raw == "":
        return 0.0
    try:
        return float(raw)
    except ValueError:
        return 0.0


def _parse_line(line: str) -> FoiaSample | None:
    clean = line.strip()
    if not clean:
        return None

    parts = clean.split("|")
    if len(parts) < 6:
        parts += [""] * (6 - len(parts))

    if all(part.strip() == "" for part in parts):
        return None

    label = parts[0].strip().upper()
    if label not in {"D0", "D1"}:
        return None

    sentence = "|".join(parts[1:-4]).strip() if len(parts) > 5 else parts[1].strip()
    if not sentence:
        return None

    always_delib = _to_int(parts[-4])
    non_iia = _to_float(parts[-3])
    sentiment = _to_float(parts[-2])
    subjectivity = _to_float(parts[-1])

    return FoiaSample(
        label=label,
        text=sentence,
        always_deliberative=always_delib,
        non_iia=non_iia,
        sentiment=sentiment,
        subjectivity=subjectivity,
    )


def parse_foia_sentence_data(path: str | Path) -> List[FoiaSample]:
    """Parse FOIA sentence dataset while skipping separators/blank rows."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    samples: List[FoiaSample] = []
    with dataset_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            sample = _parse_line(line)
            if sample is not None:
                samples.append(sample)
    return samples


def labels_to_binary(labels: Sequence[str]) -> np.ndarray:
    return np.array([1 if label == "D1" else 0 for label in labels], dtype=np.int64)


def sample_weights(samples: Sequence[FoiaSample], deliberative_weight: float = 3.0) -> np.ndarray:
    return np.array(
        [deliberative_weight if sample.always_deliberative == 1 else 1.0 for sample in samples],
        dtype=np.float64,
    )


def numeric_feature_matrix(samples: Sequence[FoiaSample]) -> np.ndarray:
    return np.array(
        [[sample.subjectivity, sample.non_iia] for sample in samples],
        dtype=np.float64,
    )


def combine_features(
    word_features: sparse.spmatrix,
    char_features: sparse.spmatrix,
    numeric_features: np.ndarray,
) -> sparse.csr_matrix:
    numeric_sparse = sparse.csr_matrix(numeric_features)
    return sparse.hstack([word_features, char_features, numeric_sparse], format="csr")


def texts(samples: Iterable[FoiaSample]) -> List[str]:
    return [sample.text for sample in samples]

