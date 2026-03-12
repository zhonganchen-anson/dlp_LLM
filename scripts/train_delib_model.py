"""Train deliberative content model from FOIA-SENTENCE-DATA."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

CURRENT_FILE = Path(__file__).resolve()
REPO_ROOT = CURRENT_FILE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.sensitive.delib_model import DeliberativeModel
from src.sensitive.train_features import (
    combine_features,
    labels_to_binary,
    parse_foia_sentence_data,
    texts,
)


def _runtime_numeric_feature_matrix(texts_: List[str]) -> np.ndarray:
    """Build numeric features available at runtime (subjectivity only)."""
    subjectivity = np.fromiter(
        (DeliberativeModel.estimate_subjectivity(text) for text in texts_),
        dtype=np.float64,
        count=len(texts_),
    )
    return subjectivity.reshape(-1, 1)


def train(args: argparse.Namespace) -> Dict[str, Any]:
    samples = parse_foia_sentence_data(args.dataset)
    if len(samples) < 20:
        raise ValueError(f"Not enough usable training rows in dataset: {len(samples)}")

    labels = [sample.label for sample in samples]
    y = labels_to_binary(labels)

    indices = np.arange(len(samples))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=args.random_state,
        stratify=y,
    )

    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]
    y_train = y[train_idx]
    y_val = y[val_idx]

    word_vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=1,
        max_features=80_000,
        lowercase=True,
        sublinear_tf=True,
    )
    char_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 6),
        min_df=1,
        max_features=80_000,
        lowercase=True,
        sublinear_tf=True,
    )

    train_texts = texts(train_samples)
    val_texts = texts(val_samples)

    x_train_word = word_vectorizer.fit_transform(train_texts)
    x_train_char = char_vectorizer.fit_transform(train_texts)
    x_val_word = word_vectorizer.transform(val_texts)
    x_val_char = char_vectorizer.transform(val_texts)

    x_train_num = _runtime_numeric_feature_matrix(train_texts)
    x_val_num = _runtime_numeric_feature_matrix(val_texts)

    x_train = combine_features(x_train_word, x_train_char, x_train_num)
    x_val = combine_features(x_val_word, x_val_char, x_val_num)

    model = LogisticRegression(
        C=4.0,
        max_iter=5_000,
        solver="liblinear",
        class_weight="balanced",
        random_state=args.random_state,
    )
    model.fit(x_train, y_train)

    y_pred = model.predict(x_val)
    report_text = classification_report(y_val, y_pred, target_names=["D0", "D1"], digits=4)
    report_dict = classification_report(
        y_val, y_pred, target_names=["D0", "D1"], digits=4, output_dict=True
    )
    print(report_text)

    bundle = {
        "word_vectorizer": word_vectorizer,
        "char_vectorizer": char_vectorizer,
        "model": model,
        "meta": {
            "random_state": args.random_state,
            "numeric_features": ["subjectivity"],
            "classes": ["D0", "D1"],
            "model_type": "logistic_regression",
            "training_numeric_mode": "runtime_aligned",
            "vectorizer": {
                "word": {"ngram_range": [1, 2], "min_df": 1, "max_features": 80000},
                "char": {"ngram_range": [2, 6], "min_df": 1, "max_features": 80000},
            },
        },
    }

    model_path = Path(args.model_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(Path(args.dataset).resolve()),
        "dataset_rows": len(samples),
        "train_rows": len(train_samples),
        "val_rows": len(val_samples),
        "random_state": args.random_state,
        "metrics": report_dict,
    }
    meta_path = Path(args.meta_out)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"Saved model bundle: {model_path}")
    print(f"Saved metadata: {meta_path}")
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train FOIA deliberative classifier.")
    parser.add_argument(
        "--dataset",
        default="data/foia_sentence_data.txt",
        help="Path to FOIA sentence data file.",
    )
    parser.add_argument(
        "--model_out",
        default="models/delib_model.joblib",
        help="Output path for joblib model bundle.",
    )
    parser.add_argument(
        "--meta_out",
        default="models/delib_model_meta.json",
        help="Output path for metadata JSON.",
    )
    parser.add_argument("--random_state", type=int, default=42)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
