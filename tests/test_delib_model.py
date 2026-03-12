import numpy as np
from scipy import sparse

from src.sensitive.delib_model import DeliberativeModel


class CountingVectorizer:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def transform(self, texts: list[str]) -> sparse.csr_matrix:
        text_list = list(texts)
        self.calls.append(text_list)
        return sparse.csr_matrix(np.ones((len(text_list), 1), dtype=np.float64))


class StubModel:
    def __init__(self) -> None:
        self.row_counts: list[int] = []

    def predict_proba(self, features: sparse.spmatrix) -> np.ndarray:
        self.row_counts.append(int(features.shape[0]))
        probs = np.linspace(0.2, 0.8, features.shape[0], dtype=np.float64)
        return np.column_stack((1.0 - probs, probs))


def _make_test_model() -> DeliberativeModel:
    model = DeliberativeModel.__new__(DeliberativeModel)
    model.word_vectorizer = CountingVectorizer()
    model.char_vectorizer = CountingVectorizer()
    model.model = StubModel()
    model.meta = {}
    model.numeric_features = ["subjectivity", "non_iia"]
    return model


def test_predict_proba_deduplicates_repeated_text() -> None:
    model = _make_test_model()

    probs = model.predict_proba(["alpha text", "alpha text", "beta text", "alpha text"])

    assert np.allclose(probs, np.array([0.2, 0.2, 0.8, 0.2], dtype=np.float64))
    assert model.word_vectorizer.calls == [["alpha text", "beta text"]]
    assert model.char_vectorizer.calls == [["alpha text", "beta text"]]
    assert model.model.row_counts == [2]


def test_estimate_subjectivity_handles_punctuation_and_blanks() -> None:
    score = DeliberativeModel.estimate_subjectivity("I may, and might... but")
    assert score == 0.4
    assert DeliberativeModel.estimate_subjectivity("  ...  ") == 0.0


def test_numeric_features_follow_feature_order_with_unknown_defaults() -> None:
    model = _make_test_model()
    model.numeric_features = ["non_iia", "subjectivity", "unknown_feature"]

    matrix = model._numeric_features(["We may adjust this"])

    assert matrix.shape == (1, 3)
    assert matrix[0][0] == 0.0
    assert matrix[0][1] > 0.0
    assert matrix[0][2] == 0.0
