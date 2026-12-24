"""Feature-based rubric scorer: handcrafted features + TF-IDF -> one regressor per criterion."""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

from . import CRITERIA, MAX_SCORE, MIN_SCORE
from .features import FEATURE_NAMES, feature_matrix


def round_scores(raw: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(raw), MIN_SCORE, MAX_SCORE).astype(int)


@dataclass
class Prediction:
    raw: dict[str, float]
    scores: dict[str, int]


class RubricScorer:
    """Ridge (default) or gradient boosting regressor per rubric criterion.

    kind:
      - "ridge":    handcrafted features (scaled) + word & char TF-IDF, Ridge regression
      - "gbr":      handcrafted features only, GradientBoostingRegressor
      - "length":   baseline, word count only, linear regression
    """

    def __init__(self, kind: str = "ridge", alpha: float = 3.0, random_state: int = 42):
        if kind not in {"ridge", "gbr", "length"}:
            raise ValueError(f"unknown model kind: {kind}")
        self.kind = kind
        self.alpha = alpha
        self.random_state = random_state
        self.models: dict = {}
        self.fitted = False

    # -- design matrix -------------------------------------------------
    def _design(self, texts, prompt_ids, fit: bool):
        hand = feature_matrix(texts, prompt_ids)
        if self.kind == "length":
            return hand[:, [FEATURE_NAMES.index("log_words")]]
        if fit:
            self.scaler = StandardScaler().fit(hand)
        hand_s = self.scaler.transform(hand)
        if self.kind == "gbr":
            return hand_s
        if fit:
            self.word_tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=4000,
                                              sublinear_tf=True).fit(texts)
            self.char_tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=3,
                                              max_features=4000, sublinear_tf=True).fit(texts)
        return sparse.hstack([sparse.csr_matrix(hand_s), self.word_tfidf.transform(texts),
                              self.char_tfidf.transform(texts)]).tocsr()

    def _new_model(self):
        if self.kind == "ridge":
            return Ridge(alpha=self.alpha)
        if self.kind == "gbr":
            return GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                             random_state=self.random_state)
        return LinearRegression()

    # -- public API ------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> "RubricScorer":
        texts = df["essay"].tolist()
        X = self._design(texts, df.get("prompt_id"), fit=True)
        for c in CRITERIA:
            self.models[c] = self._new_model().fit(X, df[c].to_numpy(float))
        self.fitted = True
        return self

    def predict_raw(self, texts, prompt_ids=None) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("model is not fitted")
        texts = list(texts)
        X = self._design(texts, prompt_ids, fit=False)
        return pd.DataFrame({c: self.models[c].predict(X) for c in CRITERIA})

    def predict(self, texts, prompt_ids=None) -> pd.DataFrame:
        raw = self.predict_raw(texts, prompt_ids)
        return pd.DataFrame({c: round_scores(raw[c].to_numpy()) for c in CRITERIA})

    def predict_one(self, text: str, prompt_id: str | None = None) -> Prediction:
        raw = self.predict_raw([text], [prompt_id]).iloc[0]
        return Prediction(raw={c: float(raw[c]) for c in CRITERIA},
                          scores={c: int(round_scores(np.array([raw[c]]))[0]) for c in CRITERIA})

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str | Path) -> "RubricScorer":
        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, RubricScorer):
            raise TypeError("file does not contain a RubricScorer")
        return obj


def train_test_split_df(df: pd.DataFrame, test_size: float = 0.25, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    cut = int(len(df) * (1 - test_size))
    return df.iloc[idx[:cut]].reset_index(drop=True), df.iloc[idx[cut:]].reset_index(drop=True)
