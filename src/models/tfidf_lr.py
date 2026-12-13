"""TF-IDF (char n-gram) + Logistic Regression baseline."""
from __future__ import annotations

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

LABEL_TO_ID = {"neg": 0, "pos": 1}
ID_TO_LABEL = {0: "neg", 1: "pos"}


class TfidfLRClassifier:
    def __init__(self, C: float = 1.0, max_features: int = 100_000):
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                analyzer="char", ngram_range=(1, 3), max_features=max_features,
                min_df=2, sublinear_tf=True,
            )),
            ("lr", LogisticRegression(C=C, max_iter=1000, class_weight="balanced", n_jobs=14)),
        ])

    def fit(self, texts, labels):
        self.pipeline.fit(texts, [LABEL_TO_ID[y] for y in labels])
        return self

    def predict(self, texts):
        return [ID_TO_LABEL[int(i)] for i in self.pipeline.predict(texts)]

    def predict_proba(self, texts):
        return self.pipeline.predict_proba(texts)

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
