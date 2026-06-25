"""Learned difficulty classifier (lightweight, scikit-learn, no torch).

A drop-in replacement for ``HeuristicClassifier`` with the same ``classify(item) ->
ClassifierOutput`` surface. Features are TF-IDF over word (1-2gram) and character (3-5gram)
n-grams; two logistic-regression heads predict the difficulty ``tier`` and the ``task_type``.

This keeps the project fully offline and ~instant to train on a laptop. A fine-tuned
DeBERTa-v3-small is the natural future swap: implement the same ``classify`` method behind a
new class and nothing downstream changes.

``scikit-learn``/``joblib`` are imported lazily (inside ``fit``/``save``/``load``) so importing
this module never hard-requires the ``[learn]`` extra.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from quantroute.contracts import TIER_ORDER, ClassifierOutput, DifficultyTier, EvalItem

_TIER_INDEX = {t: i for i, t in enumerate(TIER_ORDER)}
_MAX_TIER_INDEX = len(TIER_ORDER) - 1


def _build_vectorizer():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion

    return FeatureUnion(
        [
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
        ]
    )


class LearnedClassifier:
    """TF-IDF + logistic-regression difficulty/task classifier."""

    def __init__(self, vectorizer, tier_model, task_model) -> None:
        self._vec = vectorizer
        self._tier = tier_model
        self._task = task_model
        # ordered tier class labels as the model knows them
        self._tier_classes = [str(c) for c in tier_model.classes_]

    # --- training -------------------------------------------------------------------

    @classmethod
    def fit(
        cls,
        prompts: list[str],
        tier_labels: list[str],
        task_labels: list[str],
    ) -> "LearnedClassifier":
        from sklearn.linear_model import LogisticRegression

        vec = _build_vectorizer()
        X = vec.fit_transform(prompts)
        tier_model = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X, tier_labels)
        task_model = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X, task_labels)
        return cls(vec, tier_model, task_model)

    # --- inference ------------------------------------------------------------------

    def classify(self, item: EvalItem) -> ClassifierOutput:
        t0 = time.perf_counter()
        X = self._vec.transform([item.prompt])

        tier_proba = self._tier.predict_proba(X)[0]
        best_i = int(tier_proba.argmax())
        tier_str = self._tier_classes[best_i]
        confidence = float(tier_proba[best_i])

        # expected tier index -> a continuous difficulty in [0, 1]
        exp_idx = sum(p * _TIER_INDEX.get(c, 0) for p, c in zip(tier_proba, self._tier_classes))
        difficulty = float(exp_idx / _MAX_TIER_INDEX) if _MAX_TIER_INDEX else 0.0

        task_type = str(self._task.predict(X)[0])
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return ClassifierOutput(
            request_id=item.request_id,
            difficulty=max(0.0, min(1.0, difficulty)),
            tier=DifficultyTier(tier_str),
            task_type=task_type,
            confidence=max(0.0, min(1.0, confidence)),
            classifier_latency_ms=latency_ms,
        )

    # --- persistence ----------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"vectorizer": self._vec, "tier_model": self._tier, "task_model": self._task},
            path,
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "LearnedClassifier":
        import joblib

        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(
                f"No trained classifier at {p}. Run quantroute-train-classifier first."
            )
        blob = joblib.load(p)
        return cls(blob["vectorizer"], blob["tier_model"], blob["task_model"])
