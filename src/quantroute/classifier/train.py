"""Train the learned classifier on the (profiled) dataset and report held-out accuracy.

Labels come from each ``EvalItem``'s ``difficulty_tier`` / ``task_type`` (in the real pipeline
these are grounded by Phase-0 profiling). We hold out a seeded test split and compare the
learned classifier to the zero-cost ``HeuristicClassifier`` on the same split, so the report
answers "did learning buy us anything?".
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from quantroute.classifier.heuristic import HeuristicClassifier
from quantroute.classifier.learned import LearnedClassifier
from quantroute.contracts import EvalItem


@dataclass
class TrainReport:
    n_train: int
    n_test: int
    learned_tier_accuracy: float
    learned_task_accuracy: float
    heuristic_tier_accuracy: float
    heuristic_task_accuracy: float
    train_seconds: float
    learned_infer_ms_per_item: float
    heuristic_infer_ms_per_item: float
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        return d


def split_items(
    items: list[EvalItem], test_frac: float, seed: int
) -> tuple[list[EvalItem], list[EvalItem]]:
    idx = list(range(len(items)))
    random.Random(seed).shuffle(idx)
    n_test = max(1, int(round(len(items) * test_frac)))
    test_idx = set(idx[:n_test])
    train = [items[i] for i in idx if i not in test_idx]
    test = [items[i] for i in idx if i in test_idx]
    return train, test


def _accuracy(classifier, items: list[EvalItem]) -> tuple[float, float, float]:
    """Return (tier_acc, task_acc, mean_infer_ms)."""
    n = len(items)
    if n == 0:
        return 0.0, 0.0, 0.0
    tier_hits = task_hits = 0
    total_ms = 0.0
    for it in items:
        co = classifier.classify(it)
        total_ms += co.classifier_latency_ms
        tier_hits += int(co.tier.value == it.difficulty_tier.value)
        task_hits += int(co.task_type == it.task_type)
    return tier_hits / n, task_hits / n, total_ms / n


def train_classifier(
    items: list[EvalItem], *, test_frac: float = 0.25, seed: int = 0
) -> tuple[LearnedClassifier, TrainReport]:
    train, test = split_items(items, test_frac, seed)

    t0 = time.perf_counter()
    model = LearnedClassifier.fit(
        prompts=[it.prompt for it in train],
        tier_labels=[it.difficulty_tier.value for it in train],
        task_labels=[it.task_type for it in train],
    )
    train_seconds = time.perf_counter() - t0

    l_tier, l_task, l_ms = _accuracy(model, test)
    h = HeuristicClassifier()
    h_tier, h_task, h_ms = _accuracy(h, test)

    report = TrainReport(
        n_train=len(train),
        n_test=len(test),
        learned_tier_accuracy=l_tier,
        learned_task_accuracy=l_task,
        heuristic_tier_accuracy=h_tier,
        heuristic_task_accuracy=h_task,
        train_seconds=train_seconds,
        learned_infer_ms_per_item=l_ms,
        heuristic_infer_ms_per_item=h_ms,
    )
    return model, report
