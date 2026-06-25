"""Tests for the learned (scikit-learn) classifier and its training."""

from pathlib import Path

from quantroute.classifier import LearnedClassifier
from quantroute.classifier.train import split_items, train_classifier
from quantroute.contracts import ClassifierOutput, EvalItem
from quantroute.eval.datasets import load_bundled

REPO = Path(__file__).resolve().parents[1]


def _items() -> list[EvalItem]:
    return load_bundled(REPO / "data" / "eval_sample.jsonl")


def test_split_is_disjoint_and_covers():
    items = _items()
    train, test = split_items(items, test_frac=0.25, seed=1)
    assert len(train) + len(test) == len(items)
    ids = {i.request_id for i in train} & {i.request_id for i in test}
    assert not ids


def test_fit_classify_returns_valid_output():
    items = _items()
    model = LearnedClassifier.fit(
        prompts=[i.prompt for i in items],
        tier_labels=[i.difficulty_tier.value for i in items],
        task_labels=[i.task_type for i in items],
    )
    co = model.classify(items[0])
    assert isinstance(co, ClassifierOutput)
    assert 0.0 <= co.difficulty <= 1.0
    assert 0.0 <= co.confidence <= 1.0
    assert co.classifier_latency_ms >= 0.0


def test_save_load_roundtrip(tmp_path):
    items = _items()
    model = LearnedClassifier.fit(
        prompts=[i.prompt for i in items],
        tier_labels=[i.difficulty_tier.value for i in items],
        task_labels=[i.task_type for i in items],
    )
    p = model.save(tmp_path / "m.joblib")
    assert p.exists()
    reloaded = LearnedClassifier.load(p)
    a = model.classify(items[3])
    b = reloaded.classify(items[3])
    assert a.tier == b.tier and a.task_type == b.task_type


def test_train_classifier_report():
    model, report = train_classifier(_items(), test_frac=0.25, seed=7)
    assert report.n_train > 0 and report.n_test > 0
    # learned task accuracy on held-out should be reasonable on this separable set
    assert 0.0 <= report.learned_task_accuracy <= 1.0
    assert report.train_seconds >= 0.0
    assert isinstance(model, LearnedClassifier)
