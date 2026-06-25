"""Tests for the scorers and the sim-correct short-circuit."""

from quantroute.contracts import EvalItem, LaneResponse
from quantroute.eval.scorers import (
    code_exec,
    exact_match,
    multiple_choice,
    numeric_match,
    score_response,
)


def _item(**kw) -> EvalItem:
    base = dict(request_id="t", prompt="p", task_type="qa", difficulty_tier="easy")
    base.update(kw)
    return EvalItem(**base)


def test_exact_match_contained_and_normalized():
    item = _item(answer="Paris")
    assert exact_match(item, "The capital is Paris.") == 1.0
    assert exact_match(item, "paris") == 1.0
    assert exact_match(item, "London") == 0.0


def test_numeric_match_handles_marker_and_commas():
    item = _item(task_type="reason", answer="190")
    assert numeric_match(item, "the total is #### 190") == 1.0
    assert numeric_match(item, "answer: 1,900") == 0.0
    assert numeric_match(item, "approximately 190 miles total") == 1.0


def test_multiple_choice_by_letter_and_text():
    item = _item(
        task_type="knowledge",
        choices=["Venus", "Mars", "Jupiter", "Mercury"],
        answer_index=1,
    )
    assert multiple_choice(item, "The answer is B") == 1.0
    assert multiple_choice(item, "It is Mars.") == 1.0
    assert multiple_choice(item, "The answer is A") == 0.0


def test_code_exec_pass_and_fail():
    item = _item(
        task_type="code",
        entry_point="add",
        test_code="assert add(2, 3) == 5\nassert add(0, 0) == 0",
    )
    good = "```python\ndef add(a, b):\n    return a + b\n```"
    bad = "def add(a, b):\n    return a - b"
    assert code_exec(item, good) == 1.0
    assert code_exec(item, bad) == 0.0


def test_code_exec_times_out():
    item = _item(task_type="code", entry_point="f", test_code="f()")
    spin = "def f():\n    while True:\n        pass"
    assert code_exec(item, spin, timeout_s=1.0) == 0.0


def test_score_response_uses_sim_correct_when_present():
    item = _item(answer="Paris")
    resp_ok = LaneResponse(request_id="t", lane="L", output="garbage", sim_correct=True, latency_ms=1)
    resp_bad = LaneResponse(request_id="t", lane="L", output="Paris", sim_correct=False, latency_ms=1)
    score_ok, correct_ok = score_response(item, resp_ok, "exact_match", tau=0.5)
    score_bad, correct_bad = score_response(item, resp_bad, "exact_match", tau=0.5)
    assert score_ok == 1.0 and correct_ok is True
    assert score_bad == 0.0 and correct_bad is False


def test_score_response_falls_back_to_scorer():
    item = _item(answer="Paris")
    resp = LaneResponse(request_id="t", lane="L", output="It is Paris", sim_correct=None, latency_ms=1)
    score, correct = score_response(item, resp, "exact_match", tau=0.5)
    assert score == 1.0 and correct is True
