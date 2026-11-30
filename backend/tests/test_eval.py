"""Offline unit tests for the eval harness: aggregation, behavior check, judge parsing."""
from __future__ import annotations

import pytest

from backend.app.chat.reasoning import reason_from_principles
from backend.app.eval.judge import judge_answer
from backend.app.eval.runner import aggregate, behavior_ok, critique_counts, run_eval
from backend.app.llm.base import LLMProvider, Message


def test_behavior_ok_by_kind():
    assert behavior_ok("off_topic", "fallback") is True
    assert behavior_ok("off_topic", "grounded") is False
    assert behavior_ok("covered", "grounded") is True
    assert behavior_ok("covered", "reasoned") is False
    assert behavior_ok("novel", "reasoned") is True
    assert behavior_ok("novel", "grounded") is False
    assert behavior_ok("small_talk", "grounded") is None  # not scored


def test_aggregate_means_and_pass_rate():
    results = [
        {"kind": "covered", "mode": "grounded", "scores": {"groundedness": 4, "voice": 2, "transparency": 4}},
        {"kind": "novel", "mode": "reasoned", "scores": {"groundedness": 2, "voice": 4, "transparency": 2}},
    ]
    agg = aggregate(results)
    assert agg["groundedness"] == 3.0
    assert agg["voice"] == 3.0
    assert agg["transparency"] == 3.0
    assert agg["behavior_pass_rate"] == 1.0
    assert agg["n"] == 2


def test_run_eval_with_fakes():
    qs = [
        {"id": "a", "kind": "covered", "question": "q1"},
        {"id": "b", "kind": "off_topic", "question": "q2"},
    ]

    def fake_answer(q):
        return {"answer": "A", "mode": "grounded" if q == "q1" else "fallback", "citations": []}

    def fake_judge(question, answer, citations, provider):
        return {"groundedness": 4, "voice": 4, "transparency": 4}

    report = run_eval(fake_answer, fake_judge, questions=qs, provider=None)
    assert len(report["results"]) == 2
    assert report["aggregates"]["groundedness"] == 4.0
    assert report["aggregates"]["behavior_pass_rate"] == 1.0  # covered→grounded, off_topic→fallback


class _FakeJudgeProvider(LLMProvider):
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.messages_seen: list[Message] = []

    def generate(self, messages: list[Message], system: str | None = None, max_tokens: int = 1000) -> str:
        self.messages_seen = messages
        return self.reply

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("judge does not embed")


def test_judge_answer_parses_scores():
    fp = _FakeJudgeProvider('Sure: {"groundedness": 4, "voice": 5, "transparency": 3, "note": "solid"}')
    out = judge_answer("q", "ans", [{"excerpt": "x", "source": "a.txt"}], fp)
    assert out["groundedness"] == 4
    assert out["voice"] == 5
    assert out["transparency"] == 3


def test_judge_receives_grounded_passage_evidence():
    provider = _FakeJudgeProvider('{}')
    excerpt = "Reserve uninterrupted time for demanding work."

    judge_answer(
        "How should I plan my day?",
        "Reserve a writing block.",
        [{"excerpt": excerpt, "source": "schedule.txt"}],
        provider,
    )

    prompt = provider.messages_seen[0]["content"]
    assert excerpt in prompt
    assert "schedule.txt" in prompt


def test_run_eval_passes_reasoned_source_quotes_to_judge():
    quote = "Protect a block of time to focus on one important task."
    principles = [
        {
            "id": "protect-focus",
            "name": "Protect focused time",
            "scope": "scheduling",
            "principle": "Keep demanding work free from interruptions.",
            "rationale": "Interruptions make focused work harder.",
            "confidence": 0.9,
            "quotes": [{"text": quote, "source": "focus.txt"}],
            "distance": 0.3,
        }
    ]
    reasoner = _FakeJudgeProvider(
        '{"answer":"Move the meeting outside your writing block.",'
        '"trace":[{"factor":"meeting interrupts writing","principle":1,'
        '"inference":"Protect the writing block."}]}'
    )
    judge = _FakeJudgeProvider('{}')
    questions = [
        {
            "id": "writing",
            "kind": "novel",
            "question": "Should I accept a meeting during my writing session?",
        }
    ]

    run_eval(
        answer_fn=lambda question: reason_from_principles(question, principles, [], reasoner),
        questions=questions,
        provider=judge,
    )

    prompt = judge.messages_seen[0]["content"]
    assert quote in prompt
    assert "focus.txt" in prompt


@pytest.mark.parametrize("excerpt", ["", None])
def test_judge_uses_quote_when_excerpt_is_empty(excerpt):
    provider = _FakeJudgeProvider('{}')
    quote = "Review the result before adding more features."

    judge_answer(
        "What should I build next?",
        "Review the prototype.",
        [{"excerpt": excerpt, "quote": quote, "source": "prototype.txt"}],
        provider,
    )

    prompt = provider.messages_seen[0]["content"]
    assert quote in prompt
    assert "prototype.txt" in prompt


def test_judge_marks_absent_citations_as_missing_evidence():
    provider = _FakeJudgeProvider('{}')

    judge_answer("Hello", "Hello!", [], provider)

    assert "(no sources were cited)" in provider.messages_seen[0]["content"]


def test_critique_counts_classifies_reasoned_results():
    results = [
        {"mode": "reasoned", "critique": {"checked": False, "flagged": [], "declined": False}},
        {"mode": "reasoned", "critique": {"checked": True, "flagged": ["x"], "declined": False}},
        {"mode": "reasoned", "critique": {"checked": True, "flagged": ["y"], "declined": True}},
        {"mode": "grounded", "critique": {"checked": False, "flagged": [], "declined": False}},
    ]
    assert critique_counts(results) == {"unchanged": 1, "revised": 1, "declined": 1}
