"""Tests for src.llm with mocked Gemini responses (no API key or network used)."""

from types import SimpleNamespace

import pytest

from src import llm
from src.llm import NOT_FOUND_MESSAGE, AnswerResponse, answer_question, build_prompt
from src.vector_store import SearchResult


class _FakeModels:
    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text
        self.calls: list[dict] = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return SimpleNamespace(text=self.reply_text)


class _FakeClient:
    def __init__(self, reply_text: str) -> None:
        self.models = _FakeModels(reply_text)


def _sample_results() -> list[SearchResult]:
    return [
        SearchResult(
            text="The project budget is $50,000 for Q1.",
            page_number=2,
            chunk_index=1,
            score=0.82,
        ),
        SearchResult(
            text="The team consists of 6 engineers.",
            page_number=5,
            chunk_index=4,
            score=0.61,
        ),
    ]


def test_grounded_answer_returns_cited_pages_and_sources() -> None:
    fake_client = _FakeClient("The Q1 budget is $50,000 (Page 2).")

    response = answer_question(
        "What is the Q1 budget?",
        _sample_results(),
        client=fake_client,
    )

    assert isinstance(response, AnswerResponse)
    assert response.answer == "The Q1 budget is $50,000 (Page 2)."
    assert response.page_numbers == [2]
    assert [s.page_number for s in response.sources] == [2]
    assert len(fake_client.models.calls) == 1
    assert "[Page 2]" in fake_client.models.calls[0]["contents"]


def test_not_found_reply_clears_pages_and_sources() -> None:
    fake_client = _FakeClient("not found in the document.")

    response = answer_question(
        "Who won the 1998 World Cup?",
        _sample_results(),
        client=fake_client,
    )

    assert response.answer == NOT_FOUND_MESSAGE
    assert response.page_numbers == []
    assert response.sources == []


def test_empty_or_low_score_results_skip_llm_call() -> None:
    fake_client = _FakeClient("Should never be called.")
    low_score = [
        SearchResult(text="Unrelated text.", page_number=1, chunk_index=0, score=0.05)
    ]

    empty_resp = answer_question("Any question?", [], client=fake_client)
    low_resp = answer_question(
        "Any question?", low_score, min_score=0.20, client=fake_client
    )

    assert empty_resp.answer == NOT_FOUND_MESSAGE
    assert empty_resp.page_numbers == []
    assert low_resp.answer == NOT_FOUND_MESSAGE
    assert low_resp.sources == []
    assert fake_client.models.calls == []


def test_falls_back_to_retrieved_pages_if_no_inline_citation() -> None:
    fake_client = _FakeClient("The budget is $50,000 and there are 6 engineers.")

    response = answer_question(
        "Tell me about budget and team size.",
        _sample_results(),
        client=fake_client,
    )

    assert response.page_numbers == [2, 5]
    assert len(response.sources) == 2


def test_missing_api_key_raises_clear_error(monkeypatch) -> None:
    monkeypatch.setattr(llm, "load_dotenv", lambda: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GEMINI_API_KEY is missing"):
        answer_question("What is the budget?", _sample_results())


def test_blank_question_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Question cannot be empty"):
        answer_question("   ", _sample_results(), client=_FakeClient("ignored"))


def test_build_prompt_labels_pages() -> None:
    prompt = build_prompt("What is the budget?", _sample_results())
    assert "[Page 2]" in prompt
    assert "[Page 5]" in prompt
    assert NOT_FOUND_MESSAGE in prompt
