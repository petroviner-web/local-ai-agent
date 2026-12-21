"""Small text rules around the model: tool calls written as text, model names, RAG helpers."""

import pytest
from app import rag
from app.agent import _text_tool_call
from app.config import settings
from app.openai_api import _could_be_tool_call, parse_model


@pytest.mark.parametrize("text, name, args", [
    ('calculator("487*39")', "calculator", {"expression": "487*39"}),
    ("calculator(expression='2+2')", "calculator", {"expression": "2+2"}),
    ('search_documents("Qdrant port")', "search_documents", {"query": "Qdrant port"}),
    ("  current_datetime()  ", "current_datetime", {}),
])
def test_tool_call_written_as_text_is_recognised(text, name, args):
    calls = _text_tool_call(text)
    assert calls == [{"function": {"name": name, "arguments": args}}]


@pytest.mark.parametrize("text", [
    "The answer is 18993.",
    "I used calculator(\"2+2\") and got 4.",     # a call inside a sentence is not "the whole answer"
    "",
])
def test_normal_answers_are_not_tool_calls(text):
    assert _text_tool_call(text) == []


def test_streaming_holds_back_text_that_may_become_a_tool_call():
    assert _could_be_tool_call("calc")
    assert _could_be_tool_call("search_doc")
    assert not _could_be_tool_call("Hello")


def test_parse_model():
    assert parse_model("local-rag/qwen3:4b") == ("rag", "qwen3:4b")
    assert parse_model("local-agent") == ("agent", settings.chat_model)
    assert parse_model("qwen3:4b") == ("chat", "qwen3:4b")
    assert parse_model("local-unknown/x") == ("chat", "local-unknown/x")


def test_fit_budget_cuts_long_excerpts_and_stops_at_the_budget():
    hits = [{"text": "a" * 5000, "score": 0.9} for _ in range(10)]
    kept = rag.fit_budget(hits)
    assert all(len(h["text"]) <= settings.rag_excerpt_chars for h in kept)
    assert sum(len(h["text"]) for h in kept) <= settings.rag_context_chars
    assert len(kept) >= 1


def test_location_labels():
    assert rag.location({"page": 3}) == "page 3"
    assert rag.location({"start_line": 10, "end_line": 20}) == "lines 10-20"
    assert rag.location({"section": "Install"}) == 'section "Install"'
    assert rag.location({}) == ""


def test_short_follow_up_is_searched_with_the_previous_question():
    history = [{"role": "user", "content": "Which port does Qdrant use?"}, {"role": "assistant", "content": "6333"}]
    assert rag.search_query("and on Linux?", history) == "Which port does Qdrant use?\nand on Linux?"
    assert rag.search_query("A long question that stands on its own", history) == "A long question that stands on its own"
