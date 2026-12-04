"""Tests for how the RAG system (and the API on top of it) handles content questions."""
import importlib
import os
import sys
import traceback
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from config import config as real_config
from conftest import (
    SAMPLE_COURSE_TITLE, text_response, tool_call_response, tool_use_failed_error,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]
SEARCH = "search_course_content"


# --------------------------------------------------------------------------- #
# RAGSystem with a temp ChromaDB and a scripted Groq client
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def rag(tmp_path_factory, sample_docs_dir):
    from rag_system import RAGSystem

    cfg = replace(real_config, CHROMA_PATH=str(tmp_path_factory.mktemp("rag_chroma")),
                  ANTHROPIC_API_KEY="test-key")
    with patch("ai_generator.Groq"):
        system = RAGSystem(cfg)
    courses, chunks = system.add_course_folder(str(sample_docs_dir))
    assert (courses, chunks > 0) == (1, True), "sample course was not ingested"
    return system


@pytest.fixture
def groq_create(rag):
    create = MagicMock()
    rag.ai_generator.client = MagicMock()
    rag.ai_generator.client.chat.completions.create = create
    rag.tool_manager.reset_sources()
    return create


def test_ingestion_is_idempotent(rag, sample_docs_dir):
    assert rag.add_course_folder(str(sample_docs_dir)) == (0, 0)
    assert rag.get_course_analytics() == {"total_courses": 1, "course_titles": [SAMPLE_COURSE_TITLE]}


def test_content_question_returns_answer_and_sources(rag, groq_create):
    groq_create.side_effect = [
        tool_call_response([("c1", SEARCH, {"query": "pytest fixtures", "lesson_number": 2})]),
        text_response("Fixtures provide reusable setup [1]."),
    ]
    session = rag.session_manager.create_session()
    answer, sources = rag.query("What are pytest fixtures?", session)

    assert answer == "Fixtures provide reusable setup [1]."
    assert sources and sources[0]["course"] == SAMPLE_COURSE_TITLE
    assert sources[0]["lesson"] == 2
    assert sources[0]["url"].endswith("/lesson/2")
    # The search text was actually sent back to the model
    tool_msg = groq_create.call_args_list[1].kwargs["messages"][3]
    assert tool_msg["role"] == "tool" and "fixture" in tool_msg["content"].lower()
    # Sources are reset after being read, and the exchange is in history
    assert rag.tool_manager.get_last_sources() == []
    history = rag.session_manager.get_conversation_history(session)
    assert "What are pytest fixtures?" in history and "reusable setup" in history


def test_user_query_is_wrapped_in_prompt(rag, groq_create):
    groq_create.return_value = text_response("ok")
    rag.query("What is ChromaDB?")
    user_msg = groq_create.call_args.kwargs["messages"][1]["content"]
    assert user_msg == "Answer this question about course materials: What is ChromaDB?"


def test_general_question_has_no_sources(rag, groq_create):
    groq_create.return_value = text_response("2 + 2 = 4")
    assert rag.query("What is 2 + 2?") == ("2 + 2 = 4", [])


def test_sources_do_not_leak_between_queries(rag, groq_create):
    groq_create.side_effect = [
        tool_call_response([("c1", SEARCH, {"query": "vector database"})]),
        text_response("answer one"),
        text_response("answer two"),
    ]
    _, first = rag.query("What is a vector database?")
    _, second = rag.query("Hello")
    assert first and second == []


def test_content_question_survives_tool_use_failed(rag, groq_create):
    """Groq 400 tool_use_failed must not crash the query (it would become 'Query failed')."""
    groq_create.side_effect = [tool_use_failed_error(), text_response("retry ok")]
    answer, _ = rag.query("What is a vector database?")
    assert isinstance(answer, str) and answer


def test_content_question_survives_bad_tool_arguments(rag, groq_create):
    groq_create.side_effect = [
        tool_call_response([("c1", SEARCH, {"query": "fixtures", "course_title": "Testing"})]),
        text_response("answer"),
    ]
    assert rag.query("What are fixtures?")[0] == "answer"


# --------------------------------------------------------------------------- #
# API layer: where "Query failed" comes from
# --------------------------------------------------------------------------- #
@pytest.fixture
def api(monkeypatch):
    """Import app.py from backend/ with a mocked RAGSystem (no real DB / Groq)."""
    from fastapi.testclient import TestClient

    monkeypatch.chdir(BACKEND_DIR)  # app.py mounts ../frontend relative to cwd
    sys.modules.pop("app", None)
    with patch("rag_system.RAGSystem") as rag_cls:
        app_module = importlib.import_module("app")
    mock_rag = rag_cls.return_value
    mock_rag.session_manager.create_session.return_value = "session_1"
    yield TestClient(app_module.app), mock_rag
    sys.modules.pop("app", None)


def test_api_query_returns_sources(api):
    client, mock_rag = api
    mock_rag.query.return_value = ("Answer [1].", [{
        "label": "C - Lesson 1", "course": "C", "lesson": 1, "lesson_title": "Intro", "url": "https://x",
    }])
    resp = client.post("/api/query", json={"query": "What is in lesson 1?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Answer [1]." and body["session_id"] == "session_1"
    assert body["sources"][0]["url"] == "https://x"


def test_api_turns_exceptions_into_500(api):
    client, mock_rag = api
    mock_rag.query.side_effect = RuntimeError("boom")
    resp = client.post("/api/query", json={"query": "q"})
    assert resp.status_code == 500 and resp.json()["detail"] == "boom"


# --------------------------------------------------------------------------- #
# Live: real Groq + real backend/chroma_db (run with: uv run pytest -m live -s)
# --------------------------------------------------------------------------- #
LIVE_QUESTIONS = [
    "What is covered in lesson 1 of the MCP course?",
    "What does the computer use course teach in its introduction?",
    "Explain how retrieval works in the course about chroma.",
    "Summarize lesson 2 of the course taught by Colt Steele.",
]


@pytest.mark.live
@pytest.mark.skipif(not real_config.ANTHROPIC_API_KEY, reason="no Groq key in .env")
@pytest.mark.parametrize("question", LIVE_QUESTIONS)
def test_live_content_question(question):
    from rag_system import RAGSystem

    os.chdir(BACKEND_DIR)  # CHROMA_PATH is relative to backend/
    system = RAGSystem(real_config)
    assert system.vector_store.get_course_count() > 0, "backend/chroma_db is empty"
    try:
        answer, sources = system.query(question)
    except Exception:
        traceback.print_exc()
        raise
    report = f"\nQ: {question}\nA: {answer}\nSources: {[s['label'] for s in sources]}"
    print(report.encode("ascii", "replace").decode())  # Windows consoles are often cp1252
    assert answer.strip()
