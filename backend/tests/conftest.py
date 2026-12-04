"""Shared fixtures and helpers for the backend test suite."""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from groq import BadRequestError

from vector_store import VectorStore, SearchResults


# --------------------------------------------------------------------------- #
# Search result helpers
# --------------------------------------------------------------------------- #
def make_results(docs, metas, error=None):
    return SearchResults(
        documents=list(docs),
        metadata=list(metas),
        distances=[0.1] * len(docs),
        error=error,
    )


@pytest.fixture
def mock_store():
    """A VectorStore stand-in: search() returns nothing until a test configures it."""
    store = MagicMock(spec=VectorStore)
    store.search.return_value = make_results([], [])
    store.get_lesson_metadata.return_value = None
    store.get_course_link.return_value = None
    return store


# --------------------------------------------------------------------------- #
# Fake Groq responses (shape of groq ChatCompletion objects)
# --------------------------------------------------------------------------- #
def text_response(content):
    message = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])


def tool_call_response(calls, content=None):
    """calls: list of (id, name, args) where args is a dict or a raw JSON string."""
    tool_calls = [
        SimpleNamespace(
            id=call_id,
            type="function",
            function=SimpleNamespace(
                name=name,
                arguments=args if isinstance(args, str) else json.dumps(args),
            ),
        )
        for call_id, name, args in calls
    ]
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls")])


def tool_use_failed_error():
    """The 400 Groq returns when the model emits a broken / unknown tool call."""
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(400, request=request)
    body = {"error": {"message": "Failed to call a function.", "code": "tool_use_failed"}}
    return BadRequestError(
        "Error code: 400 - {'error': {'code': 'tool_use_failed'}}", response=response, body=body
    )


# --------------------------------------------------------------------------- #
# A small real course, ingested into a temporary ChromaDB
# --------------------------------------------------------------------------- #
SAMPLE_COURSE_TITLE = "Testing Retrieval Systems with Python"
SAMPLE_COURSE_LINK = "https://example.com/courses/testing-retrieval"
SAMPLE_COURSE = f"""Course Title: {SAMPLE_COURSE_TITLE}
Course Link: {SAMPLE_COURSE_LINK}
Course Instructor: Ada Tester

Lesson 1: Vector Databases
Lesson Link: https://example.com/courses/testing-retrieval/lesson/1
A vector database stores embeddings so that similar texts can be found quickly. ChromaDB is a popular open source vector database. Embeddings are lists of numbers that capture meaning.

Lesson 2: Writing Pytest Fixtures
Lesson Link: https://example.com/courses/testing-retrieval/lesson/2
Pytest fixtures provide reusable setup for tests. A fixture is declared with the pytest fixture decorator. Fixtures can be scoped to a function, a module or a whole session.
"""


@pytest.fixture(scope="session")
def sample_docs_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("docs")
    (folder / "sample_course.txt").write_text(SAMPLE_COURSE, encoding="utf-8")
    return folder


@pytest.fixture(scope="session")
def real_store(tmp_path_factory, sample_docs_dir):
    """A real VectorStore on a temp Chroma dir, loaded with SAMPLE_COURSE."""
    from config import config
    from document_processor import DocumentProcessor

    store = VectorStore(
        str(tmp_path_factory.mktemp("chroma")), config.EMBEDDING_MODEL, max_results=5
    )
    processor = DocumentProcessor(config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    course, chunks = processor.process_course_document(str(sample_docs_dir / "sample_course.txt"))
    store.add_course_metadata(course)
    store.add_course_content(chunks)
    return store
