# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Package manager is **uv** (Python 3.13+). On Windows, run shell commands from Git Bash.

**Always use uv**: run the server, tests and scripts with `uv run ...` and manage dependencies with `uv add` / `uv sync`. Never use `pip` directly.

```bash
./run.sh                                  # start server (cd backend && uv run uvicorn app:app --reload --port 8000)
cd backend && uv run uvicorn app:app --reload --port 8000   # manual start
```

- Web UI at http://localhost:8000, API docs at http://localhost:8000/docs.
- The server **must be started from `backend/`**: `../docs`, `../frontend` and `./chroma_db` are relative to the working directory.
- On Windows, `--reload` can hang after a file change and keep serving old code; restart the server manually if a change seems to have no effect.
- There is no linter or build step. `main.py` at the root is an unused stub.

### Tests (pytest, in `backend/tests/`)

```bash
uv run pytest                                                   # all offline tests (run from repo root)
uv run pytest backend/tests/test_search_tool.py::TestToolManager::test_unknown_tool   # single test
uv run pytest -m live -s                                        # live tests: real Groq + real backend/chroma_db
```

- Config is in `pyproject.toml` (`pythonpath = ["backend"]`, `addopts = "-m 'not live'"`), so live tests are skipped unless `-m live` is passed; they also skip when `.env` has no key.
- Test helpers and mocking conventions are in `backend/tests/CLAUDE.md`.

## Configuration

- `.env` at the repo root (gitignored), loaded by `backend/config.py` via `python-dotenv`: `GROQ_API_KEY=...`
- **The LLM provider is Groq.** `config.GROQ_API_KEY` / `config.GROQ_MODEL` (`openai/gpt-oss-120b`). A commented-out `ClaudeAIGenerator` at the bottom of `backend/ai_generator.py` (plus matching commented lines in `rag_system.py` and `config.py`) lets you switch to the Claude API by uncommenting it (it uses `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL`); the `anthropic` dependency is kept for that.

## Architecture

RAG chatbot over course transcripts: FastAPI backend (`backend/`), static HTML/JS frontend (`frontend/`, served by FastAPI at `/`), ChromaDB vector store, and an LLM that **decides itself whether to search** via tool calling (retrieval is not run on every query).

### Query path
`frontend/script.js` → `POST /api/query` (`app.py`) → `RAGSystem.query()` (`rag_system.py`) → `AIGenerator.generate_response()` (`ai_generator.py`) → Groq. If the model returns `tool_calls`, `ToolManager.execute_tool()` (`search_tools.py`) runs `CourseSearchTool`, which calls `VectorStore.search()` (`vector_store.py`). Results go back to the model as `role: "tool"` messages; this loops up to `MAX_TOOL_ROUNDS` (3) before a final tool-less call.

Key points that span files:
- **LLM API format is OpenAI-compatible (Groq SDK)**: `client.chat.completions.create`, system prompt as the first message, tool definitions as `{"type": "function", "function": {name, description, parameters}}`, tool arguments arrive as a JSON string. `ToolManager.register_tool` reads the name from `function.name`. Follow-up calls must keep `tools` in the request — Groq returns `400 tool_use_failed` if the model calls a tool that wasn't offered.
- **Sources** are side-channel state: `CourseSearchTool.last_sources` is filled during the search, then `RAGSystem.query()` reads and resets it via `ToolManager`. It is shared across requests, not per session.
- **Citations**: search results are formatted as `[n] <Course> - Lesson <k>\n<chunk>`, and each unique course/lesson gets one number. Numbering continues across searches within one query, so `[n]` in the answer maps to `sources[n-1]`. Each source is a dict `{label, course, lesson, lesson_title, url}`, matching the `Source` model in `app.py`. The model sometimes writes `【n】` instead of `[n]`.
- **Conversation history** (`session_manager.py`) is in memory, keyed by `session_id` (`session_N`), limited to `MAX_HISTORY` messages, and injected as plain text into the system prompt — not as chat messages.
- `app.py` turns any exception into an HTTP 500 (with `traceback.print_exc()` to the server log); the frontend only shows "Query failed".

### Ingestion path
On startup (`app.py` startup event) `RAGSystem.add_course_folder("../docs")` → `DocumentProcessor.process_course_document()` → `VectorStore.add_course_metadata()` / `add_course_content()`.

- Expected document format: first lines `Course Title:`, `Course Link:`, `Course Instructor:`, then sections started by `Lesson <N>: <title>` optionally followed by `Lesson Link: <url>`.
- Text is chunked by sentence (`CHUNK_SIZE` / `CHUNK_OVERLAP` in `config.py`) and embedded locally with `all-MiniLM-L6-v2`.
- **Course title is the unique ID** everywhere (catalog ID, chunk metadata, search filters). Courses whose title already exists are skipped, so **edits to `docs/` are not picked up** until `backend/chroma_db/` is deleted (or `clear_existing=True` is passed).
- Two ChromaDB collections: `course_catalog` (one entry per course; used to resolve fuzzy course names like "MCP" to the full title, lessons stored as a JSON string in metadata) and `course_content` (one entry per chunk, filtered by `course_title` / `lesson_number`).
- Only files ending in `.txt`, `.pdf` or `.docx` are loaded from `docs/`, but all are read as plain text — `.pdf`/`.docx` are not really supported. Don't put non-course files in `docs/`.

## GitHub Actions

`.github/workflows/claude.yml` runs Claude when an issue or PR comment mentions `@claude`; `.github/workflows/claude-code-review.yml` auto-reviews every PR. Both authenticate with the repo secret `CLAUDE_CODE_OAUTH_TOKEN`. `.github/workflows/tests.yml` runs the offline `uv run pytest` suite on every PR and on pushes to `main` (no secrets; live tests stay skipped). `gh` defaults to the upstream course repo, so pass `--repo prateekjain1607/starting-ragchatbot-codebase` for this repo's PRs.

## Further reading

`CODEBASE_NOTES.md` has detailed walkthroughs and Mermaid diagrams of the ingestion and query flows, plus the Anthropic → Groq migration notes and the GitHub Actions setup.
