# Course Materials RAG Chatbot — Codebase Notes

Notes collected while setting up, debugging and exploring this project: how to run it, the switch from Anthropic to Groq, the architecture, how documents are ingested, how a query flows end to end, and the Claude GitHub integration.

---

## 1. Running the application

### Prerequisites
- Python 3.13+ (installed: 3.13)
- [uv](https://docs.astral.sh/uv/) — installed to `C:\Users\Dell\.local\bin` (v0.13.12) via:
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
  Open a new terminal afterwards so `uv` is on `PATH`.
- A **Groq** API key in `.env` at the project root (see below).

### `.env`
```
GROQ_API_KEY=gsk_your_groq_key_here
```
- One line, no spaces around `=`, no quotes. `.env` is gitignored.
- The key is read once at startup; restart the server after changing it.

### Start
```bash
uv sync
cd backend
uv run uvicorn app:app --reload --port 8000
```
(or `./run.sh` from Git Bash). The server **must run from `backend/`** because `../docs`, `../frontend` and `./chroma_db` are relative paths.

- Web UI: http://localhost:8000
- API docs: http://localhost:8000/docs

> On Windows, `--reload` sometimes hangs after a file change and keeps serving old code ("WatchFiles detected changes… Reloading" with no new "Application startup complete"). Stop and start the server manually if that happens.

---

## 2. Switching from Anthropic to Groq — what changed and why

The project originally used Anthropic's Claude. It was switched to Groq (`openai/gpt-oss-120b`). Groq uses the **OpenAI-compatible** chat format, not Anthropic's Messages format, so more than the client had to change.

### Errors hit along the way

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'groq'` on startup | `groq` not in dependencies | `uv add groq` (adds `groq>=1.7.0` to `pyproject.toml` / `uv.lock`) |
| 500 — `'Groq' object has no attribute 'messages'` | Code still called Anthropic's `client.messages.create` | Rewrote calls to `client.chat.completions.create` |
| 500 — `Connection error.` | `.env` was empty (0 bytes), so the header was `Authorization: Bearer ` → httpx `LocalProtocolError: Illegal header value`, which the Groq SDK reports as a connection error | Save the key in `.env`, restart |
| 500 — `400 tool_use_failed: Tool choice is none, but model called a tool` | After the first search, the follow-up call was sent **without tools**; gpt-oss wanted a second search and Groq rejects tool calls that weren't offered | Keep tools on follow-up calls; loop up to 3 tool rounds; final forced answer without tools, with a fallback message |
| Browser only shows "Query failed", log shows a bare 500 | `app.py` swallowed exceptions | Added `traceback.print_exc()` in the `/api/query` handler |

### Anthropic → Groq API mapping

| Concern | Anthropic (before) | Groq / OpenAI (now) |
|---|---|---|
| Call | `client.messages.create(...)` | `client.chat.completions.create(...)` |
| System prompt | `system=` parameter | first message `{"role": "system", ...}` |
| Tool choice | `{"type": "auto"}` | `"auto"` |
| Tool requested? | `response.stop_reason == "tool_use"` | `choices[0].finish_reason == "tool_calls"` |
| Answer text | `response.content[0].text` | `choices[0].message.content` |
| Tool call | `tool_use` content block, `.input` is a dict | `message.tool_calls[i].function.arguments` is a **JSON string** |
| Tool result | user message with `tool_result` blocks | one `{"role": "tool", "tool_call_id": ...}` message per call |
| Tool schema | `{name, description, input_schema}` | `{"type": "function", "function": {name, description, parameters}}` |

### Files changed (committed in `a7389a1`)
- `backend/ai_generator.py` — Groq client, OpenAI message format, multi-round tool loop (`MAX_TOOL_ROUNDS = 3`), `_append_tool_round` helper, `BadRequestError` fallback.
- `backend/search_tools.py` — tool definition in OpenAI function format; `register_tool` reads `function.name`.
- `backend/app.py` — traceback logging on query errors.
- `backend/config.py` — model `openai/gpt-oss-120b` (user change).
- `pyproject.toml`, `uv.lock` — `groq>=1.7.0`.

> The system prompt still says **"One search per query maximum"**, which conflicts with allowing up to 3 searches. Consider changing or removing it.

---

## Flow diagrams

> Mermaid diagrams — they render in VS Code's Markdown preview (Ctrl+Shift+V) and on GitHub.

### System overview

```mermaid
flowchart LR
    subgraph Browser["Browser (frontend/)"]
        UI["index.html + script.js"]
    end

    subgraph Server["FastAPI server (backend/)"]
        API["app.py<br/>POST /api/query<br/>GET /api/courses"]
        RAG["rag_system.py<br/>RAGSystem"]
        SM["session_manager.py<br/>in-memory history"]
        AI["ai_generator.py<br/>AIGenerator"]
        TM["search_tools.py<br/>ToolManager + CourseSearchTool"]
        VS["vector_store.py<br/>VectorStore"]
        DP["document_processor.py<br/>DocumentProcessor"]
    end

    subgraph Storage["Local storage"]
        DOCS[("docs/*.txt")]
        CAT[("course_catalog")]
        CON[("course_content")]
    end

    GROQ{{"Groq API<br/>openai/gpt-oss-120b"}}

    UI -- "question + session_id" --> API
    API --> RAG
    RAG <--> SM
    RAG --> AI
    AI <-->|chat.completions| GROQ
    AI -- "tool call" --> TM
    TM --> VS
    VS --> CAT
    VS --> CON
    API -- "answer + sources" --> UI

    DOCS -. "startup ingestion" .-> DP
    DP -.-> VS
```

### Document ingestion (server startup)

```mermaid
flowchart TD
    A["Server startup<br/>app.py startup_event"] --> B["RAGSystem.add_course_folder('../docs')"]
    B --> C{"For each .txt / .pdf / .docx file"}
    C --> D["process_course_document()"]
    D --> E["Parse header<br/>Course Title / Link / Instructor"]
    E --> F["Split on 'Lesson N: title' markers<br/>capture 'Lesson Link:'"]
    F --> G["chunk_text() per lesson<br/>sentence-based, 800 chars, 100 overlap"]
    G --> H["Add context prefix<br/>'Lesson N content: ...'"]
    H --> I{"Course title already<br/>in ChromaDB?"}
    I -- "yes" --> J["Skip<br/>'Course already exists'"]
    I -- "no" --> K["add_course_metadata()<br/>→ course_catalog (1 per course)"]
    K --> L["add_course_content()<br/>→ course_content (1 per chunk)<br/>embedded with all-MiniLM-L6-v2"]
    J --> C
    L --> C
```

### Query handling (one question, end to end)

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant FE as script.js
    participant API as app.py
    participant RAG as RAGSystem
    participant SM as SessionManager
    participant AI as AIGenerator
    participant G as Groq API
    participant T as CourseSearchTool
    participant VS as VectorStore / ChromaDB

    U->>FE: types question, presses Enter
    FE->>FE: show user bubble + loading dots
    FE->>API: POST /api/query {query, session_id}
    opt session_id is null
        API->>SM: create_session()
        SM-->>API: session_N
    end
    API->>RAG: query(query, session_id)
    RAG->>SM: get_conversation_history()
    SM-->>RAG: "User: ... Assistant: ..."
    RAG->>AI: generate_response(prompt, history, tools)
    AI->>G: chat.completions (system + user msg, tools, tool_choice=auto)
    G-->>AI: response

    alt finish_reason = stop (general question)
        AI-->>RAG: answer text
    else finish_reason = tool_calls (course question)
        loop up to 3 rounds while the model keeps calling tools
            AI->>T: execute_tool(search_course_content, args)
            T->>VS: search(query, course_name, lesson_number)
            VS->>VS: resolve course name via course_catalog
            VS->>VS: query course_content (filter, top 5)
            VS-->>T: matching chunks + metadata
            T->>T: format results, record last_sources
            T-->>AI: formatted text
            AI->>G: chat.completions (+ tool call + role=tool result, tools still offered)
            G-->>AI: answer, or another tool call
        end
        opt still calling tools after 3 rounds
            AI->>G: final call without tools ("answer now")
            G-->>AI: answer (or fallback message on tool_use_failed)
        end
        AI-->>RAG: answer text
    end

    RAG->>T: get_last_sources() then reset_sources()
    RAG->>SM: add_exchange(query, answer)
    RAG-->>API: (answer, sources)
    API-->>FE: 200 {answer, sources, session_id}
    FE->>FE: save session_id, render Markdown + Sources
    FE-->>U: answer shown

    Note over API,FE: Any exception → traceback in server.log, HTTP 500 → "Error: Query failed"
```

---

## 3. Architecture overview

A RAG chatbot answering questions about four DeepLearning.AI course transcripts. FastAPI backend, vanilla HTML/JS frontend, ChromaDB vector store, and an LLM that decides when to search via tool calling.

```
docs/*.txt ──► DocumentProcessor ──► VectorStore (ChromaDB) ◄── CourseSearchTool
                (parse + chunk)       2 collections                ▲
                                                                   │ tool call
browser ──► app.py /api/query ──► RAGSystem.query ──► AIGenerator ─┘
   ▲                                   │                (Groq LLM)
   └────── answer + sources ◄──────────┘ SessionManager (history)
```

### Backend (`backend/`)

| File | Role |
|---|---|
| `app.py` | FastAPI app. `POST /api/query` (chat), `GET /api/courses` (stats). On startup loads `../docs` into ChromaDB (skips existing courses). Serves `../frontend` at `/`. |
| `rag_system.py` | Orchestrator: builds the prompt, gets history, calls the LLM with the search tool, collects sources, saves the exchange. |
| `ai_generator.py` | Groq client, system prompt, tool-call loop (up to 3 searches per question). |
| `search_tools.py` | `CourseSearchTool` — the single tool `search_course_content(query, course_name?, lesson_number?)`; formats results and records sources. `ToolManager` registers/dispatches tools. |
| `vector_store.py` | ChromaDB wrapper with `all-MiniLM-L6-v2` embeddings and two collections: `course_catalog` and `course_content`. |
| `document_processor.py` | Parses transcript files and splits them into sentence-based chunks. |
| `session_manager.py` | In-memory conversation history per `session_id`. |
| `models.py` | Pydantic models: `Course`, `Lesson`, `CourseChunk`. |
| `config.py` | Settings (below). |

### Config (`backend/config.py`)

| Setting | Value |
|---|---|
| `GROQ_MODEL` | `openai/gpt-oss-120b` (Groq) |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` |
| `CHUNK_SIZE` | 800 characters |
| `CHUNK_OVERLAP` | 100 characters |
| `MAX_RESULTS` | 5 chunks per search |
| `MAX_HISTORY` | 2 messages (one exchange) |
| `CHROMA_PATH` | `./chroma_db` |

### Frontend (`frontend/`)
- `index.html` — sidebar (course stats, suggested questions) + chat panel.
- `script.js` — loads `/api/courses`, posts to `/api/query`, renders Markdown answers with a collapsible Sources list, keeps `session_id`.
- `style.css` — styling.

### Data
`docs/course1_script.txt` … `course4_script.txt` → 4 courses, 528 chunks, persisted in `backend/chroma_db/`:
- Building Towards Computer Use with Anthropic (153 chunks)
- MCP: Build Rich-Context AI Apps with Anthropic (164 chunks)
- Advanced Retrieval for AI with Chroma (90 chunks)
- Prompt Compression and Query Optimization (121 chunks)

---

## 4. Document processing (ingestion)

Runs once at server startup (`app.py` startup event).

```
docs/*.txt
   │  RAGSystem.add_course_folder()          rag_system.py:52
   ▼
DocumentProcessor.process_course_document()  document_processor.py:97
   ├─ 1. parse course header   → Course(title, link, instructor)
   ├─ 2. split into lessons    → Lesson(number, title, link)
   └─ 3. chunk each lesson     → CourseChunk(content, course_title, lesson_number, chunk_index)
   ▼
VectorStore
   ├─ course_catalog  ← 1 entry per course     vector_store.py:135
   └─ course_content  ← 1 entry per chunk      vector_store.py:162
```

### 4.1 Folder scan (`rag_system.py:52-101`)
- Picks up files ending in `.pdf`, `.docx` or `.txt` and processes each.
- Skips a file if its **course title** already exists in ChromaDB ("Course already exists … skipping").

### 4.2 Header parsing (`document_processor.py:105-146`)
Expected file start:
```
Course Title: Building Towards Computer Use with Anthropic
Course Link: https://www.deeplearning.ai/short-courses/...
Course Instructor: Colt Steele
```
- Line 1 → title (whole line used if the prefix is missing).
- Lines 2–4 checked for `Course Link:` and `Course Instructor:` (case-insensitive).
- The **title is the course's unique ID** everywhere.

### 4.3 Lesson splitting (`document_processor.py:161-217`)
- A line matching `Lesson <N>: <title>` starts a new lesson.
- An immediately following `Lesson Link: <url>` line is captured as the lesson link and excluded from content.
- Text until the next lesson marker is that lesson's content.
- No lesson markers at all → whole body chunked as one unnamed lesson.

### 4.4 Chunking (`chunk_text`, `document_processor.py:25-91`)
1. Collapse all whitespace (including newlines) to single spaces.
2. Split into sentences with a regex (break after `.`, `!`, `?` followed by whitespace + capital letter; tries to skip abbreviations).
3. Pack whole sentences into a chunk until the next would exceed 800 chars. Sentences are never split; a single sentence over 800 chars becomes its own oversized chunk.
4. Next chunk starts by repeating the trailing sentences of the previous chunk that fit within 100 chars (overlap).

### 4.5 Context prefixes
- **Every lesson except the last:** only the first chunk gets `"Lesson N content: …"` (line 186).
- **Last lesson of each file:** every chunk gets `"Course <title> Lesson N content: …"` (line 234).

### 4.6 Storage (`vector_store.py:135-181`)
Embedded locally with `all-MiniLM-L6-v2` (no API calls).

| Collection | One entry per | Embedded text | Metadata | ID |
|---|---|---|---|---|
| `course_catalog` | course | course title | title, instructor, course_link, `lessons_json`, lesson_count | title |
| `course_content` | chunk | chunk text | course_title, lesson_number, chunk_index | `Title_With_Underscores_<index>` |

`course_catalog` resolves fuzzy course names ("MCP" → full title); `course_content` is what gets searched.

---

## 5. Query flow: frontend → backend → frontend

Example: **"What's in lesson 1 of the MCP course?"**

```
Browser (script.js)          FastAPI (app.py)       RAGSystem            AIGenerator (Groq)        Search tool / ChromaDB
───────────────────          ────────────────       ─────────            ──────────────────        ──────────────────────
sendMessage() ──POST /api/query──► query_documents
                                  create session ──► query()
                                                     get history
                                                     generate_response ──► LLM call #1 ─────┐
                                                                          finish=tool_calls │
                                                                          execute_tool ────────► CourseSearchTool.execute
                                                                                                 resolve "MCP" in course_catalog
                                                                                                 query course_content (filtered)
                                                                          ◄── formatted chunks + sources saved
                                                                          LLM call #2 → answer
                                                     sources, save history
                                  ◄── {answer, sources, session_id}
render Markdown + Sources ◄──────
```

1. **Browser sends** (`frontend/script.js:44-104`) — `sendMessage()` (Enter, Send, or a suggested question) disables input, shows the user bubble and a loading bubble, then `POST /api/query` with `{query, session_id}` (`null` on the first message).
2. **FastAPI receives** (`backend/app.py:56-76`) — validates `QueryRequest`; creates `session_N` if no `session_id`; calls `rag_system.query()`; exceptions → traceback + 500.
3. **RAGSystem prepares** (`backend/rag_system.py:102-141`) — wraps the query as `"Answer this question about course materials: <query>"`, fetches history text (`"User: …\nAssistant: …"`), calls `generate_response` with the search tool.
4. **First LLM call** (`backend/ai_generator.py`) — messages = system prompt (+ history) and user query; `tools`, `tool_choice="auto"`, `temperature=0`, `max_tokens=800`.
   - General question → `finish_reason="stop"`, answer returned directly (no search).
   - Course question → `finish_reason="tool_calls"`, e.g. `search_course_content({"query": "lesson 1 content", "course_name": "MCP", "lesson_number": 1})`.
5. **Tool execution** — tool-call message appended, JSON arguments parsed, `ToolManager.execute_tool()` → `CourseSearchTool.execute()`.
6. **Vector search** (`backend/vector_store.py:61-134`) — resolve `"MCP"` against `course_catalog`; build the filter `{"$and": [{"course_title": ...}, {"lesson_number": 1}]}`; `course_content.query(..., n_results=5, where=filter)`.
7. **Format results** (`search_tools.py:52-114`) — each chunk becomes `"[Course - Lesson N]\n<text>"`; `last_sources` gets one entry per chunk; the result goes back as a `role: "tool"` message.
8. **Follow-up LLM call** — tools still offered; answer returned, or search again (max 3 rounds, then forced answer). `RAGSystem` reads and resets sources, saves the exchange, returns `(answer, sources)`; `app.py` responds `{answer, sources, session_id}`.
9. **Browser renders** (`script.js:76-103`) — stores `session_id`, replaces the loading bubble with Markdown (`marked.parse`) plus a collapsible Sources list. Non-200 → `Error: Query failed`.

---

## 6. Known issues and gotchas

**Ingestion**
- Editing a document has no effect after the first load (title already exists → skipped). Delete `backend/chroma_db/` or use `add_course_folder(..., clear_existing=True)` to re-ingest.
- `.pdf` / `.docx` are accepted by extension but read as plain UTF-8 text → garbage chunks.
- Inconsistent chunk prefixes (section 4.5): the last lesson's chunks match course-name searches more strongly.
- Overlap is whole sentences only; sentences over 100 chars never overlap, so many chunks have no overlap.

**Query handling**
- The LLM decides when to search; retrieval is not run for every question.
- Sources repeat once per matching chunk (e.g. "MCP … - Lesson 1" several times).
- Only the last search's sources are kept when the model searches more than once.
- `last_sources` lives on the shared tool object → concurrent requests can mix up sources.
- `/api/query` is `async` but calls blocking Groq/ChromaDB code → one request at a time.
- History is short (`MAX_HISTORY=2`) and is injected as text into the system prompt.
- Sessions are in memory only and lost on restart; "New chat" just resets the client's `session_id`.
- The browser shows only "Query failed"; real errors are in the server log.

**Naming / leftovers**
- Comments like "Anthropic tool calling" now refer to Groq.
- `main.py` is an unused stub; `DevStaticFiles` in `app.py` is defined but never used.
- System prompt's "One search per query maximum" conflicts with the 3-round tool loop.

---

## 7. GitHub integration (Claude Code Actions)

Set up on 2026-12-04 with `/install-github-app` and merged into `main` via PR #1 (merge commit `8ebc9f5`). `groq-migration` was fast-forwarded to the same commit and pushed.

### Setup steps
1. The first `/install-github-app` run failed with `GitHub CLI is missing required permissions: workflow`. Fix: `gh auth refresh -h github.com -s repo,workflow` (interactive device login), then rerun.
2. The installer was run twice, which created two identical branches (`add-claude-github-actions-<timestamp>`). The PR used one; the other was deleted from the remote.
3. Repo secret `CLAUDE_CODE_OAUTH_TOKEN` was added by the installer (Settings → Secrets → Actions).

### Workflows added (`.github/workflows/`)
| File | Trigger | What it does |
|---|---|---|
| `claude.yml` ("Claude Code") | Issue/PR comment, PR review or review comment, or opened/assigned issue **containing `@claude`** | Runs `anthropics/claude-code-action@v1`, which follows the instruction in the comment. Can read CI results (`actions: read`). |
| `claude-code-review.yml` ("Claude Code Review") | Every PR opened, updated (`synchronize`), reopened or marked ready for review | Runs the `code-review` plugin and posts findings as inline PR comments. |

Both run on `ubuntu-latest` with read-only repo permissions (`contents`, `pull-requests`, `issues`: read) and authenticate with `secrets.CLAUDE_CODE_OAUTH_TOKEN`.

### Notes
- The workflows use the **Claude** API via the OAuth token; this is independent of the app's own LLM provider (Groq, `GROQ_API_KEY` in `.env`).
- Tests run in a separate workflow, `tests.yml` ("Tests"): on every PR and on pushes to `main` it installs dependencies with `uv sync --locked` and runs the offline `uv run pytest` suite. It needs no secrets; live tests (`-m live`) stay skipped. The `all-MiniLM-L6-v2` embedding model is cached between runs.
- `gh pr list` without `--repo` lists PRs on the upstream course repo this one was copied from; use `--repo prateekjain1607/starting-ragchatbot-codebase` for this repo.
