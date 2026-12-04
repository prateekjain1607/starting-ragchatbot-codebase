# Test suite notes

- `conftest.py` holds shared helpers, imported directly (`from conftest import ...`): `make_results`, `mock_store`, fake Groq responses (`text_response`, `tool_call_response`, `tool_use_failed_error`), and `real_store`, a real `VectorStore` on a temp ChromaDB loaded with a small sample course. `real_store` loads the local embedding model, so it is slow on first use.
- Mock Groq by patching `ai_generator.Groq`, or by replacing `rag.ai_generator.client`, and scripting `chat.completions.create.side_effect`.
- Importing `app.py` builds a real `RAGSystem` and mounts `../frontend`. API tests therefore `chdir` to `backend/`, patch `rag_system.RAGSystem`, and pop `app` from `sys.modules` (see the `api` fixture in `test_rag_system.py`).
- Robustness tests pin down that nothing on the tool path may raise. If an exception gets out, `app.py` turns it into a 500 and the UI shows "Query failed". `AIGenerator._create` retries a Groq `tool_use_failed` once, then returns `FALLBACK_MESSAGE`. `ToolManager.execute_tool` drops arguments the tool's schema does not declare and returns tool errors as text to the model.
