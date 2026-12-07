# Hybrid RAG with reranking

A local PDF question-answering workspace. Upload a text-based PDF, index it, ask a question, and inspect the retrieved sources and pipeline trace alongside the answer.

## Run on macOS

From the repo root, after pulling the latest `main`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
```

Create a root `.env` containing `OPENAI_API_KEY=your_key_here`. Use a real key locally, and don't commit it or paste it into the browser. Then run:

```bash
python -m uvicorn backend.api:app --reload --port 8000
```

Open <http://127.0.0.1:8000/> after the terminal says **Application startup complete**. The first run may download the FlashRank model and tokenizer data. FastAPI serves the UI itself; there is no separate Node or npm server. If you followed the old terminal patch and `git status --short` lists `backend/core/rag_engine.py`, review or stash your own edits before pulling. Do not paste the old heredoc patch again.

## How it fits together

- `backend/api.py` serves `frontend/index.html` and exposes `/status`, `/stream/upload`, `/stream/ask`, and `/reset`. The two stream routes accept multipart form data and return server-sent events. Use text-based PDFs up to 20 MiB and 200 pages, and questions up to 4,000 characters. Workspace mutations run one at a time; a competing request receives HTTP 409. Uploads end with `DONE`; questions end with `FINAL_ANSWER`. The UI also reads `ERROR` events.
- `backend/core/rag_engine.py` extracts and chunks PDF text, embeds it with OpenAI, stores vectors in in-memory Qdrant, and builds a BM25 keyword index. It merges dense and keyword results, reranks them with FlashRank, and passes the strongest chunks to the chat model with filename and page labels. The API returns citations separately as `{source, page}` values.
- `frontend/index.html` is a responsive, single-page workspace with an index status, an answer-and-sources panel, and a pipeline trace. It blocks repeat submits while a request is in flight and reports stream errors instead of displaying a false success. The optional Three.js visualization has a fallback when WebGL or the library is unavailable.
- `backend/core/memory.py` stores recent turns in a local JSON file. The PDF index is process-wide and in memory, so restarting clears the index. Reset clears the shared index and the current session's saved turns.

Run the regression test with `python -m unittest discover -s tests -v`. It checks rank order, source-labeled prompt context, and citation output without making OpenAI calls.

This repository is a local prototype, not an authenticated multi-user service. Keep it bound to localhost. New PDF uploads are staged in a temporary directory and removed after indexing; earlier versions' uploads may still be in `backend/temp_uploads/`. Chat history is stored on disk, and extracted text, questions, and relevant context are sent to OpenAI. Use only documents you are allowed to share with the model provider.
