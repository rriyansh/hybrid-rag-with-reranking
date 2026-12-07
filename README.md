# Hybrid RAG with reranking

A local PDF question-answering workspace. Upload a text-based PDF, index it, ask a question, and inspect the retrieved sources and pipeline trace alongside the answer.

## Run on macOS

From the repo root, after pulling the latest `main`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
```

Copy `.env.example` to `.env` at the repo root and fill in `OPENAI_API_KEY`. Use a real key locally, and don't commit it or paste it into the browser. Then run:

```bash
python -m uvicorn backend.api:app --reload --port 8000
```

Open <http://127.0.0.1:8000/> after the terminal says **Application startup complete**. The first run may download the FlashRank model and tokenizer data. FastAPI serves the UI itself; there is no separate Node or npm server. If you followed the old terminal patch and `git status --short` lists `backend/core/rag_engine.py`, review or stash your own edits before pulling. Do not paste the old heredoc patch again.

## How it fits together

- `backend/api.py` serves `frontend/index.html` and exposes `/status`, `/stream/upload`, `/stream/ask`, and `/reset`. The two stream routes accept multipart form data and return server-sent events. Use text-based PDFs up to 20 MiB and 200 pages, and questions up to 4,000 characters. Workspace mutations run one at a time; a competing request receives HTTP 409. Uploads end with `DONE`; questions end with `FINAL_ANSWER`. The UI also reads `ERROR` events.
- `backend/core/rag_engine.py` extracts and chunks PDF text, embeds it with OpenAI, stores vectors in in-memory Qdrant, and builds a BM25 keyword index with Unicode-aware word matching. Small collections still produce keyword matches, and each embedding response is checked before vectors are added to the index. It merges dense and keyword results, reranks them with FlashRank, and passes the strongest chunks to the chat model with filename and page labels. The API returns unique source pages separately as `{source, page}` values in rank order. If there are no ranked passages, the engine returns an explicit no-evidence result without generating an answer. Rename a PDF before uploading if its filename is already indexed.
- `frontend/index.html` is a responsive, single-page workspace with a three-step PDF → question → evidence guide, a drag-and-drop queue for up to 10 PDFs, an indexed document list, example questions, and copyable answers with citations. The queue starts only on confirmation, indexes one file at a time, records individual failures, and can pause after the current file. A collapsible pipeline trace displays diagnostics; the optional 3D map loads only on request. It blocks repeat submits while a request is in flight and reports stream errors instead of displaying a false success. There is a text fallback if WebGL or Three.js is unavailable.
- `backend/core/memory.py` stores recent turns in a local JSON file. The PDF index is process-wide and in memory, so restarting clears the index. Reset clears the shared index and the current session’s saved turns. After a reset or restart, older sessions are not reused for follow-up context against a new index. Successful cited turns are stored together and context sent for follow-ups is length-limited.

Run the regression test with `python -m unittest discover -s tests -v`. The suite checks the upload lifecycle, validation, operation conflicts, stream errors, rank order, and deduplicated citations without making OpenAI calls. With Node installed, run `python scripts/check_frontend.py` to check the embedded JavaScript.

This repository is a local prototype, not an authenticated multi-user service. Keep it bound to localhost. New PDF uploads are staged in a temporary directory and removed after indexing; earlier versions' uploads may still be in `backend/temp_uploads/`. Chat history is stored on disk, and extracted text, questions, and relevant context are sent to OpenAI. Use only documents you are allowed to share with the model provider.
