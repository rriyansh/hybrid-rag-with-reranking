# Hybrid RAG with Reranking

Ask questions about PDFs and get answers with filename and page citations. This project combines semantic and keyword search, reranks the retrieved passages, and shows what happened at each stage in a browser workbench.

## Tech stack

<p>
  <a href="https://www.python.org/"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/python/python-original.svg" alt="Python" title="Python" width="44" height="44"></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/fastapi/fastapi-original.svg" alt="FastAPI" title="FastAPI" width="44" height="44"></a>
  <a href="https://qdrant.tech/"><img src="https://github.com/qdrant/qdrant/raw/master/docs/logo.svg" alt="Qdrant" title="Qdrant" height="40"></a>
  <a href="https://developer.mozilla.org/en-US/docs/Web/JavaScript"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/javascript/javascript-original.svg" alt="JavaScript" title="JavaScript" width="44" height="44"></a>
</p>

| Layer | Tools | What they do |
| --- | --- | --- |
| Web server | Python 3.12, FastAPI, Uvicorn | Serve the UI and stream indexing and search events |
| PDF processing | pypdf, tiktoken | Extract page text and count tokens |
| Dense retrieval | OpenAI embeddings, Qdrant | Find semantically similar passages in an in-memory vector index |
| Keyword retrieval | BM25 via rank-bm25 | Find passages containing relevant words |
| Reranking | [FlashRank](https://github.com/PrithivirajDamodaran/FlashRank) | Reorder the merged results by relevance to the question |
| Answer generation | OpenAI chat model | Write an answer using the selected passages as evidence |
| Frontend | HTML, CSS, JavaScript, optional Three.js | Manage the PDF queue, show answers and sources, and inspect the pipeline |

## How it works

```text
PDFs -> Extract page text -> Split into overlapping passages
                                       |
                              +--------+--------+
                              |                 |
                         Qdrant vectors    BM25 keywords
                              |                 |
                              +--------+--------+
                                       |
Question ------------------------> Merge matches
                                       |
                              FlashRank reranking
                                       |
                         Top passages -> OpenAI answer
                                       |
                            Answer + filename/page sources
```

1. **Index documents.** Select or drop up to 10 PDFs, then click **Index queue**. Files process one at a time, with individual progress and retry controls. The backend extracts text and records the filename and page for each passage.
2. **Retrieve candidates.** The question runs through semantic search in Qdrant and keyword search in BM25. Combining both helps when a question uses different wording from the document or contains a term that needs an exact match.
3. **Rerank and answer.** FlashRank reorders the merged candidates. The strongest passages go to the chat model with their source labels. If no passages are retrieved, the app reports that instead of generating an answer.
4. **Review the evidence.** The UI lists unique source pages and lets you copy the answer with its citations. Expand the pipeline trace to inspect indexing, retrieval, reranking, and generation timings.

## Run locally on macOS

From Terminal:

```bash
git clone https://github.com/rriyansh/hybrid-rag-with-reranking.git
cd hybrid-rag-with-reranking
```

If the repo is already cloned, open its folder and skip the clone step. Set up Python and install the dependencies:

```bash
[ -d .venv ] || python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
[ -f .env ] || cp .env.example .env
```

Open `.env` locally and set `OPENAI_API_KEY`. Never commit a real key.

```bash
python -m uvicorn backend.api:app --reload --port 8000
```

After **Application startup complete**, open [http://127.0.0.1:8000](http://127.0.0.1:8000). FastAPI serves both the UI and the backend; there is no separate frontend server. The first run may download the reranker and tokenizer data.

## Project layout

| Path | Responsibility |
| --- | --- |
| `backend/api.py` | HTTP endpoints, server-sent events, and workspace operations |
| `backend/core/rag_engine.py` | PDF indexing, hybrid retrieval, reranking, and answers |
| `backend/core/retrieval.py` | Unicode-aware keyword tokenization and BM25 matching |
| `backend/core/uploads.py` | PDF validation and temporary file staging |
| `backend/core/memory.py` | Local chat history and bounded follow-up context |
| `frontend/index.html` | Responsive PDF and Q&A workbench |
| `tests/` | Regression tests for retrieval, uploads, API behavior, and memory |

## Verification

```bash
python -m unittest discover -s tests -v
python scripts/check_frontend.py   # Requires Node.js
```

[GitHub Actions](https://github.com/rriyansh/hybrid-rag-with-reranking/actions/runs/47859897218) passed 15 Python tests and the embedded JavaScript syntax check. The Python tests do not require an OpenAI API key.

## Limits and privacy

- Text-based PDFs only, up to 20 MiB and 200 pages per file. OCR scanned documents before uploading.
- The index is in memory and clears when the server restarts. New PDF uploads are staged temporarily and removed after processing. Chat history is stored locally as JSON.
- PDF text is sent to OpenAI for embeddings. Questions and selected context are sent for answer generation. Use only documents you are allowed to send to the provider.
- This is a localhost prototype, not an authenticated multi-user service. Do not expose it directly to the internet.
