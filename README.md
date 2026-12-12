# Hybrid RAG with Reranking for PDF Q&A

Ask questions about PDFs and get answers with filename and page citations. This local web workbench combines dense vector search in Qdrant with BM25 keyword search, reranks the resulting passages, and shows each step in a live browser trace. It also supports optional local OCR for JPG/PNG images.

[Portfolio case study and motion preview](https://iamreyansh.online/projects/hybrid-rag-with-reranking) · [GitHub Actions](https://github.com/rriyansh/hybrid-rag-with-reranking/actions)

## Architecture preview

![PDF text or standalone image OCR is chunked and indexed. Semantic and keyword candidates join before reranking and source-grounded response generation.](docs/architecture.svg)

<details>
<summary>Expand the detailed workflow diagram</summary>

```mermaid
flowchart TD
    A["Upload PDF or supported image"] --> B{"File type"}
    B -->|"PDF"| C["Extract text and page references"]
    B -->|"JPG or PNG"| D["Optional local image OCR"]
    C --> E["Chunk text with source metadata"]
    D --> E
    E --> V["Embed passages into Qdrant"]
    E --> K["Build the BM25 corpus"]
    Q["User question"] --> S["Vector search"]
    Q --> T["BM25 keyword search"]
    V --> S
    K --> T
    S --> M["Fuse candidates"]
    T --> M
    M --> R{"Usable candidates?"}
    R -->|"No"| N["Return no-evidence response"]
    R -->|"Yes"| P["Rerank and select evidence"]
    P --> F{"Enough evidence?"}
    F -->|"Yes"| G["Generate answer with source citations"]
    F -->|"No"| N
```

</details>

## Why use hybrid search and reranking?

Vector search finds passages that mean something similar to the question. BM25 picks up exact terms, part numbers and names that an embedding search can miss. Reranking then scores the combined candidates against the question before the application sends selected evidence to the answer model.

- **Index:** Manage the multi-file queue with progress and retry. The browser caps the queue at 1,000 files, not a recommended workload. Duplicate file content is detected before indexing. PDF processing preserves the original page; image-derived chunks are labeled as image sources.
- **Retrieve and explain:** Inspect the indexing, retrieval, reranking and generation timings. The configured reranker/provider can fall back when unavailable. The application returns a no-evidence response when no usable passage is found.
- **Choose the provider:** Ollama is the example default. LM Studio, OpenAI-compatible endpoints and a built-in fallback are supported by the configured provider registry. Keep all cloud keys unset and endpoints local to avoid a configured cloud fallback.
- **Keep documents private:** OCR extracts text locally when an optional backend is installed. If you enable a hosted embedding or chat provider, it can receive extracted document text, prompts or retrieved excerpts; local OCR alone does not make the next stages private.

## Run locally on macOS

```bash
git clone https://github.com/rriyansh/hybrid-rag-with-reranking.git
cd hybrid-rag-with-reranking
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
[ -f .env ] || cp .env.example .env
python -m uvicorn backend.api:app --reload --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). FastAPI serves the frontend; no separate frontend server is required. For the documented Ollama defaults, start Ollama and provide the chat and embedding models named in [`.env.example`](.env.example). With the example defaults, pull the models before starting FastAPI:

```sh
ollama pull llama3.2
ollama pull nomic-embed-text
```

Reranker and tokenizer components may download resources on first use. Use test documents before indexing sensitive ones.

## Preview and verify the retrieval path

Index a small text-layer PDF with a distinctive answer and a known page number. Ask one question the PDF can answer, then ask one on an unrelated topic. Compare the answer's sources with the actual pages and inspect the trace. The unrelated question should produce the no-evidence path when no usable matching passage is found. To exercise image OCR separately, use an unambiguous JPG or PNG with non-sensitive printed text and check the OCR setup first.

## Stack and file map

<p>
  <a href="https://www.python.org/"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/python/python-original.svg" alt="Python" title="Python" width="44" height="44"></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/fastapi/fastapi-original.svg" alt="FastAPI" title="FastAPI" width="44" height="44"></a>
  <a href="https://qdrant.tech/"><img src="https://github.com/qdrant/qdrant/raw/master/docs/logo.svg" alt="Qdrant" title="Qdrant" height="40"></a>
  <a href="https://developer.mozilla.org/en-US/docs/Web/JavaScript"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/javascript/javascript-original.svg" alt="JavaScript" title="JavaScript" width="44" height="44"></a>
</p>

| Layer | Source |
| --- | --- |
| FastAPI and server-sent events | [`backend/api.py`](backend/api.py) |
| pypdf, tiktoken, Qdrant and indexing | [`backend/core/rag_engine.py`](backend/core/rag_engine.py) |
| Unicode-aware BM25 | [`backend/core/retrieval.py`](backend/core/retrieval.py) |
| Provider and embedding fallback | [`backend/core/providers.py`](backend/core/providers.py) |
| FlashRank and fallback reranking | [`backend/core/reranker.py`](backend/core/reranker.py) |
| Optional local OCR | [`backend/core/ocr.py`](backend/core/ocr.py) |
| HTML, CSS and JavaScript workbench | [`frontend/index.html`](frontend/index.html) |

## Verification and boundaries

```bash
python -m unittest discover -s tests -v
python scripts/check_frontend.py   # Requires Node.js
```

[GitHub Actions](.github/workflows/verify.yml) runs separate Python and browser-script checks. The JavaScript check validates syntax, not the rendered UI. Provider and OCR integrations depend on local configuration; neither CI nor the portfolio preview establishes live model or OCR performance.

- PDFs are capped at 20 MiB, 200 pages and 3,000 chunks per upload. Scanned PDFs need a text layer before upload; optional OCR here is for supported standalone images.
- The app can use persistent local Qdrant storage as configured, with in-memory fallback. Check startup storage mode if you need data retained across restarts.
- This is a localhost prototype, not an authenticated multi-user service. Do not expose it directly to the Internet.
