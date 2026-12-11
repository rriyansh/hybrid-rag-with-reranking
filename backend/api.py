"""FastAPI server with multi-model discovery, runtime switching, and SSE pipelines."""
from contextlib import asynccontextmanager
import inspect
import json
import logging
import os
from pathlib import Path
import queue
import threading
from typing import Optional
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from openai import APIConnectionError, APIStatusError, AuthenticationError, NotFoundError, RateLimitError
from pydantic import BaseModel, Field
from pypdf.errors import PdfReadError

try:
    from .core.memory import ConversationMemory
    from .core.ocr import LocalOCRError, detect_local_ocr
    from .core.providers import ProviderRegistry
    from .core.rag_engine import HybridRAGEngine, MAX_CHUNKS_PER_PDF, MAX_PAGES_PER_PDF, PDFIndexError
    from .core.uploads import MAX_PDF_BYTES, SUPPORTED_EXTENSIONS, UploadError, staged_upload
except ImportError:
    from core.memory import ConversationMemory
    from core.ocr import LocalOCRError, detect_local_ocr
    from core.providers import ProviderRegistry
    from core.rag_engine import HybridRAGEngine, MAX_CHUNKS_PER_PDF, MAX_PAGES_PER_PDF, PDFIndexError
    from core.uploads import MAX_PDF_BYTES, SUPPORTED_EXTENSIONS, UploadError, staged_upload

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
FRONTEND_PATH = ROOT_DIR / "frontend" / "index.html"
log = logging.getLogger(__name__)

load_dotenv(ROOT_DIR / ".env")
load_dotenv(BASE_DIR / ".env")

registry = ProviderRegistry()
has_openai_key = bool(registry.openai_api_key)

default_chat_provider = os.getenv(
    "DEFAULT_CHAT_PROVIDER",
    "openai" if has_openai_key else "ollama",
).strip().lower()
default_chat_model = os.getenv(
    "DEFAULT_CHAT_MODEL",
    "gpt-4o-mini" if default_chat_provider == "openai" else "llama3.2",
).strip()

default_embed_provider = os.getenv(
    "DEFAULT_EMBEDDING_PROVIDER",
    "openai" if has_openai_key else "ollama",
).strip().lower()
default_embed_model = os.getenv(
    "DEFAULT_EMBEDDING_MODEL",
    "text-embedding-3-small" if default_embed_provider == "openai" else "nomic-embed-text",
).strip()

qdrant_path = ":memory:" if os.getenv("PYTEST_CURRENT_TEST") else os.getenv("QDRANT_PATH", "backend/qdrant_data").strip()

engine = HybridRAGEngine(
    registry=registry,
    chat_provider=default_chat_provider,
    llm_model=default_chat_model,
    embedding_provider=default_embed_provider,
    embedding_model=default_embed_model,
    storage_path=qdrant_path,
)
memory = ConversationMemory(storage_path=str(BASE_DIR / "chat_memory.json"))
operation = threading.Lock()
history_scope = uuid4().hex


def _json_safe(value, _seen=None):
    """Prevents MagicMock or circular references from triggering jsonable_encoder RecursionError."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if _seen is None:
        _seen = set()
    obj_id = id(value)
    if obj_id in _seen:
        return None
    if isinstance(value, dict):
        _seen.add(obj_id)
        return {str(k): _json_safe(v, _seen) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        _seen.add(obj_id)
        return [_json_safe(v, _seen) for v in value]
    return str(value)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    if hasattr(engine, "close"):
        engine.close()


app = FastAPI(title="Hybrid RAG Motion Studio API", lifespan=lifespan)


class ModelConfigRequest(BaseModel):
    chat_provider: Optional[str] = Field(default=None, max_length=32)
    llm_model: Optional[str] = Field(default=None, max_length=160)
    chat_base_url: Optional[str] = Field(default=None, max_length=256)
    embedding_provider: Optional[str] = Field(default=None, max_length=32)
    embedding_model: Optional[str] = Field(default=None, max_length=160)
    embedding_base_url: Optional[str] = Field(default=None, max_length=256)
    force_reset: bool = False
    local_ocr_enabled: Optional[bool] = None


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/")
def serve_ui():
    if FRONTEND_PATH.is_file():
        return FileResponse(FRONTEND_PATH)
    return {"status": "Backend running", "docs": "/docs"}


def _ocr_info() -> dict:
    getter = getattr(engine, "get_ocr_status", None)
    if callable(getter):
        info = getter()
        if isinstance(info, dict):
            return info
    base = detect_local_ocr().to_dict()
    base["enabled"] = bool(getattr(engine, "local_ocr_enabled", True))
    return base


@app.get("/models")
def list_models():
    catalog = registry.discover_catalog()
    return _json_safe({
        **catalog,
        "active": engine.get_model_config(),
        "embedding_locked": len(engine.chunks_store) > 0,
        "ocr": _ocr_info(),
    })


@app.get("/status")
def get_status():
    reranker = getattr(engine, "reranker", None)
    raw_backend = getattr(reranker, "active_backend", None)
    raw_storage = getattr(engine, "storage_mode", None)
    return _json_safe({
        "indexed_files": list(engine.indexed_files),
        "total_chunks": len(engine.chunks_store),
        "chat_provider": engine.chat_provider,
        "llm_model": engine.llm_model,
        "embedding_provider": engine.embedding_provider,
        "embedding_model": engine.embedding_model,
        "vector_dimension": engine.vector_dimension,
        "reranker_backend": raw_backend if isinstance(raw_backend, str) else "custom",
        "storage_mode": raw_storage if isinstance(raw_storage, str) else "memory",
        "busy": operation.locked(),
        "sources": list(getattr(engine, "source_records", [])),
        "ocr": _ocr_info(),
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        "limits": {
            "max_pdf_bytes": MAX_PDF_BYTES,
            "max_pages_per_pdf": MAX_PAGES_PER_PDF,
            "max_chunks_per_pdf": MAX_CHUNKS_PER_PDF,
        },
    })


@app.post("/config")
def update_model_config(payload: ModelConfigRequest):
    def apply():
        global history_scope
        had_chunks = len(engine.chunks_store) > 0
        kwargs = {
            "chat_provider": payload.chat_provider,
            "llm_model": payload.llm_model,
            "chat_base_url": payload.chat_base_url,
            "embedding_provider": payload.embedding_provider,
            "embedding_model": payload.embedding_model,
            "embedding_base_url": payload.embedding_base_url,
            "force_reset": payload.force_reset,
        }
        try:
            params = inspect.signature(engine.configure_models).parameters
            if "local_ocr_enabled" in params:
                kwargs["local_ocr_enabled"] = payload.local_ocr_enabled
        except (TypeError, ValueError):
            pass
        updated = engine.configure_models(**kwargs)
        if had_chunks and len(engine.chunks_store) == 0:
            history_scope = uuid4().hex
        return {"status": "updated", "active": updated}

    return run_operation(apply)


def acquire_operation():
    if not operation.acquire(blocking=False):
        raise HTTPException(409, "Another workspace operation is in progress. Try again shortly.")


def classify_error(error) -> tuple[int, str, str]:
    if isinstance(error, (UploadError, ValueError)) and not isinstance(error, PdfReadError):
        status = getattr(error, "status_code", 422)
        return status, str(error), "validation_error"
    if isinstance(error, (PDFIndexError, LocalOCRError)):
        return 422, str(error), "validation_error"
    if isinstance(error, PdfReadError):
        return 422, "This PDF could not be read. Try exporting a fresh copy.", "validation_error"
    if isinstance(error, AuthenticationError):
        return 502, "The provider rejected the API key. Check your .env or switch to local Ollama.", "provider_error"
    if isinstance(error, NotFoundError):
        return 422, "Model not found on provider. Run 'ollama pull <model>' or choose an installed model.", "provider_error"
    if isinstance(error, RateLimitError):
        return 503, "Provider rate limit exceeded. Switch to local Ollama.", "provider_error"
    if isinstance(error, APIConnectionError):
        return 503, "Cannot reach AI provider. Start Ollama and try again.", "provider_error"
    if isinstance(error, APIStatusError):
        return 502, f"Model provider returned HTTP {error.status_code}.", "provider_error"
    log.error("Workspace operation failed: %s", type(error).__name__)
    return 500, "The workspace could not complete the request. Check the server log and try again.", "provider_error"


def public_error(error):
    code, message, _ = classify_error(error)
    return code, message


def run_operation(action):
    acquire_operation()
    try:
        return _json_safe(action())
    except Exception as error:
        code, message = public_error(error)
        raise HTTPException(code, message) from error
    finally:
        operation.release()


def stream_operation(action, terminal, fallback=None):
    acquire_operation()
    events = queue.Queue()

    def send(step, data):
        events.put({"step": step, "data": _json_safe(data)})

    def work():
        result = None
        try:
            result = action(events.put)
        except Exception as error:
            code, message, error_type = classify_error(error)
            send("ERROR", {"message": message, "status": code, "error_type": error_type})
        finally:
            operation.release()
            send(terminal, result if result is not None else fallback or {})

    try:
        threading.Thread(target=work, daemon=True).start()
    except Exception:
        operation.release()
        raise

    def event_stream():
        while True:
            try:
                event = events.get(timeout=10)
            except queue.Empty:
                yield ": keep-alive\n\n"
                continue
            yield f"data: {json.dumps(_json_safe(event))}\n\n"
            if event["step"] == terminal:
                break

    return StreamingResponse(
        event_stream(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def stage_upload(file):
    if file.size is not None and file.size > MAX_PDF_BYTES:
        raise HTTPException(413, "Files must be 20 MiB or smaller.")
    return staged_upload(file.filename or "", file.file)


def validate_query(query):
    stripped = query.strip()
    if not stripped or len(stripped) > 4_000:
        raise HTTPException(422, "Enter a question between 1 and 4,000 characters.")
    return stripped


def answer(query, session_id, callback=None):
    scoped_id = f"{history_scope}:{session_id}"
    history = memory.get_formatted_history(scoped_id)
    result = engine.query(query, chat_history=history, callback=callback)
    if result.get("citations"):
        try:
            memory.add_turn(scoped_id, query, result["answer"])
        except OSError:
            log.warning("Could not save conversation history; returning the current answer.")
    return _json_safe(result)


@app.post("/reset")
def reset_system(session_id: str = Form("default", max_length=128)):
    def reset():
        global history_scope
        memory.clear_session(f"{history_scope}:{session_id}")
        engine.reset_index()
        history_scope = uuid4().hex
        return {"status": "reset_complete"}

    return run_operation(reset)


def invoke_ingest(path, callback=None, enable_ocr: bool = True):
    sha256 = getattr(path, "sha256", None)
    kind = getattr(path, "kind", "pdf")
    fn = engine.ingest_image if kind == "image" else engine.ingest_pdf
    side_effect = getattr(fn, "side_effect", None)
    target = side_effect if callable(side_effect) else fn
    try:
        params = inspect.signature(target).parameters
        has_var_kw = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())
        supports_hash = "content_sha256" in params or has_var_kw
        supports_ocr = kind == "image" and ("enable_ocr" in params or has_var_kw)
    except (TypeError, ValueError):
        supports_hash = False
        supports_ocr = False

    kwargs = {}
    if callback is not None:
        kwargs["callback"] = callback
    if supports_hash and sha256:
        kwargs["content_sha256"] = sha256
    if supports_ocr:
        kwargs["enable_ocr"] = enable_ocr
    return fn(str(path), **kwargs)


@app.post("/upload")
def upload_standard(file: UploadFile = File(...), enable_ocr: bool = Form(True)):
    source = stage_upload(file)

    def index():
        with source as path:
            outcome = invoke_ingest(path, enable_ocr=enable_ocr)
            if isinstance(outcome, dict) and outcome.get("status") == "skipped":
                return {
                    "status": "skipped",
                    "reason": outcome.get("reason", "duplicate_content"),
                    "file": outcome.get("file", path.name),
                    "duplicate_of": outcome.get("duplicate_of"),
                    "sha256": outcome.get("sha256") or getattr(path, "sha256", None),
                }
            if isinstance(outcome, dict) and outcome.get("source"):
                result = {"status": "indexed", "file": outcome["source"]}
                if outcome.get("source_id"):
                    result["source_id"] = outcome["source_id"]
                if outcome.get("source_type"):
                    result["source_type"] = outcome["source_type"]
                if outcome.get("sha256"):
                    result["sha256"] = outcome["sha256"]
                return result
            return {"status": "indexed", "file": path.name}

    return run_operation(index)


@app.post("/ask")
def ask_standard(query: str = Form(...), session_id: str = Form("default", max_length=128)):
    query = validate_query(query)
    return run_operation(lambda: answer(query, session_id))


@app.post("/stream/upload")
def stream_upload(file: UploadFile = File(...), enable_ocr: bool = Form(True)):
    source = stage_upload(file)
    try:
        path = source.__enter__()
    except UploadError as error:
        raise HTTPException(error.status_code, str(error)) from error

    def index(callback):
        try:
            outcome = invoke_ingest(path, callback=callback, enable_ocr=enable_ocr)
            if isinstance(outcome, dict):
                return outcome
        finally:
            source.__exit__(None, None, None)

    try:
        return stream_operation(index, "DONE")
    except Exception:
        source.__exit__(None, None, None)
        raise


@app.post("/stream/ask")
def stream_ask(query: str = Form(...), session_id: str = Form("default", max_length=128)):
    query = validate_query(query)
    return stream_operation(
        lambda callback: answer(query, session_id, callback),
        "FINAL_ANSWER",
        fallback={"answer": "No answer was generated.", "citations": []},
    )
