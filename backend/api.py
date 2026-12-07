import json
import logging
import os
import queue
import threading
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from openai import APIConnectionError, AuthenticationError, RateLimitError
from pypdf.errors import PdfReadError

from .core.memory import ConversationMemory
from .core.rag_engine import HybridRAGEngine, PDFIndexError
from .core.uploads import MAX_PDF_BYTES, UploadError, staged_pdf

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
FRONTEND_PATH = ROOT_DIR / "frontend" / "index.html"
log = logging.getLogger(__name__)

load_dotenv(ROOT_DIR / ".env")
load_dotenv(BASE_DIR / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is missing. Set it in .env or environment variables.")

app = FastAPI(title="Hybrid RAG Workspace API")
engine = HybridRAGEngine(api_key=OPENAI_API_KEY)
memory = ConversationMemory(storage_path=str(BASE_DIR / "chat_memory.json"))
operation = threading.Lock()
history_scope = uuid4().hex


@app.get("/")
def serve_ui():
    if FRONTEND_PATH.is_file():
        return FileResponse(FRONTEND_PATH)
    return {"status": "Backend running", "docs": "/docs"}


@app.get("/status")
def get_status():
    return {
        "indexed_files": list(engine.indexed_files),
        "total_chunks": len(engine.chunks_store),
        "embedding_model": engine.embedding_model,
        "llm_model": engine.llm_model,
        "busy": operation.locked(),
    }


def acquire_operation():
    if not operation.acquire(blocking=False):
        raise HTTPException(409, "Another workspace operation is in progress. Try again shortly.")


def public_error(error):
    if isinstance(error, UploadError):
        return error.status_code, str(error)
    if isinstance(error, PDFIndexError):
        return 422, str(error)
    if isinstance(error, PdfReadError):
        return 422, "This PDF could not be read. Try exporting a fresh copy."
    if isinstance(error, AuthenticationError):
        return 502, "OpenAI did not accept the API key. Check your .env and restart the server."
    if isinstance(error, RateLimitError):
        return 503, "OpenAI is rate-limiting requests or the account is out of quota. Check billing or try again later."
    if isinstance(error, APIConnectionError):
        return 503, "Could not reach OpenAI. Check your network and try again."
    log.error("Workspace operation failed: %s", type(error).__name__)
    return 500, "The workspace could not complete the request. Check the server log and try again."


def run_operation(action):
    acquire_operation()
    try:
        return action()
    except Exception as error:
        code, message = public_error(error)
        raise HTTPException(code, message) from error
    finally:
        operation.release()


def stream_operation(action, terminal, fallback=None):
    acquire_operation()
    events = queue.Queue()

    def send(step, data):
        events.put({"step": step, "data": data})

    def work():
        result = None
        try:
            result = action(events.put)
        except Exception as error:
            code, message = public_error(error)
            send("ERROR", {"message": message, "status": code})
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
            yield f"data: {json.dumps(event)}\n\n"
            if event["step"] == terminal:
                break

    return StreamingResponse(
        event_stream(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def stage_upload(file):
    if file.size is not None and file.size > MAX_PDF_BYTES:
        raise HTTPException(413, "PDFs must be 20 MiB or smaller.")
    return staged_pdf(file.filename or "", file.file)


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
    return result


@app.post("/reset")
def reset_system(session_id: str = Form("default", max_length=128)):
    def reset():
        global history_scope
        # Changing the corpus also invalidates old follow-up context.
        memory.clear_session(f"{history_scope}:{session_id}")
        engine.reset_index()
        history_scope = uuid4().hex
        return {"status": "reset_complete"}

    return run_operation(reset)


@app.post("/upload")
def upload_standard(file: UploadFile = File(...)):
    source = stage_upload(file)

    def index():
        with source as path:
            engine.ingest_pdf(str(path))
            return {"status": "indexed", "file": path.name}

    return run_operation(index)


@app.post("/ask")
def ask_standard(query: str = Form(...), session_id: str = Form("default", max_length=128)):
    query = validate_query(query)
    return run_operation(lambda: answer(query, session_id))


@app.post("/stream/upload")
def stream_upload(file: UploadFile = File(...)):
    source = stage_upload(file)
    # Stage while FastAPI still owns the incoming upload stream. The worker
    # owns the temporary file after it starts and removes it on every outcome.
    try:
        path = source.__enter__()
    except UploadError as error:
        raise HTTPException(error.status_code, str(error)) from error

    def index(callback):
        try:
            engine.ingest_pdf(str(path), callback=callback)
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
