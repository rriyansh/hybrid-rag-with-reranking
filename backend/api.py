import json
import os
import queue
import sys
import threading
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
sys.path.insert(0, str(BASE_DIR))

load_dotenv(ROOT_DIR / ".env")
load_dotenv(BASE_DIR / ".env")

from core.memory import ConversationMemory
from core.rag_engine import HybridRAGEngine

app = FastAPI(title="Hybrid-Search Enterprise RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is missing. Set it in .env or environment variables.")

engine = HybridRAGEngine(api_key=OPENAI_API_KEY)
memory = ConversationMemory(storage_path=str(BASE_DIR / "chat_memory.json"))

UPLOAD_DIR = BASE_DIR / "temp_uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
FRONTEND_PATH = ROOT_DIR / "frontend" / "index.html"


@app.get("/")
async def serve_ui():
    if FRONTEND_PATH.exists():
        return FileResponse(str(FRONTEND_PATH))
    return {"status": "Backend running", "docs": "/docs"}


@app.get("/status")
async def get_status():
    return {
        "indexed_files": engine.indexed_files,
        "total_chunks": len(engine.chunks_store),
        "embedding_model": engine.embedding_model,
        "llm_model": engine.llm_model,
    }


@app.post("/reset")
async def reset_system(session_id: str = Form("default")):
    engine.reset_index()
    memory.clear_session(session_id)
    return {"status": "reset_complete"}


@app.post("/upload")
async def upload_standard(file: UploadFile = File(...)):
    path = UPLOAD_DIR / file.filename
    with open(path, "wb") as f:
        f.write(await file.read())
    engine.ingest_pdf(str(path))
    return {"status": "indexed", "file": file.filename}


@app.post("/ask")
async def ask_standard(query: str = Form(...), session_id: str = Form("default")):
    history = memory.get_formatted_history(session_id)
    result = engine.query(query, chat_history=history)
    memory.add_message(session_id, "user", query)
    memory.add_message(session_id, "assistant", result["answer"])
    return result


@app.post("/stream/upload")
async def stream_upload(file: UploadFile = File(...)):
    path = UPLOAD_DIR / file.filename
    with open(path, "wb") as f:
        f.write(await file.read())

    q = queue.Queue()

    def worker():
        try:
            engine.ingest_pdf(str(path), callback=lambda event: q.put(event))
        except Exception as e:
            q.put({"step": "ERROR", "data": {"message": str(e)}})
        finally:
            q.put({"step": "DONE", "data": {}})

    threading.Thread(target=worker, daemon=True).start()

    def event_stream():
        while True:
            event = q.get()
            yield f"data: {json.dumps(event)}\n\n"
            if event["step"] == "DONE":
                break

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/stream/ask")
async def stream_ask(query: str = Form(...), session_id: str = Form("default")):
    q = queue.Queue()
    history = memory.get_formatted_history(session_id)

    def worker():
        try:
            res = engine.query(query, chat_history=history, callback=lambda event: q.put(event))
            memory.add_message(session_id, "user", query)
            memory.add_message(session_id, "assistant", res["answer"])
            q.put({"step": "FINAL_ANSWER", "data": res})
        except Exception as e:
            q.put({"step": "ERROR", "data": {"message": str(e)}})
            q.put({"step": "FINAL_ANSWER", "data": {"answer": f"Error: {str(e)}", "citations": []}})

    threading.Thread(target=worker, daemon=True).start()

    def event_stream():
        while True:
            event = q.get()
            yield f"data: {json.dumps(event)}\n\n"
            if event["step"] == "FINAL_ANSWER":
                break

    return StreamingResponse(event_stream(), media_type="text/event-stream")
