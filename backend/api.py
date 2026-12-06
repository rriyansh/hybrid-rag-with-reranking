import os
import json
import queue
import threading
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from core.rag_engine import HybridRAGEngine
from core.memory import ConversationMemory

app = FastAPI(title="Hybrid-Search Enterprise RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY environment variable is not set.")

engine = HybridRAGEngine(api_key=OPENAI_API_KEY)
memory = ConversationMemory()

os.makedirs("temp_uploads", exist_ok=True)
FRONTEND_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html"))

@app.get("/")
async def serve_ui():
    if os.path.exists(FRONTEND_PATH):
        return FileResponse(FRONTEND_PATH)
    return {"status": "Backend running", "message": "Frontend folder not found. Use /docs for API."}

@app.post("/upload")
async def upload_standard(file: UploadFile = File(...)):
    path = f"temp_uploads/{file.filename}"
    with open(path, "wb") as f:
        f.write(await file.read())
    engine.ingest_pdf(path)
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
    path = f"temp_uploads/{file.filename}"
    with open(path, "wb") as f:
        f.write(await file.read())

    q = queue.Queue()

    def worker():
        try:
            engine.ingest_pdf(path, callback=lambda event: q.put(event))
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
