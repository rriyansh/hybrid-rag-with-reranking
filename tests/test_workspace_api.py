import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from pypdf import PdfWriter

from backend.core.memory import ConversationMemory
from backend.core.rag_engine import HybridRAGEngine, PDFIndexError


with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
    with patch("backend.core.rag_engine.HybridRAGEngine"):
        from backend import api


def events(response):
    return [
        json.loads(line[6:]) for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


class WorkspaceAPITest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.workspace = Path(temp.name)
        engine = Mock(indexed_files=[], chunks_store=[], llm_model="test", embedding_model="test")
        self.addCleanup(patch.stopall)
        patch.object(api, "engine", engine).start()
        patch.object(api, "memory", ConversationMemory(str(self.workspace / "history.json"))).start()
        self.engine = engine
        self.client = TestClient(api.app)

    def test_valid_pdf_is_removed_after_upload_in_both_modes(self):
        staged = []

        def inspect(path, callback=None):
            local = Path(path)
            self.assertEqual(local.name, "Notes.pdf")
            self.assertEqual(local.read_bytes(), b"%PDF-1.7\nfixture")
            staged.append(local)
            if callback:
                callback({"step": "INDEXING_COMPLETE", "data": {"total_indexed_chunks": 1}})

        self.engine.ingest_pdf.side_effect = inspect
        payload = {"file": ("Notes.pdf", b"%PDF-1.7\nfixture", "application/pdf")}
        result = self.client.post("/upload", files=payload)
        self.assertEqual(result.json(), {"status": "indexed", "file": "Notes.pdf"})
        streamed = self.client.post("/stream/upload", files=payload)
        self.assertEqual([item["step"] for item in events(streamed)], ["INDEXING_COMPLETE", "DONE"])
        self.assertEqual(len(staged), 2)
        self.assertTrue(all(not path.exists() for path in staged))
        self.assertNotEqual(staged[0].parent, staged[1].parent)

    def test_rejects_non_pdf_and_over_limit(self):
        broken = {"file": ("Notes.pdf", b"plain text", "application/pdf")}
        for route in ("/upload", "/stream/upload"):
            self.assertEqual(self.client.post(route, files=broken).status_code, 400)
        with patch.object(api, "MAX_PDF_BYTES", 12):
            too_large = {"file": ("Notes.pdf", b"%PDF-1.7\nfixture", "application/pdf")}
            self.assertEqual(self.client.post("/upload", files=too_large).status_code, 413)
        self.engine.ingest_pdf.assert_not_called()

    def test_scanned_or_empty_pdf_does_not_report_success(self):
        self.engine.ingest_pdf.side_effect = PDFIndexError("No extractable text found.")
        payload = {"file": ("Blank.pdf", b"%PDF-1.7\nfixture", "application/pdf")}
        self.assertEqual(self.client.post("/upload", files=payload).status_code, 422)
        streamed = self.client.post("/stream/upload", files=payload)
        self.assertEqual([item["step"] for item in events(streamed)], ["ERROR", "DONE"])

    def test_engine_rejects_real_blank_pdf_without_embedding(self):
        blank = self.workspace / "blank.pdf"
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        writer.write(blank)
        engine = HybridRAGEngine.__new__(HybridRAGEngine)
        engine.indexed_files = []
        with self.assertRaisesRegex(PDFIndexError, "No extractable text"):
            engine.ingest_pdf(str(blank))

    def test_busy_operation_does_not_allow_reset_or_queries(self):
        with api.operation:
            self.assertTrue(self.client.get("/status").json()["busy"])
            self.assertEqual(self.client.post("/reset").status_code, 409)
            self.assertEqual(self.client.post("/stream/ask", data={"query": "Hello"}).status_code, 409)
        self.assertFalse(self.client.get("/status").json()["busy"])
        self.engine.reset_index.assert_not_called()

    def test_question_validation_and_public_stream_error(self):
        self.assertEqual(self.client.post("/stream/ask", data={"query": "   "}).status_code, 422)
        self.assertEqual(self.client.post("/ask", data={"query": "a" * 4_001}).status_code, 422)
        self.engine.query.side_effect = RuntimeError("private model response")
        result = self.client.post("/stream/ask", data={"query": "A question"})
        self.assertNotIn("private model response", result.text)
        self.assertEqual([event["step"] for event in events(result)], ["ERROR", "FINAL_ANSWER"])
        self.assertFalse(self.client.get("/status").json()["busy"])

    def test_reset_does_not_reuse_stale_conversation_history(self):
        self.engine.query.return_value = {
            "answer": "See the guide.", "citations": [{"source": "guide.pdf", "page": 1}],
        }
        def ask(session_id, query):
            return self.client.post("/ask", data={"session_id": session_id, "query": query})

        self.assertEqual(ask("first", "First question").status_code, 200)
        self.assertEqual(ask("second", "Other tab").status_code, 200)
        self.assertEqual(ask("first", "Follow-up").status_code, 200)
        self.assertIn("First question", self.engine.query.call_args.kwargs["chat_history"])
        self.assertEqual(self.client.post("/reset", data={"session_id": "second"}).status_code, 200)
        self.assertEqual(ask("first", "New corpus").status_code, 200)
        self.assertEqual(self.engine.query.call_args.kwargs["chat_history"], "")
