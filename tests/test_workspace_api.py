import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from openai import APIConnectionError
from pypdf import PdfWriter

from backend.core.memory import ConversationMemory
from backend.core.rag_engine import HybridRAGEngine, NO_EVIDENCE_MESSAGE, PDFIndexError
from backend.core.uploads import staged_pdf, staged_upload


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
        engine = Mock(
            indexed_files=[], chunks_store=[], source_records=[],
            chat_provider="test", llm_model="test", embedding_provider="test",
            embedding_model="test", vector_dimension=0,
        )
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

    def test_status_serializes_empty_and_indexed_sources(self):
        fresh = self.client.get("/status")
        self.assertEqual(fresh.status_code, 200)
        self.assertEqual(fresh.json()["sources"], [])

        record = {
            "source_id": "doc-fixture",
            "source": "guide.pdf",
            "filename": "guide.pdf",
            "sha256": None,
            "source_type": "pdf",
        }
        self.engine.indexed_files = ["guide.pdf"]
        self.engine.source_records = [record]
        indexed = self.client.get("/status")
        self.assertEqual(indexed.status_code, 200)
        self.assertEqual(indexed.json()["sources"], [record])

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

    def test_staged_pdf_computes_sha256_while_streaming(self):
        raw = b"%PDF-1.7\n" + (b"chunk-data-" * 8000)
        expected_hash = hashlib.sha256(raw).hexdigest()
        with staged_pdf("streamed.pdf", io.BytesIO(raw)) as staged:
            self.assertEqual(staged.name, "streamed.pdf")
            self.assertEqual(staged.sha256, expected_hash)
            self.assertEqual(staged.size, len(raw))
            self.assertEqual(Path(staged).read_bytes(), raw)

    def test_failed_indexing_can_be_retried_and_duplicate_returns_skipped(self):
        raw = b"%PDF-1.7\nretry-and-dedup-fixture"
        expected_hash = hashlib.sha256(raw).hexdigest()
        attempts = {"count": 0}

        def flaky_ingest(path, callback=None, content_sha256=None):
            self.assertEqual(content_sha256, expected_hash)
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise PDFIndexError("Transient failure before commit.")
            if attempts["count"] == 2:
                if callback:
                    callback({"step": "INDEXING_COMPLETE", "data": {"source": "retry.pdf"}})
                return {"status": "indexed", "file": "retry.pdf", "source": "retry.pdf", "sha256": content_sha256}
            skip_data = {
                "status": "skipped",
                "reason": "duplicate_content",
                "file": "retry-dup.pdf",
                "duplicate_of": "retry.pdf",
                "sha256": content_sha256,
            }
            if callback:
                callback({"step": "INDEXING_SKIPPED", "data": skip_data})
            return skip_data

        self.engine.ingest_pdf.side_effect = flaky_ingest

        first = self.client.post("/upload", files={"file": ("retry.pdf", raw, "application/pdf")})
        self.assertEqual(first.status_code, 422)

        second = self.client.post("/upload", files={"file": ("retry.pdf", raw, "application/pdf")})
        self.assertEqual(second.status_code, 200)
        self.assertEqual(second.json()["status"], "indexed")

        dup_std = self.client.post("/upload", files={"file": ("retry-dup.pdf", raw, "application/pdf")})
        self.assertEqual(dup_std.status_code, 200)
        self.assertEqual(dup_std.json()["status"], "skipped")
        self.assertEqual(dup_std.json()["duplicate_of"], "retry.pdf")

        dup_stream = self.client.post("/stream/upload", files={"file": ("retry-dup.pdf", raw, "application/pdf")})
        self.assertEqual(dup_stream.status_code, 200)
        self.assertEqual([ev["step"] for ev in events(dup_stream)], ["INDEXING_SKIPPED", "DONE"])

    def test_image_upload_validation_and_local_ocr_routing(self):
        bad_png = {"file": ("diagram.png", b"not-a-png", "image/png")}
        self.assertEqual(self.client.post("/upload", files=bad_png).status_code, 400)
        self.engine.ingest_image.assert_not_called()

        png_bytes = b"\x89PNG\r\n\x1a\nvalid-png-header"
        with staged_upload("diagram.png", io.BytesIO(png_bytes)) as staged:
            self.assertEqual(staged.kind, "image")
            self.assertEqual(staged.sha256, hashlib.sha256(png_bytes).hexdigest())

        def handle_image(path, callback=None, content_sha256=None, enable_ocr=True):
            self.assertTrue(enable_ocr)
            out = {
                "status": "indexed",
                "file": "diagram.png",
                "source": "diagram.png",
                "source_type": "image",
                "source_id": f"img-{content_sha256[:12]}",
                "sha256": content_sha256,
            }
            if callback:
                callback({"step": "INDEXING_COMPLETE", "data": out})
            return out

        self.engine.ingest_image.side_effect = handle_image
        res = self.client.post(
            "/upload",
            files={"file": ("diagram.png", png_bytes, "image/png")},
            data={"enable_ocr": "true"},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["source_type"], "image")

    def test_distinguishes_no_evidence_from_provider_error(self):
        self.engine.query.return_value = {
            "status": "no_evidence",
            "answer": NO_EVIDENCE_MESSAGE,
            "citations": [],
        }
        no_ev = self.client.post("/ask", data={"query": "Unmentioned metric"})
        self.assertEqual(no_ev.status_code, 200)
        self.assertEqual(no_ev.json()["status"], "no_evidence")
        self.assertIn("I can’t verify that from the sources I found", no_ev.json()["answer"])

        self.engine.query.side_effect = APIConnectionError(request=Mock())
        prov_err_http = self.client.post("/ask", data={"query": "Anything"})
        self.assertEqual(prov_err_http.status_code, 503)

        prov_err_stream = self.client.post("/stream/ask", data={"query": "Anything"})
        evs = events(prov_err_stream)
        self.assertEqual([e["step"] for e in evs], ["ERROR", "FINAL_ANSWER"])
        self.assertEqual(evs[0]["data"]["error_type"], "provider_error")
