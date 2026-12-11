import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from backend.core.rag_engine import HybridRAGEngine, PDFIndexError


def write_text_pdf(target: Path, text: str) -> Path:
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})
    })
    stream = DecodedStreamObject()
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream.set_data(f"BT /F1 12 Tf 20 260 Td ({escaped}) Tj ET".encode("ascii"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    with target.open("wb") as handle:
        writer.write(handle)
    return target


class RagEngineTest(TestCase):
    def test_query_passes_ranked_context_with_source_and_page(self):
        first = {"id": 0, "source": "handbook.pdf", "page": 2, "text": "Second page.", "tokens": 3}
        second = {"id": 1, "source": "guide.pdf", "page": 7, "text": "First result.", "tokens": 3}
        same_page = {**second, "id": 2, "text": "Related passage."}
        engine = HybridRAGEngine.__new__(HybridRAGEngine)
        engine.chunks_store = [first, second]
        engine.collection_name = "test"
        engine.llm_model = "test"
        engine._get_embeddings = Mock(return_value=[[0.1]])
        engine.qdrant = SimpleNamespace(
            query_points=Mock(return_value=SimpleNamespace(
                points=[SimpleNamespace(payload=first), SimpleNamespace(payload=second)]
            ))
        )
        engine.bm25 = SimpleNamespace(get_scores=Mock(return_value=[0, 0]))
        engine.reranker = SimpleNamespace(rerank=Mock(return_value=[
            {"meta": second, "score": 0.95}, {"meta": first, "score": 0.3},
            {"meta": same_page, "score": 0.2}
        ]))
        engine.count_tokens = Mock(return_value=20)
        create = Mock(return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="See [Page 7]."))],
            usage=SimpleNamespace(completion_tokens=5, total_tokens=25),
        ))
        engine.llm = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )

        result = engine.query("What does the guide say?")

        prompt = create.call_args.kwargs["messages"][1]["content"]
        self.assertIn(
            "[guide.pdf | Page 7]: First result.\n\n[handbook.pdf | Page 2]: Second page.", prompt
        )
        self.assertEqual(result["citations"], [
            {"page": 7, "source": "guide.pdf"}, {"page": 2, "source": "handbook.pdf"},
        ])

    def test_no_candidates_does_not_rerank_or_generate(self):
        engine = HybridRAGEngine.__new__(HybridRAGEngine)
        engine.chunks_store = [{"id": 1}]
        engine.collection_name = "test"
        engine._get_embeddings = Mock(return_value=[[0.1]])
        engine.qdrant = SimpleNamespace(query_points=Mock(return_value=SimpleNamespace(points=[])))
        engine.bm25 = SimpleNamespace(get_scores=Mock(return_value=[0]))
        engine.reranker = Mock()
        engine.llm = Mock()
        events = []

        result = engine.query("unknown phrase", callback=events.append)

        self.assertEqual(result["citations"], [])
        self.assertIn("I can’t verify that from the sources I found", result["answer"])
        self.assertIn("No matching passages", result["answer"])
        self.assertEqual([event["step"] for event in events], ["HYBRID_RETRIEVAL", "COMPLETED"])
        self.assertEqual(events[-1]["data"]["mode"], "no_evidence")
        engine.reranker.rerank.assert_not_called()
        engine.llm.chat.completions.create.assert_not_called()

    def test_skips_identical_pdf_bytes_under_different_filename(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first_pdf = write_text_pdf(root / "alpha.pdf", "Quarterly revenue grew twelve percent.")
            second_pdf = root / "beta.pdf"
            second_pdf.write_bytes(first_pdf.read_bytes())

            engine = HybridRAGEngine(embedding_provider="local-fallback")
            first_out = engine.ingest_pdf(str(first_pdf))
            self.assertEqual(first_out["status"], "indexed")
            self.assertEqual(first_out["source"], "alpha.pdf")

            events = []
            second_out = engine.ingest_pdf(str(second_pdf), callback=events.append)
            self.assertEqual(second_out["status"], "skipped")
            self.assertEqual(second_out["reason"], "duplicate_content")
            self.assertEqual(second_out["duplicate_of"], "alpha.pdf")
            self.assertEqual([ev["step"] for ev in events], ["INDEXING_SKIPPED"])
            self.assertEqual(engine.indexed_files, ["alpha.pdf"])
            self.assertEqual(len(engine.chunks_store), 1)

    def test_indexes_different_pdf_bytes_with_same_filename_and_distinct_source_ids(self):
        with TemporaryDirectory() as tmp:
            dir_a = Path(tmp) / "batch_a"
            dir_b = Path(tmp) / "batch_b"
            dir_a.mkdir()
            dir_b.mkdir()
            pdf_a = write_text_pdf(dir_a / "report.pdf", "Alpha launch checklist for turbine calibration.")
            pdf_b = write_text_pdf(dir_b / "report.pdf", "Beta safety protocol for coolant pressure.")

            engine = HybridRAGEngine(embedding_provider="local-fallback", chat_provider="local-fallback")
            out_a = engine.ingest_pdf(str(pdf_a))
            out_b = engine.ingest_pdf(str(pdf_b))

            self.assertEqual(out_a["status"], "indexed")
            self.assertEqual(out_b["status"], "indexed")
            self.assertEqual(out_a["source"], "report.pdf")
            self.assertEqual(out_b["source"], "report (2).pdf")
            self.assertNotEqual(out_a["source_id"], out_b["source_id"])
            self.assertEqual(engine.indexed_files, ["report.pdf", "report (2).pdf"])

            res = engine.query("coolant pressure")
            sources = {c["source"] for c in res["citations"]}
            source_ids = {c.get("source_id") for c in res["citations"]}
            self.assertIn("report (2).pdf", sources)
            self.assertIn(out_b["source_id"], source_ids)

    def test_persists_hashes_across_reopen_clears_on_reset_and_reads_legacy_index(self):
        with TemporaryDirectory() as tmp:
            storage = Path(tmp) / "store"
            pdf_one = write_text_pdf(Path(tmp) / "policy.pdf", "Remote work equipment reimbursement policy.")
            pdf_copy = Path(tmp) / "policy-copy.pdf"
            pdf_copy.write_bytes(pdf_one.read_bytes())

            engine = HybridRAGEngine(embedding_provider="local-fallback", storage_path=str(storage))
            first = engine.ingest_pdf(str(pdf_one))
            self.assertEqual(first["status"], "indexed")
            engine.close()

            reopened = HybridRAGEngine(embedding_provider="local-fallback", storage_path=str(storage))
            dup = reopened.ingest_pdf(str(pdf_copy))
            self.assertEqual(dup["status"], "skipped")
            self.assertEqual(dup["duplicate_of"], "policy.pdf")

            reopened.reset_index()
            after_reset = reopened.ingest_pdf(str(pdf_copy))
            self.assertEqual(after_reset["status"], "indexed")
            self.assertEqual(after_reset["source"], "policy-copy.pdf")
            reopened.close()

            state_file = storage / "corpus_state.json"
            legacy = json.loads(state_file.read_text(encoding="utf-8"))
            legacy.pop("indexed_hashes", None)
            legacy.pop("source_records", None)
            state_file.write_text(json.dumps(legacy), encoding="utf-8")

            legacy_engine = HybridRAGEngine(embedding_provider="local-fallback", storage_path=str(storage))
            self.assertEqual(legacy_engine.indexed_files, ["policy-copy.pdf"])
            self.assertEqual(legacy_engine.indexed_hashes, {})
            legacy_engine.close()

    def test_indexes_image_with_local_ocr_and_cites_by_filename_without_fake_page(self):
        with TemporaryDirectory() as tmp:
            png_path = Path(tmp) / "invoice_scan.png"
            png_path.write_bytes(b"\x89PNG\r\n\x1a\nfake-png-payload")

            ocr_calls = []

            def fake_local_ocr(path: str) -> str:
                ocr_calls.append(path)
                return "Invoice #8841\nTotal payable: $1,250.00 due October 15."

            engine = HybridRAGEngine(
                embedding_provider="local-fallback",
                chat_provider="local-fallback",
                ocr_fn=fake_local_ocr,
            )
            events = []
            out = engine.ingest_image(str(png_path), callback=events.append)

            self.assertEqual(out["status"], "indexed")
            self.assertEqual(out["source"], "invoice_scan.png")
            self.assertEqual(out["source_type"], "image")
            self.assertEqual(len(ocr_calls), 1)
            self.assertIn("OCR_DONE", [ev["step"] for ev in events])

            # Duplicate image bytes under another name must be skipped
            dup_jpg = Path(tmp) / "invoice_copy.jpg"
            dup_jpg.write_bytes(png_path.read_bytes())
            dup_out = engine.ingest_image(str(dup_jpg))
            self.assertEqual(dup_out["status"], "skipped")
            self.assertEqual(dup_out["duplicate_of"], "invoice_scan.png")

            res = engine.query("What is the total payable on invoice 8841?")
            self.assertIn("[invoice_scan.png]:", res["answer"])
            self.assertNotIn("Page 1", res["answer"])
            self.assertEqual(len(res["citations"]), 1)
            self.assertEqual(res["citations"][0]["source"], "invoice_scan.png")
            self.assertEqual(res["citations"][0]["source_type"], "image")
            self.assertNotIn("page", res["citations"][0])

    def test_rejects_image_when_local_ocr_disabled_and_clears_citations_when_unverified(self):
        with TemporaryDirectory() as tmp:
            jpg_path = Path(tmp) / "whiteboard.jpg"
            jpg_path.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg-payload")

            engine = HybridRAGEngine(
                embedding_provider="local-fallback",
                chat_provider="local-fallback",
                local_ocr_enabled=False,
                ocr_fn=lambda _p: "Sprint roadmap notes",
            )
            with self.assertRaisesRegex(PDFIndexError, "Local OCR is turned off"):
                engine.ingest_image(str(jpg_path))

            enabled_out = engine.ingest_image(str(jpg_path), enable_ocr=True)
            self.assertEqual(enabled_out["status"], "indexed")

            # Simulate an LLM confirming the retrieved context cannot verify the question
            engine.chat_provider = "custom"
            engine.llm_model = "mock-llm"
            engine.llm = SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=Mock(
                            return_value=SimpleNamespace(
                                choices=[
                                    SimpleNamespace(
                                        message=SimpleNamespace(
                                            content="I can’t verify that from the sources I found."
                                        )
                                    )
                                ],
                                usage=SimpleNamespace(completion_tokens=10, total_tokens=40),
                            )
                        )
                    )
                )
            )
            unverified = engine.query("What is the CEO's home address?")
            self.assertEqual(unverified["status"], "no_evidence")
            self.assertEqual(unverified["citations"], [])
            self.assertIn("I can’t verify that from the sources I found", unverified["answer"])
