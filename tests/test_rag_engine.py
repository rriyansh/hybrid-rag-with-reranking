from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from backend.core.rag_engine import HybridRAGEngine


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
        self.assertIn("No matching passages", result["answer"])
        self.assertEqual([event["step"] for event in events], ["HYBRID_RETRIEVAL", "COMPLETED"])
        self.assertEqual(events[-1]["data"]["mode"], "no_evidence")
        engine.reranker.rerank.assert_not_called()
        engine.llm.chat.completions.create.assert_not_called()
