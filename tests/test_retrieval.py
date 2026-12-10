from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from backend.core.rag_engine import HybridRAGEngine, VECTOR_DIMENSION
from backend.core.retrieval import build_keyword_index, keyword_hits, tokenize


class RetrievalTest(TestCase):
    def test_one_pdf_can_match_common_terms_across_punctuation(self):
        index = build_keyword_index(["Café hours: nine.", "Hours are listed in another file.", "Arrival schedule"])
        hits = keyword_hits(index, "CAFÉ-hours?", 5)
        self.assertEqual(hits, [0, 1])
        self.assertEqual(keyword_hits(index, "notfound", 5), [])
        self.assertEqual(keyword_hits(build_keyword_index(["..."]), "test", 5), [])
        self.assertEqual(keyword_hits(build_keyword_index(["Hours: nine!"]), "hours?", 5), [0])

    def test_tokenization_preserves_hindi_vowels_and_normalizes_accents(self):
        self.assertEqual(tokenize("हिंदी, Café!"), ["हिंदी", "café"])
        index = build_keyword_index(["हिंदी में उत्तर", "दूसरा विषय"])
        self.assertEqual(keyword_hits(index, "हिंदी?", 1), [0])

    def test_embedding_indices_preserve_passage_order(self):
        engine = HybridRAGEngine.__new__(HybridRAGEngine)
        engine.embedding_model = "test"
        first = [1.0] * VECTOR_DIMENSION
        second = [2.0] * VECTOR_DIMENSION
        create = Mock(return_value=SimpleNamespace(data=[
            SimpleNamespace(index=1, embedding=second),
            SimpleNamespace(index=0, embedding=first),
        ]))
        engine.llm = SimpleNamespace(embeddings=SimpleNamespace(create=create))
        self.assertEqual(engine._get_embeddings(["a", "b"]), [first, second])
        create.return_value.data[0].index = 0
        with self.assertRaisesRegex(RuntimeError, "indices"):
            engine._get_embeddings(["a", "b"])
        create.return_value.data[0].index = 1
        create.return_value.data[0].embedding = [0.0]
        with self.assertRaisesRegex(RuntimeError, "dimension"):
            engine._get_embeddings(["a", "b"])

    def test_embedding_batch_rejects_missing_extra_and_non_finite_vectors(self):
        engine = HybridRAGEngine.__new__(HybridRAGEngine)
        create = Mock()
        engine.embed_client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
        first = SimpleNamespace(index=0, embedding=[1.0, 2.0])
        second = SimpleNamespace(index=1, embedding=[3.0, 4.0])
        for rows in ([first], [first, second, SimpleNamespace(index=2, embedding=[5.0, 6.0])]):
            with self.subTest(rows=rows):
                create.return_value = SimpleNamespace(data=rows)
                with self.assertRaisesRegex(RuntimeError, "indices"):
                    engine._get_embeddings(["a", "b"])
        create.return_value = SimpleNamespace(data=[first, second])
        second.embedding = [3.0, float("nan")]
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            engine._get_embeddings(["a", "b"])
        self.assertIsNone(getattr(engine, "vector_dimension", None))

    def test_first_batch_can_fail_over_but_later_batches_keep_the_same_model(self):
        engine = HybridRAGEngine.__new__(HybridRAGEngine)
        engine.registry = Mock()
        engine.embedding_provider = "ollama"
        engine.embedding_model = "primary"
        broken = Mock()
        broken.embeddings.create.return_value = SimpleNamespace(data=[])
        engine.embed_client = broken
        fallback = Mock()
        fallback.embeddings.create.return_value = SimpleNamespace(
            data=[SimpleNamespace(index=0, embedding=[0.1, 0.2])]
        )
        engine._safe_build_client = Mock(return_value=fallback)
        engine.registry.build_failover_chain.return_value = [("ollama", "primary"), ("lmstudio", "fallback")]

        result = engine._embed_with_failover(["first"])
        self.assertEqual(result, ([[0.1, 0.2]], "lmstudio", "fallback", True))
        self.assertIs(engine.embed_client, fallback)
        self.assertEqual(engine.vector_dimension, 2)
        self.assertEqual(engine._embed_with_failover(["second"])[1:], ("lmstudio", "fallback", False))
        fallback.embeddings.create.side_effect = RuntimeError("embedding provider unavailable")
        with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
            engine._embed_with_failover(["later"])
        engine.registry.build_failover_chain.assert_called_once()
        engine._safe_build_client.assert_called_once_with("lmstudio", "fallback")
