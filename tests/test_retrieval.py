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
