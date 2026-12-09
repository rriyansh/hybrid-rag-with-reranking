from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from backend.core.providers import ProviderRegistry
from backend.core.rag_engine import HybridRAGEngine, PDFIndexError


class MultiProviderTest(TestCase):
    def test_resolves_local_ollama_without_cloud_keys(self):
        registry = ProviderRegistry(env={})
        chat_ep = registry.resolve("ollama", "llama3.2")
        self.assertEqual(chat_ep.base_url, "http://localhost:11434/v1")
        self.assertEqual(chat_ep.api_key, "ollama")
        self.assertTrue(chat_ep.is_local)

        with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
            registry.resolve("openai", "gpt-4o-mini")

    def test_dynamic_vector_dimension_for_local_embeddings_and_disk_persistence(self):
        with TemporaryDirectory() as tmp:
            registry = ProviderRegistry(env={})
            engine = HybridRAGEngine(
                registry=registry,
                chat_provider="ollama",
                llm_model="llama3.2",
                embedding_provider="ollama",
                embedding_model="nomic-embed-text",
                storage_path=tmp,
            )
            vec_768 = [0.05] * 768
            engine.embed_client = SimpleNamespace(
                embeddings=SimpleNamespace(
                    create=Mock(return_value=SimpleNamespace(data=[SimpleNamespace(index=0, embedding=vec_768)]))
                )
            )
            result = engine._get_embeddings(["Local embedding test"])
            self.assertEqual(len(result[0]), 768)
            self.assertEqual(engine.vector_dimension, 768)

            engine.chunks_store = [{"id": 0, "text": "hello", "page": 1, "source": "a.pdf", "tokens": 1}]
            engine.indexed_files = ["a.pdf"]
            engine._save_state()

            cfg = engine.configure_models(chat_provider="ollama", llm_model="qwen3:8b")
            self.assertEqual(cfg["llm_model"], "qwen3:8b")

            with self.assertRaisesRegex(PDFIndexError, "Reset the index"):
                engine.configure_models(embedding_provider="ollama", embedding_model="mxbai-embed-large")

            reloaded = HybridRAGEngine(
                registry=registry,
                chat_provider="ollama",
                llm_model="llama3.2",
                embedding_provider="ollama",
                embedding_model="nomic-embed-text",
                storage_path=tmp,
            )
            self.assertEqual(reloaded.indexed_files, ["a.pdf"])
            self.assertEqual(reloaded.vector_dimension, 768)
            self.assertEqual(reloaded.llm_model, "qwen3:8b")

    @patch.object(
        ProviderRegistry,
        "_probe_openai_models",
        side_effect=[["llama3.2:latest", "nomic-embed-text:latest"], None],
    )
    def test_discovers_installed_ollama_models(self, _probe):
        registry = ProviderRegistry(env={})
        catalog = registry.discover_catalog()
        ollama = catalog["providers"]["ollama"]
        self.assertTrue(ollama["available"])
        self.assertIn("llama3.2:latest", ollama["chat_models"])
        self.assertIn("nomic-embed-text:latest", ollama["embedding_models"])
        self.assertFalse(catalog["providers"]["lmstudio"]["available"])
