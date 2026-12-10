"""Unified AI provider registry, live local discovery, and automatic failover chain."""
from dataclasses import dataclass
import hashlib
import json
import math
import os
import re
from typing import Dict, List, Optional, Tuple
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from openai import OpenAI

SUPPORTED_PROVIDERS = ("ollama", "openai", "lmstudio", "openrouter", "custom", "local-fallback")

DEFAULT_MODELS: Dict[str, Dict[str, List[str]]] = {
    "ollama": {
        "chat": ["llama3.2", "qwen3:8b", "gemma3:12b", "llama3.1", "mistral"],
        "embedding": ["nomic-embed-text", "mxbai-embed-large", "bge-m3", "all-minilm"],
    },
    "openai": {
        "chat": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
        "embedding": ["text-embedding-3-small", "text-embedding-3-large"],
    },
    "lmstudio": {
        "chat": ["local-model"],
        "embedding": ["text-embedding-nomic-embed-text-v1.5"],
    },
    "openrouter": {
        "chat": ["openai/gpt-4o-mini", "anthropic/claude-3.5-sonnet", "google/gemini-2.5-flash"],
        "embedding": ["openai/text-embedding-3-small"],
    },
    "custom": {
        "chat": [],
        "embedding": [],
    },
    "local-fallback": {
        "chat": ["extractive-grounded-v1"],
        "embedding": ["deterministic-hash-384d"],
    },
}

EMBEDDING_HINTS = ("embed", "bge", "minilm", "e5-", "gte-", "arctic-embed")


@dataclass(frozen=True)
class ProviderEndpoint:
    provider: str
    model: str
    base_url: Optional[str]
    api_key: str
    is_local: bool


def normalize_base_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Base URL must be a valid http:// or https:// endpoint.")
    return cleaned


def is_embedding_model_name(name: str) -> bool:
    lowered = name.lower()
    return any(hint in lowered for hint in EMBEDDING_HINTS)


def local_hash_embed(texts: List[str], dim: int = 384) -> List[List[float]]:
    """Zero-dependency offline fallback embedder using signed feature hashing."""
    vectors: List[List[float]] = []
    for text in texts:
        vec = [0.0] * dim
        tokens = re.findall(r"[a-z0-9]{2,}", text.lower())
        if not tokens:
            vec[0] = 1.0
            vectors.append(vec)
            continue
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


class ProviderRegistry:
    """Resolves credentials, endpoints, live local catalogs, and backup candidates."""

    def __init__(self, env: Optional[Dict[str, str]] = None):
        source = os.environ if env is None else env
        self.openai_api_key = (source.get("OPENAI_API_KEY") or "").strip()
        self.openrouter_api_key = (source.get("OPENROUTER_API_KEY") or "").strip()
        self.ollama_api_key = (source.get("OLLAMA_API_KEY") or "").strip()
        self.ollama_base_url = (source.get("OLLAMA_BASE_URL") or "http://localhost:11434/v1").strip().rstrip("/")
        self.lmstudio_base_url = (source.get("LMSTUDIO_BASE_URL") or "http://localhost:1234/v1").strip().rstrip("/")

    def resolve(
        self,
        provider: str,
        model: str,
        custom_base_url: Optional[str] = None,
        custom_api_key: Optional[str] = None,
    ) -> ProviderEndpoint:
        kind = provider.strip().lower()
        clean_model = model.strip()
        if kind not in SUPPORTED_PROVIDERS:
            raise ValueError(f"Unsupported provider '{provider}'. Choose from: {', '.join(SUPPORTED_PROVIDERS)}.")
        if not clean_model or len(clean_model) > 160:
            raise ValueError("Enter a valid model name between 1 and 160 characters.")

        if kind == "local-fallback":
            return ProviderEndpoint(kind, clean_model, None, "offline", is_local=True)

        if kind == "openai":
            key = (custom_api_key or self.openai_api_key).strip()
            if not key:
                raise ValueError("OPENAI_API_KEY is not configured.")
            return ProviderEndpoint(kind, clean_model, None, key, is_local=False)

        if kind == "openrouter":
            key = (custom_api_key or self.openrouter_api_key).strip()
            if not key:
                raise ValueError("OPENROUTER_API_KEY is not configured.")
            return ProviderEndpoint(kind, clean_model, "https://openrouter.ai/api/v1", key, is_local=False)

        if kind == "ollama":
            base = normalize_base_url(custom_base_url) if custom_base_url else self.ollama_base_url
            is_cloud = "ollama.com" in base
            key = (custom_api_key or self.ollama_api_key or "ollama").strip()
            return ProviderEndpoint(kind, clean_model, base, key, is_local=not is_cloud)

        if kind == "lmstudio":
            base = normalize_base_url(custom_base_url) if custom_base_url else self.lmstudio_base_url
            return ProviderEndpoint(kind, clean_model, base, "lm-studio", is_local=True)

        if not custom_base_url:
            raise ValueError("A custom provider requires a valid base_url.")
        base = normalize_base_url(custom_base_url)
        key = (custom_api_key or "local-key").strip()
        return ProviderEndpoint(kind, clean_model, base, key, is_local=True)

    def create_client(self, endpoint: ProviderEndpoint, timeout: float = 120.0) -> Optional[OpenAI]:
        if endpoint.provider == "local-fallback":
            return None
        kwargs = {
            "api_key": endpoint.api_key,
            "timeout": timeout,
            "max_retries": 1,
        }
        if endpoint.base_url:
            kwargs["base_url"] = endpoint.base_url
        return OpenAI(**kwargs)

    @staticmethod
    def _probe_openai_models(base_url: str, timeout: float = 1.2) -> Optional[List[str]]:
        url = f"{base_url.rstrip('/')}/models"
        req = Request(url, headers={"Accept": "application/json"})
        try:
            with urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (OSError, URLError, ValueError):
            return None
        items = payload.get("data")
        if not isinstance(items, list):
            return []
        names = [item["id"] for item in items if isinstance(item, dict) and isinstance(item.get("id"), str)]
        return sorted(dict.fromkeys(names))

    def build_failover_chain(self, mode: str, primary_provider: str, primary_model: str) -> List[Tuple[str, str]]:
        """Builds ordered [(provider, model), ...] candidates so if one fails, the engine swaps to the next."""
        chain: List[Tuple[str, str]] = [(primary_provider, primary_model)]
        catalog = self.discover_catalog().get("providers", {})

        # 1. Any live installed Ollama models first
        ollama = catalog.get("ollama", {})
        if ollama.get("available"):
            key = "embedding_models" if mode == "embedding" else "chat_models"
            for m in ollama.get(key, []):
                if ( "ollama", m ) not in chain:
                    chain.append(("ollama", m))

        # 2. Live LM Studio if running
        lms = catalog.get("lmstudio", {})
        if lms.get("available"):
            key = "embedding_models" if mode == "embedding" else "chat_models"
            for m in lms.get(key, []):
                if ("lmstudio", m) not in chain:
                    chain.append(("lmstudio", m))

        # 3. Cloud providers if API keys are configured
        if self.openai_api_key:
            default_m = "text-embedding-3-small" if mode == "embedding" else "gpt-4o-mini"
            if ("openai", default_m) not in chain:
                chain.append(("openai", default_m))

        if self.openrouter_api_key:
            default_m = "openai/text-embedding-3-small" if mode == "embedding" else "openai/gpt-4o-mini"
            if ("openrouter", default_m) not in chain:
                chain.append(("openrouter", default_m))

        # 4. Guaranteed offline fallback
        fb = ("local-fallback", "deterministic-hash-384d" if mode == "embedding" else "extractive-grounded-v1")
        if fb not in chain:
            chain.append(fb)
        return chain

    def discover_catalog(self) -> Dict:
        ollama_live = self._probe_openai_models(self.ollama_base_url)
        lmstudio_live = self._probe_openai_models(self.lmstudio_base_url)

        ollama_chat = [m for m in (ollama_live or []) if not is_embedding_model_name(m)]
        ollama_embed = [m for m in (ollama_live or []) if is_embedding_model_name(m)]

        return {
            "providers": {
                "ollama": {
                    "label": "Ollama (Local)",
                    "available": ollama_live is not None,
                    "base_url": self.ollama_base_url,
                    "installed_models": ollama_live or [],
                    "chat_models": ollama_chat or DEFAULT_MODELS["ollama"]["chat"],
                    "embedding_models": ollama_embed or DEFAULT_MODELS["ollama"]["embedding"],
                },
                "openai": {
                    "label": "OpenAI (Cloud)",
                    "available": bool(self.openai_api_key),
                    "chat_models": DEFAULT_MODELS["openai"]["chat"],
                    "embedding_models": DEFAULT_MODELS["openai"]["embedding"],
                },
                "lmstudio": {
                    "label": "LM Studio (Local)",
                    "available": lmstudio_live is not None,
                    "base_url": self.lmstudio_base_url,
                    "installed_models": lmstudio_live or [],
                    "chat_models": lmstudio_live or DEFAULT_MODELS["lmstudio"]["chat"],
                    "embedding_models": [
                        m for m in (lmstudio_live or []) if is_embedding_model_name(m)
                    ] or DEFAULT_MODELS["lmstudio"]["embedding"],
                },
                "openrouter": {
                    "label": "OpenRouter (Cloud)",
                    "available": bool(self.openrouter_api_key),
                    "chat_models": DEFAULT_MODELS["openrouter"]["chat"],
                    "embedding_models": DEFAULT_MODELS["openrouter"]["embedding"],
                },
                "custom": {
                    "label": "Custom OpenAI-Compatible",
                    "available": True,
                    "chat_models": [],
                    "embedding_models": [],
                },
                "local-fallback": {
                    "label": "Offline Built-in Fallback",
                    "available": True,
                    "chat_models": DEFAULT_MODELS["local-fallback"]["chat"],
                    "embedding_models": DEFAULT_MODELS["local-fallback"]["embedding"],
                },
            }
        }
