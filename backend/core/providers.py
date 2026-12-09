import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional
from urllib.error import URLError
from urllib.request import Request, urlopen

from openai import OpenAI

EMBEDDING_HINTS = ("embed", "bge", "e5-", "minilm", "snowflake-arctic-embed")


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    label: str
    base_url: str
    api_key: str
    default_llm: str
    default_embed: str
    is_local: bool


class ProviderRegistry:
    def __init__(self):
        self.ollama_host = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        self.openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()
        self.openai_base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.custom_base = (os.getenv("CUSTOM_BASE_URL") or "").strip().rstrip("/")
        self.custom_key = (os.getenv("CUSTOM_API_KEY") or "local-key").strip()

        self.configs: Dict[str, ProviderConfig] = {
            "ollama": ProviderConfig(
                name="ollama",
                label="Ollama (Local)",
                base_url=f"{self.ollama_host}/v1",
                api_key="ollama",
                default_llm=os.getenv("DEFAULT_LLM_MODEL", "qwen3:8b")
                if os.getenv("DEFAULT_LLM_PROVIDER", "ollama") == "ollama"
                else "qwen3:8b",
                default_embed=os.getenv("DEFAULT_EMBED_MODEL", "nomic-embed-text")
                if os.getenv("DEFAULT_EMBED_PROVIDER", "ollama") == "ollama"
                else "nomic-embed-text",
                is_local=True,
            ),
            "openai": ProviderConfig(
                name="openai",
                label="OpenAI (Cloud)",
                base_url=self.openai_base,
                api_key=self.openai_key,
                default_llm=os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini"),
                default_embed=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"),
                is_local=False,
            ),
        }

        if self.custom_base:
            self.configs["custom"] = ProviderConfig(
                name="custom",
                label="Custom OpenAI-Compatible",
                base_url=self.custom_base,
                api_key=self.custom_key,
                default_llm=os.getenv("CUSTOM_LLM_MODEL", "local-model"),
                default_embed=os.getenv("CUSTOM_EMBED_MODEL", "text-embedding-nomic-embed-text-v1.5"),
                is_local=True,
            )

        self._clients: Dict[str, OpenAI] = {}

    def validate_provider(self, provider: str) -> ProviderConfig:
        key = (provider or "").strip().lower()
        if key not in self.configs:
            raise ValueError(f"Unsupported provider '{provider}'. Choose from: {', '.join(self.configs)}.")
        cfg = self.configs[key]
        if cfg.name == "openai" and not cfg.api_key:
            raise ValueError("OPENAI_API_KEY is not configured. Add it to .env or switch to Ollama.")
        return cfg

    def get_client(self, provider: str) -> OpenAI:
        cfg = self.validate_provider(provider)
        if cfg.name not in self._clients:
            # Local models can take longer on first cold load into RAM/VRAM
            timeout = 120.0 if cfg.is_local else 45.0
            self._clients[cfg.name] = OpenAI(
                base_url=cfg.base_url,
                api_key=cfg.api_key or "not-needed",
                timeout=timeout,
                max_retries=1,
            )
        return self._clients[cfg.name]

    def discover_ollama(self) -> Dict:
        url = f"{self.ollama_host}/api/tags"
        req = Request(url, headers={"Accept": "application/json"})
        try:
            with urlopen(req, timeout=1.5) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (URLError, TimeoutError, OSError, ValueError):
            return {
                "available": False,
                "host": self.ollama_host,
                "chat_models": [],
                "embed_models": [],
                "all_models": [],
            }

        raw_models = payload.get("models") or []
        all_names: List[str] = []
        chat_models: List[str] = []
        embed_models: List[str] = []

        for entry in raw_models:
            name = entry.get("name") or entry.get("model")
            if not isinstance(name, str) or not name.strip():
                continue
            clean_name = name.strip()
            all_names.append(clean_name)
            lowered = clean_name.lower()
            if any(hint in lowered for hint in EMBEDDING_HINTS):
                embed_models.append(clean_name)
            else:
                chat_models.append(clean_name)

        return {
            "available": True,
            "host": self.ollama_host,
            "chat_models": chat_models or all_names,
            "embed_models": embed_models or all_names,
            "all_models": all_names,
        }

    def catalog(self) -> Dict:
        ollama_info = self.discover_ollama()
        openai_ready = bool(self.openai_key)

        providers = {
            "ollama": {
                "label": "Ollama (Local)",
                "available": ollama_info["available"],
                "host": ollama_info["host"],
                "chat_models": ollama_info["chat_models"]
                if ollama_info["available"]
                else ["qwen3:8b", "llama3.3:8b", "gemma4", "mistral"],
                "embed_models": ollama_info["embed_models"]
                if ollama_info["available"]
                else ["nomic-embed-text", "mxbai-embed-large", "all-minilm"],
            },
            "openai": {
                "label": "OpenAI (Cloud)",
                "available": openai_ready,
                "chat_models": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1"],
                "embed_models": ["text-embedding-3-small", "text-embedding-3-large"],
            },
        }

        if "custom" in self.configs:
            cfg = self.configs["custom"]
            providers["custom"] = {
                "label": cfg.label,
                "available": True,
                "host": cfg.base_url,
                "chat_models": [cfg.default_llm],
                "embed_models": [cfg.default_embed],
            }

        return providers
