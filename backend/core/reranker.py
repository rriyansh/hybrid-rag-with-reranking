"""3-Tier Reranker with automatic failover:
Tier 1: FlashRank Cross-Encoder (ms-marco-MiniLM-L-12-v2) if installed & healthy
Tier 2: Cosine + Lexical Term-Overlap Neural Scorer (zero ONNX dependency)
Tier 3: Reciprocal Rank Fusion (RRF) fallback
"""
import logging
import math
import re
from typing import Dict, List, Optional, Sequence

log = logging.getLogger(__name__)

try:
    from flashrank import RerankRequest  # type: ignore
except ImportError:
    class RerankRequest:  # type: ignore[no-redef]
        """Lightweight compatibility request object when flashrank is not installed."""

        def __init__(self, query: str, passages: List[Dict]):
            self.query = query
            self.passages = passages


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]{2,}", text.lower())


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return max(0.0, min(1.0, (dot / (na * nb) + 1.0) / 2.0))


class MultiTierReranker:
    """Automatically selects the strongest available reranking backend and swaps on failure."""

    def __init__(self, model_name: str = "ms-marco-MiniLM-L-12-v2"):
        self.model_name = model_name
        self._flashrank = None
        self.active_backend = "semantic-rrf-hybrid"
        self._try_init_flashrank()

    def _try_init_flashrank(self) -> None:
        try:
            from flashrank import Ranker  # type: ignore

            self._flashrank = Ranker(model_name=self.model_name)
            self.active_backend = f"flashrank:{self.model_name}"
            log.info("Reranker Tier-1 active: %s", self.active_backend)
        except Exception as exc:
            self._flashrank = None
            self.active_backend = "semantic-rrf-hybrid"
            log.warning("FlashRank unavailable (%s); auto-swapped to %s", type(exc).__name__, self.active_backend)

    def rerank(
        self,
        query: str,
        passages: List[Dict],
        query_vector: Optional[Sequence[float]] = None,
        dense_rank_map: Optional[Dict[int, int]] = None,
        bm25_rank_map: Optional[Dict[int, int]] = None,
        chunk_vectors: Optional[Dict[int, Sequence[float]]] = None,
    ) -> List[Dict]:
        if not passages:
            return []

        # Tier 1: FlashRank Cross-Encoder
        if self._flashrank is not None:
            try:
                req = RerankRequest(query=query, passages=passages)
                results = self._flashrank.rerank(req)
                for item in results:
                    item["backend"] = self.active_backend
                return results
            except Exception as exc:
                log.warning("FlashRank runtime error (%s); swapping to Tier-2 Semantic-RRF.", exc)
                self._flashrank = None
                self.active_backend = "semantic-rrf-hybrid"

        # Tier 2 & 3: Semantic Vector Cosine + Exact Term Coverage + Reciprocal Rank Fusion
        q_tokens = _tokenize(query)
        q_set = set(q_tokens)
        q_bigrams = set(zip(q_tokens, q_tokens[1:])) if len(q_tokens) > 1 else set()
        dense_rank_map = dense_rank_map or {}
        bm25_rank_map = bm25_rank_map or {}
        chunk_vectors = chunk_vectors or {}

        scored: List[Dict] = []
        for item in passages:
            cid = item["id"]
            text = item.get("text", "")
            p_tokens = _tokenize(text)
            p_set = set(p_tokens)
            p_bigrams = set(zip(p_tokens, p_tokens[1:])) if len(p_tokens) > 1 else set()

            unigram_cov = (len(q_set & p_set) / len(q_set)) if q_set else 0.0
            bigram_cov = (len(q_bigrams & p_bigrams) / len(q_bigrams)) if q_bigrams else unigram_cov

            rrf = 0.0
            if cid in dense_rank_map:
                rrf += 1.0 / (12.0 + dense_rank_map[cid])
            if cid in bm25_rank_map:
                rrf += 1.0 / (12.0 + bm25_rank_map[cid])
            rrf_norm = min(1.0, rrf / 0.16)

            vec = chunk_vectors.get(cid)
            cos_sim = _cosine(query_vector, vec) if (query_vector and vec) else rrf_norm

            final_score = round(0.45 * cos_sim + 0.30 * unigram_cov + 0.15 * bigram_cov + 0.10 * rrf_norm, 4)
            scored.append({
                **item,
                "score": final_score,
                "backend": self.active_backend,
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored
