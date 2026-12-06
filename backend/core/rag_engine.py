import os
import time
import tiktoken
from typing import List, Dict, Callable, Optional
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from rank_bm25 import BM25Okapi
from flashrank import Ranker, RerankRequest
from openai import OpenAI

class HybridRAGEngine:
    def __init__(self, api_key: str):
        self.llm = OpenAI(api_key=api_key)
        self.embedding_model = "text-embedding-3-small"
        self.reranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
        self.qdrant = QdrantClient(":memory:")
        self.collection_name = "enterprise_docs"
        self.qdrant.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
        )
        self.chunks_store: List[Dict] = []
        self.bm25 = None
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def _emit(self, callback: Optional[Callable], step: str, data: dict):
        if callback:
            callback({"step": step, "timestamp": round(time.time(), 2), "data": data})

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        response = self.llm.embeddings.create(
            input=texts,
            model=self.embedding_model
        )
        return [item.embedding for item in response.data]

    def ingest_pdf(self, file_path: str, callback: Optional[Callable] = None):
        reader = PdfReader(file_path)
        filename = os.path.basename(file_path)
        new_chunks = []

        self._emit(callback, "INGESTION_START", {
            "file": filename,
            "total_pages": len(reader.pages)
        })

        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            words = text.split()
            chunk_size = 150
            overlap = 30

            for i in range(0, len(words), chunk_size - overlap):
                chunk_text = " ".join(words[i:i + chunk_size])
                if not chunk_text.strip():
                    continue
                chunk_data = {
                    "id": len(self.chunks_store) + len(new_chunks),
                    "text": chunk_text,
                    "page": page_num,
                    "source": filename,
                    "tokens": self.count_tokens(chunk_text)
                }
                new_chunks.append(chunk_data)
                self._emit(callback, "CHUNKING", {
                    "chunk_id": chunk_data["id"],
                    "page": page_num,
                    "tokens": chunk_data["tokens"],
                    "preview": chunk_text[:75] + "..."
                })

        if not new_chunks:
            self._emit(callback, "ERROR", {"message": "PDF se text extract nahi ho paya (scanned image PDF ho sakti hai)."})
            return

        vectors = self._get_embeddings([c["text"] for c in new_chunks])
        points = [
            PointStruct(id=c["id"], vector=vec, payload=c)
            for c, vec in zip(new_chunks, vectors)
        ]
        self.qdrant.upsert(collection_name=self.collection_name, points=points)
        self._emit(callback, "EMBEDDING_DONE", {
            "chunks_embedded": len(new_chunks),
            "model": self.embedding_model,
            "vector_dim": 1536,
            "sample_vector": [round(x, 4) for x in vectors[0][:6]]
        })

        self.chunks_store.extend(new_chunks)
        tokenized_corpus = [c["text"].lower().split() for c in self.chunks_store]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self._emit(callback, "INDEXING_COMPLETE", {
            "total_indexed_chunks": len(self.chunks_store),
            "file": filename
        })

    def query(self, user_query: str, chat_history: str = "", callback: Optional[Callable] = None) -> Dict:
        greetings = {"hi", "hello", "hey", "hii", "helo", "namaste"}
        if user_query.strip().lower().rstrip("!?.") in greetings:
            msg = "Hello! Main Hybrid-Search RAG Assistant hoon. Pehle left side se apni PDF file upload karke index karein, phir uske baare mein koi bhi sawaal poochein."
            if self.chunks_store:
                msg = f"Hello! Aapki PDF ({len(self.chunks_store)} chunks) indexed aur ready hai. Document se जुड़ा apna sawaal poochein!"
            self._emit(callback, "COMPLETED", {"mode": "greeting", "total_tokens": 0})
            return {"answer": msg, "citations": [], "tokens": {"prompt": 0, "completion": 0, "total": 0}}

        if not self.chunks_store:
            self._emit(callback, "ERROR", {"message": "Abhi tak koi PDF index nahi hui hai."})
            return {
                "answer": "Abhi tak koi document upload/index nahi hua hai. Pehle PDF select karke 'Index PDF' button dabayein.",
                "citations": []
            }

        standalone_query = user_query
        if chat_history:
            self._emit(callback, "MEMORY_CONTEXT", {"history_used": True})
            rewrite_resp = self.llm.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "Rewrite the user query to be standalone using chat history. Return only the rewritten query."},
                    {"role": "user", "content": f"History:\n{chat_history}\n\nQuery: {user_query}"}
                ]
            )
            standalone_query = rewrite_resp.choices[0].message.content.strip()
            self._emit(callback, "QUERY_REWRITTEN", {
                "original": user_query,
                "standalone": standalone_query
            })

        query_vec = self._get_embeddings([standalone_query])[0]
        dense_response = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            limit=5
        )
        dense_results = {hit.payload["id"]: hit.payload for hit in dense_response.points}

        bm25_scores = self.bm25.get_scores(standalone_query.lower().split())
        top_bm25_idx = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:5]
        sparse_results = {
            self.chunks_store[i]["id"]: self.chunks_store[i]
            for i in top_bm25_idx if bm25_scores[i] > 0
        }

        combined = {**dense_results, **sparse_results}
        candidates = list(combined.values())
        self._emit(callback, "HYBRID_RETRIEVAL", {
            "dense_count": len(dense_results),
            "bm25_count": len(sparse_results),
            "unique_merged": len(candidates)
        })

        passages = [{"id": c["id"], "text": c["text"], "meta": c} for c in candidates]
        rerank_req = RerankRequest(query=standalone_query, passages=passages)
        reranked = self.reranker.rerank(rerank_req)[:3]

        top_chunks = [item["meta"] for item in reranked]
        self._emit(callback, "RERANKING_DONE", {
            "top_chunks": [
                {
                    "id": item["meta"]["id"],
                    "page": item["meta"]["page"],
                    "score": round(float(item["score"]), 4)
                }
                for item in reranked
            ]
        })

        context_text = "\n\n".join([f"[Page {c['page']} - {c['source']}]: {c['text']}" for c in top_chunks])
        system_prompt = (
            "Answer strictly using the provided context. Cite page numbers like [Page X]. "
            "If the answer is not in the context, say you do not have enough information."
        )
        user_prompt = f"Chat History:\n{chat_history}\n\nContext:\n{context_text}\n\nQuestion: {user_query}"

        prompt_tokens = self.count_tokens(system_prompt + user_prompt)
        self._emit(callback, "LLM_GENERATING", {
            "prompt_tokens": prompt_tokens,
            "model": "gpt-4o-mini"
        })

        response = self.llm.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
        )

        answer = response.choices[0].message.content
        completion_tokens = response.usage.completion_tokens
        total_tokens = response.usage.total_tokens

        self._emit(callback, "COMPLETED", {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens
        })

        return {
            "answer
