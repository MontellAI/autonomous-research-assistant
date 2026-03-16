import os
import numpy as np
from typing import Dict, List, Optional


class VectorStore:
    """
    FAISS-backed vector store for semantic retrieval.
    Builds index on-the-fly from ingested documents each session.
    Swap to Pinecone for persistent production storage.
    """

    def __init__(self):
        self._index = None
        self._documents = []
        self._embeddings_cache = {}

    def add_documents(self, documents: List[Dict]):
        if not documents:
            return
        texts = [d.get("content", "")[:500] for d in documents]
        embeddings = self._embed_batch(texts)
        if embeddings is None:
            self._documents = documents
            return
        try:
            import faiss
            dim = len(embeddings[0])
            if self._index is None:
                self._index = faiss.IndexFlatIP(dim)
            vectors = np.array(embeddings).astype("float32")
            faiss.normalize_L2(vectors)
            self._index.add(vectors)
            self._documents.extend(documents)
        except ImportError:
            self._documents.extend(documents)

    def search(self, query: str, k: int = 5) -> List[Dict]:
        if not self._documents:
            return []
        query_embedding = self._embed(query)
        if query_embedding is None or self._index is None:
            return self._keyword_fallback(query, k)
        try:
            import faiss
            q = np.array([query_embedding]).astype("float32")
            faiss.normalize_L2(q)
            scores, indices = self._index.search(q, min(k, len(self._documents)))
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self._documents):
                    doc = dict(self._documents[idx])
                    doc["score"] = round(float(score), 2)
                    results.append(doc)
            return results
        except Exception:
            return self._keyword_fallback(query, k)

    def _embed(self, text: str) -> Optional[List[float]]:
        if text in self._embeddings_cache:
            return self._embeddings_cache[text]
        result = self._embed_batch([text])
        if result:
            self._embeddings_cache[text] = result[0]
            return result[0]
        return None

    def _embed_batch(self, texts: List[str]) -> Optional[List[List[float]]]:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return None
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            response = client.embeddings.create(
                model="text-embedding-ada-002",
                input=[t[:8000] for t in texts]
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            print(f"Embedding error: {e}")
            return None

    def _keyword_fallback(self, query: str, k: int) -> List[Dict]:
        query_terms = set(query.lower().split())
        scored = []
        for doc in self._documents:
            content = doc.get("content", "").lower()
            overlap = sum(1 for term in query_terms if term in content)
            score = min(0.95, 0.4 + overlap * 0.1)
            scored.append({**doc, "score": round(score, 2)})
        return sorted(scored, key=lambda x: x["score"], reverse=True)[:k]
