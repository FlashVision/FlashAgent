"""Long-term memory — vector store for persistent semantic retrieval."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

logger = logging.getLogger(__name__)


class LongTermMemory:
    """Persistent memory using vector embeddings for semantic search.

    Backends: ChromaDB (default), FAISS (optional), or in-memory numpy.
    Stores memories with embeddings for efficient similarity retrieval.
    """

    def __init__(self, collection_name: str = "agent_memory",
                 backend: str = "chromadb", embedding_model: Any = None,
                 persist_dir: str | None = None):
        self.collection_name = collection_name
        self.backend = backend
        self.embedding_model = embedding_model
        self.persist_dir = persist_dir
        self._store: Any = None
        self._memories: list[dict[str, Any]] = []

    def _init_store(self) -> None:
        """Initialize the vector store backend."""
        if self._store is not None:
            return

        if self.backend == "chromadb":
            self._init_chromadb()
        else:
            self._init_numpy()

    def _init_chromadb(self) -> None:
        try:
            import chromadb
            if self.persist_dir:
                client = chromadb.PersistentClient(path=self.persist_dir)
            else:
                client = chromadb.Client()
            self._store = client.get_or_create_collection(self.collection_name)
        except ImportError:
            logger.warning("ChromaDB not available, falling back to in-memory store.")
            self._init_numpy()

    def _init_numpy(self) -> None:
        self._store = "numpy"
        self._memories = []

    def add(self, content: str, metadata: dict[str, Any] | None = None) -> str:
        """Store a memory with its embedding."""
        self._init_store()
        doc_id = uuid.uuid4().hex[:16]
        meta = metadata or {}
        meta["timestamp"] = time.time()

        if self._store == "numpy":
            embedding = self._get_embedding(content)
            self._memories.append({
                "id": doc_id,
                "content": content,
                "embedding": embedding,
                "metadata": meta,
            })
        else:
            kwargs: dict[str, Any] = {
                "documents": [content],
                "ids": [doc_id],
                "metadatas": [meta],
            }
            if self.embedding_model:
                kwargs["embeddings"] = [self._get_embedding(content)]
            self._store.add(**kwargs)

        return doc_id

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Retrieve most relevant memories for a query."""
        self._init_store()

        if self._store == "numpy":
            return self._numpy_search(query, top_k)

        kwargs: dict[str, Any] = {"query_texts": [query], "n_results": top_k}
        if self.embedding_model:
            kwargs = {"query_embeddings": [self._get_embedding(query)], "n_results": top_k}

        results = self._store.query(**kwargs)

        memories = []
        if results and results.get("documents"):
            for i, doc in enumerate(results["documents"][0]):
                memories.append({
                    "content": doc,
                    "metadata": results["metadatas"][0][i] if results.get("metadatas") else {},
                    "distance": results["distances"][0][i] if results.get("distances") else 0,
                })
        return memories

    def _numpy_search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        """In-memory cosine similarity search."""
        if not self._memories:
            return []

        import numpy as np

        query_emb = np.array(self._get_embedding(query))
        scored = []
        for mem in self._memories:
            emb = np.array(mem["embedding"])
            similarity = np.dot(query_emb, emb) / (
                np.linalg.norm(query_emb) * np.linalg.norm(emb) + 1e-8
            )
            scored.append((similarity, mem))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {"content": m["content"], "metadata": m["metadata"], "score": s}
            for s, m in scored[:top_k]
        ]

    def _get_embedding(self, text: str) -> list[float]:
        """Get embedding for text."""
        if self.embedding_model:
            return self.embedding_model.embed(text)
        return self._simple_embedding(text)

    def _simple_embedding(self, text: str, dim: int = 128) -> list[float]:
        """Simple hash-based embedding fallback (not for production)."""
        import hashlib
        h = hashlib.sha512(text.encode()).digest()
        values = [b / 255.0 * 2 - 1 for b in h]
        while len(values) < dim:
            h = hashlib.sha512(h).digest()
            values.extend(b / 255.0 * 2 - 1 for b in h)
        return values[:dim]

    def clear(self) -> None:
        """Clear all stored memories."""
        if self._store == "numpy":
            self._memories.clear()
        elif self._store is not None:
            try:
                ids = self._store.get()["ids"]
                if ids:
                    self._store.delete(ids=ids)
            except Exception:
                pass

    @property
    def size(self) -> int:
        if self._store == "numpy":
            return len(self._memories)
        if self._store is not None:
            return self._store.count()
        return 0
