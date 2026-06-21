"""Embedding model wrapper for memory retrieval."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Unified embedding interface supporting multiple backends.

    Backends:
      - sentence-transformers (local)
      - OpenAI embeddings API
      - HuggingFace transformers
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2",
                 backend: str = "sentence_transformers", dimension: int = 384,
                 api_key: str | None = None):
        self.model_name = model_name
        self.backend = backend
        self.dimension = dimension
        self.api_key = api_key
        self._model: Any = None

    def _load_model(self) -> None:
        if self._model is not None:
            return

        if self.backend == "sentence_transformers":
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
                self.dimension = self._model.get_sentence_embedding_dimension()
            except ImportError:
                logger.warning("sentence-transformers not available, using hash embeddings.")
                self._model = "hash"
        elif self.backend == "openai":
            self._model = "openai"
        else:
            self._model = "hash"

    def embed(self, text: str) -> list[float]:
        """Generate embedding for a single text."""
        self._load_model()

        if self._model == "hash":
            return self._hash_embed(text)
        elif self._model == "openai":
            return self._openai_embed(text)
        else:
            embedding = self._model.encode(text, convert_to_numpy=True)
            return embedding.tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        self._load_model()

        if self._model == "hash":
            return [self._hash_embed(t) for t in texts]
        elif self._model == "openai":
            return [self._openai_embed(t) for t in texts]
        else:
            embeddings = self._model.encode(texts, convert_to_numpy=True)
            return embeddings.tolist()

    def similarity(self, text_a: str, text_b: str) -> float:
        """Compute cosine similarity between two texts."""
        emb_a = np.array(self.embed(text_a))
        emb_b = np.array(self.embed(text_b))
        return float(np.dot(emb_a, emb_b) / (np.linalg.norm(emb_a) * np.linalg.norm(emb_b) + 1e-8))

    def _hash_embed(self, text: str) -> list[float]:
        """Deterministic hash-based embedding (fallback, not semantic)."""
        import hashlib
        h = hashlib.sha512(text.encode()).digest()
        values = [b / 255.0 * 2 - 1 for b in h]
        while len(values) < self.dimension:
            h = hashlib.sha512(h).digest()
            values.extend(b / 255.0 * 2 - 1 for b in h)
        norm = np.linalg.norm(values[:self.dimension])
        return (np.array(values[:self.dimension]) / (norm + 1e-8)).tolist()

    def _openai_embed(self, text: str) -> list[float]:
        """Get embedding from OpenAI API (synchronous for simplicity)."""
        import os
        try:
            import openai
            client = openai.OpenAI(api_key=self.api_key or os.getenv("OPENAI_API_KEY"))
            response = client.embeddings.create(model=self.model_name, input=text)
            return response.data[0].embedding
        except Exception as e:
            logger.warning(f"OpenAI embedding failed: {e}, using hash fallback.")
            return self._hash_embed(text)
