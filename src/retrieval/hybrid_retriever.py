"""
Hybrid Retrieval System
Combines dense (vector) and sparse (BM25/keyword) retrieval with re-ranking.
"""

import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from functools import lru_cache

import structlog
import numpy as np

logger = structlog.get_logger()


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    text: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rerank_score: Optional[float] = None


@dataclass
class RetrievalResult:
    chunks: List[RetrievedChunk]
    total_results: int
    confidence: float
    query: str
    status: str = "SUCCESS"
    latency_ms: float = 0.0
    retrieval_metadata: Dict[str, Any] = field(default_factory=dict)


class DenseRetriever:
    """OpenAI embedding-based dense retrieval via Pinecone."""

    def __init__(self, settings):
        self.settings = settings
        self.index = None
        self._init_pinecone()

    def _init_pinecone(self):
        try:
            from pinecone import Pinecone
            pc = Pinecone(api_key=self.settings.PINECONE_API_KEY)
            self.index = pc.Index(self.settings.PINECONE_INDEX_NAME)
            logger.info("Pinecone dense retriever initialized")
        except Exception as e:
            logger.error("Pinecone initialization failed", error=str(e))
            raise

    def retrieve(
        self,
        query_embedding: List[float],
        filters: Optional[Dict] = None,
        top_k: int = 20,
    ) -> List[RetrievedChunk]:
        try:
            result = self.index.query(
                vector=query_embedding,
                filter=filters,
                top_k=top_k,
                include_metadata=True,
                namespace=self.settings.PINECONE_NAMESPACE,
            )

            chunks = []
            for match in result.matches:
                chunks.append(RetrievedChunk(
                    chunk_id=match.id,
                    doc_id=match.metadata.get("doc_id", ""),
                    text=match.metadata.get("text", ""),
                    score=match.score,
                    metadata=match.metadata,
                    dense_score=match.score,
                ))
            return chunks
        except Exception as e:
            logger.error("Dense retrieval failed", error=str(e))
            return []


class SparseRetriever:
    """BM25/SPLADE-based sparse retrieval."""

    def __init__(self, settings):
        self.settings = settings
        self.index = None
        self._init_pinecone_sparse()

    def _init_pinecone_sparse(self):
        try:
            from pinecone import Pinecone
            pc = Pinecone(api_key=self.settings.PINECONE_API_KEY)
            self.index = pc.Index(self.settings.PINECONE_INDEX_NAME)
            logger.info("Pinecone sparse retriever initialized")
        except Exception as e:
            logger.error("Pinecone sparse initialization failed", error=str(e))

    def encode_sparse(self, text: str) -> Dict[str, List]:
        """Create sparse vector using simple term frequency approach."""
        from collections import Counter
        import re

        # Simple tokenization
        tokens = re.findall(r'\b\w+\b', text.lower())
        # Filter stop words
        stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                      'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
                      'would', 'could', 'should', 'may', 'might', 'must', 'shall',
                      'can', 'need', 'dare', 'ought', 'used', 'to', 'of', 'in',
                      'for', 'on', 'with', 'at', 'by', 'from', 'as', 'into',
                      'through', 'during', 'before', 'after', 'above', 'below',
                      'between', 'out', 'off', 'over', 'under', 'again', 'further',
                      'then', 'once', 'here', 'there', 'when', 'where', 'why',
                      'how', 'all', 'each', 'few', 'more', 'most', 'other', 'some',
                      'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so',
                      'than', 'too', 'very', 'just', 'and', 'but', 'if', 'or',
                      'because', 'until', 'while', 'what', 'which', 'who', 'whom'}

        filtered = [t for t in tokens if t not in stop_words and len(t) > 2]
        term_counts = Counter(filtered)

        # Convert to sparse vector format
        indices = []
        values = []
        for i, (term, count) in enumerate(term_counts.items()):
            indices.append(hash(term) % 100000)  # Simple hash-based indexing
            values.append(float(count))

        return {"indices": indices, "values": values}

    def retrieve(
        self,
        query: str,
        filters: Optional[Dict] = None,
        top_k: int = 20,
    ) -> List[RetrievedChunk]:
        try:
            sparse_vector = self.encode_sparse(query)
            result = self.index.query(
                vector={"sparse": sparse_vector},
                filter=filters,
                top_k=top_k,
                include_metadata=True,
                namespace=self.settings.PINECONE_NAMESPACE,
            )

            chunks = []
            for match in result.matches:
                chunks.append(RetrievedChunk(
                    chunk_id=match.id,
                    doc_id=match.metadata.get("doc_id", ""),
                    text=match.metadata.get("text", ""),
                    score=match.score,
                    metadata=match.metadata,
                    sparse_score=match.score,
                ))
            return chunks
        except Exception as e:
            logger.error("Sparse retrieval failed", error=str(e))
            return []


class Reranker:
    """Cross-encoder re-ranking layer."""

    def __init__(self, settings):
        self.settings = settings
        self.provider = settings.RERANKER_PROVIDER

    def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_k: int = 5,
    ) -> List[RetrievedChunk]:
        if not chunks:
            return []

        if self.provider == "cohere":
            return self._rerank_cohere(query, chunks, top_k)
        else:
            return self._rerank_bge(query, chunks, top_k)

    def _rerank_cohere(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_k: int,
    ) -> List[RetrievedChunk]:
        try:
            import cohere
            client = cohere.Client(self.settings.COHERE_API_KEY)

            docs = [chunk.text for chunk in chunks]
            response = client.rerank(
                model="rerank-v3.5",
                query=query,
                documents=docs,
                top_n=top_k,
            )

            reranked = []
            for r in response.results:
                chunk = chunks[r.index]
                chunk.rerank_score = r.relevance_score
                reranked.append(chunk)

            return reranked
        except Exception as e:
            logger.error("Cohere reranking failed, falling back to original scores", error=str(e))
            return sorted(chunks, key=lambda x: x.score, reverse=True)[:top_k]

    def _rerank_bge(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_k: int,
    ) -> List[RetrievedChunk]:
        """Self-hosted BGE reranker fallback."""
        try:
            from sentence_transformers import CrossEncoder
            model = CrossEncoder("BAAI/bge-reranker-v2-m3")

            pairs = [[query, chunk.text] for chunk in chunks]
            scores = model.predict(pairs)

            for chunk, score in zip(chunks, scores):
                chunk.rerank_score = float(score)

            return sorted(chunks, key=lambda x: x.rerank_score or 0, reverse=True)[:top_k]
        except Exception as e:
            logger.error("BGE reranking failed, using original scores", error=str(e))
            return sorted(chunks, key=lambda x: x.score, reverse=True)[:top_k]


class HybridRetriever:
    """
    Production hybrid retriever combining dense, sparse, and re-ranking.
    """

    def __init__(self, settings):
        self.settings = settings
        self.dense = DenseRetriever(settings)
        self.sparse = SparseRetriever(settings)
        self.reranker = Reranker(settings)
        logger.info("Hybrid retriever initialized")

    def retrieve(
        self,
        query: str,
        query_embedding: List[float],
        filters: Optional[Dict] = None,
        top_k_dense: int = 20,
        top_k_sparse: int = 20,
        top_k_final: int = 5,
    ) -> RetrievalResult:
        """
        Full hybrid retrieval pipeline:
        1. Dense retrieval (semantic similarity)
        2. Sparse retrieval (keyword matching)
        3. Reciprocal Rank Fusion
        4. Cross-encoder re-ranking
        """
        start = time.time()

        try:
            # Step 1: Dense retrieval
            dense_results = self.dense.retrieve(
                query_embedding=query_embedding,
                filters=filters,
                top_k=top_k_dense,
            )
            logger.info(f"Dense retrieval: {len(dense_results)} results")

            # Step 2: Sparse retrieval
            sparse_results = []
            if self.settings.ENABLE_SPARSE:
                sparse_results = self.sparse.retrieve(
                    query=query,
                    filters=filters,
                    top_k=top_k_sparse,
                )
                logger.info(f"Sparse retrieval: {len(sparse_results)} results")

            # Step 3: Reciprocal Rank Fusion
            fused = self._reciprocal_rank_fusion(
                dense_results,
                sparse_results,
                alpha=self.settings.HYBRID_ALPHA,
            )

            # Step 4: Re-ranking
            reranked = self.reranker.rerank(
                query=query,
                chunks=fused,
                top_k=top_k_final,
            )

            # Calculate overall confidence
            confidence = self._calculate_confidence(reranked)

            latency = (time.time() - start) * 1000

            return RetrievalResult(
                chunks=reranked,
                total_results=len(fused),
                confidence=confidence,
                query=query,
                status="SUCCESS" if reranked else "INSUFFICIENT_EVIDENCE",
                latency_ms=latency,
                retrieval_metadata={
                    "dense_count": len(dense_results),
                    "sparse_count": len(sparse_results),
                    "fused_count": len(fused),
                    "reranked_count": len(reranked),
                    "hybrid_alpha": self.settings.HYBRID_ALPHA,
                    "reranker": self.settings.RERANKER_PROVIDER,
                },
            )

        except Exception as e:
            logger.error("Hybrid retrieval failed", error=str(e))
            return RetrievalResult(
                chunks=[],
                total_results=0,
                confidence=0.0,
                query=query,
                status="ERROR",
                latency_ms=(time.time() - start) * 1000,
                retrieval_metadata={"error": str(e)},
            )

    def _reciprocal_rank_fusion(
        self,
        dense: List[RetrievedChunk],
        sparse: List[RetrievedChunk],
        alpha: float = 0.7,
        k: int = 60,
    ) -> List[RetrievedChunk]:
        """Combine dense and sparse results using RRF."""
        scores = {}

        # Dense scores
        for rank, chunk in enumerate(dense):
            if chunk.chunk_id not in scores:
                scores[chunk.chunk_id] = {"chunk": chunk, "rrf": 0.0}
            scores[chunk.chunk_id]["rrf"] += alpha * (1.0 / (k + rank + 1))

        # Sparse scores
        for rank, chunk in enumerate(sparse):
            if chunk.chunk_id not in scores:
                scores[chunk.chunk_id] = {"chunk": chunk, "rrf": 0.0}
            scores[chunk.chunk_id]["rrf"] += (1 - alpha) * (1.0 / (k + rank + 1))

        # Sort by RRF score
        sorted_results = sorted(
            scores.values(),
            key=lambda x: x["rrf"],
            reverse=True,
        )

        # Update scores and return
        result = []
        for item in sorted_results:
            chunk = item["chunk"]
            chunk.score = item["rrf"]
            result.append(chunk)

        return result

    def _calculate_confidence(self, chunks: List[RetrievedChunk]) -> float:
        """Calculate overall retrieval confidence."""
        if not chunks:
            return 0.0

        # Weighted average of top chunk scores
        weights = [0.5, 0.3, 0.15, 0.05]
        scores = [c.rerank_score or c.score for c in chunks[:4]]

        confidence = 0.0
        for i, score in enumerate(scores):
            weight = weights[i] if i < len(weights) else 0.0
            confidence += score * weight

        return min(1.0, max(0.0, confidence))
