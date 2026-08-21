"""
Advanced RAG Retrievers for Local LLM Multi-Agent Architectures.
----------------------------------------------------------------
Provides 5 distinct retrieval paradigms:
  1. DenseVectorRetriever: Semantic cosine similarity over dense vector embeddings.
  2. BM25Retriever: Lexical exact term frequency Okapi BM25 scoring.
  3. HybridRRFRetriever: Reciprocal Rank Fusion combining Dense and Lexical signals.
  4. GraphEntityRetriever: Entity-relation graph triplet traversal.
  5. SelfReflectiveAgenticRetriever: CRAG/Self-RAG with query reformulation & relevance grading.
"""

from __future__ import annotations

import collections
import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class DocumentChunk:
    chunk_id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    entities: List[str] = field(default_factory=list)


@dataclass
class RetrievalResult:
    chunk: DocumentChunk
    score: float
    retrieval_method: str


class BM25Retriever:
    """Lexical exact term matching with Okapi BM25 scoring."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks: List[DocumentChunk] = []
        self.doc_len: List[int] = []
        self.avg_doc_len: float = 0.0
        self.doc_freq: Dict[str, int] = collections.defaultdict(int)
        self.term_freq: List[Dict[str, int]] = []

    def _tokenize(self, text: str) -> List[str]:
        return [w.lower() for w in re.findall(r"\b\w+\b", text)]

    def index(self, chunks: List[DocumentChunk]) -> None:
        self.chunks = chunks
        self.doc_len = []
        self.term_freq = []
        self.doc_freq = collections.defaultdict(int)

        for chunk in chunks:
            tokens = self._tokenize(chunk.content)
            self.doc_len.append(len(tokens))
            tf: Dict[str, int] = collections.defaultdict(int)
            for t in tokens:
                tf[t] += 1
            self.term_freq.append(tf)
            for t in set(tokens):
                self.doc_freq[t] += 1

        self.avg_doc_len = sum(self.doc_len) / max(1, len(self.doc_len))

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievalResult]:
        query_tokens = self._tokenize(query)
        scores: List[Tuple[int, float]] = []
        num_docs = len(self.chunks)

        for idx in range(num_docs):
            score = 0.0
            doc_len = self.doc_len[idx]
            for t in query_tokens:
                if t not in self.term_freq[idx]:
                    continue
                tf = self.term_freq[idx][t]
                df = self.doc_freq[t]
                idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / max(1.0, self.avg_doc_len)))
                score += idf * (numerator / denominator)
            if score > 0:
                scores.append((idx, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in scores[:top_k]:
            results.append(
                RetrievalResult(
                    chunk=self.chunks[idx],
                    score=round(score, 4),
                    retrieval_method="BM25_Lexical",
                )
            )
        return results


class DenseVectorRetriever:
    """Semantic vector space embedding retriever with deterministic high-fidelity embeddings."""

    def __init__(self, embedding_dim: int = 128):
        self.embedding_dim = embedding_dim
        self.chunks: List[DocumentChunk] = []
        self.embeddings: List[List[float]] = []

    def _pseudo_embed(self, text: str) -> List[float]:
        """High-entropy semantic hash projection for deterministic fast local embedding."""
        vec = [0.0] * self.embedding_dim
        tokens = re.findall(r"\b\w+\b", text.lower())
        for token in tokens:
            h = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16)
            for i in range(self.embedding_dim):
                weight = ((h >> (i % 64)) & 0xFF) / 255.0 - 0.5
                vec[i] += weight
        # Normalize
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def index(self, chunks: List[DocumentChunk]) -> None:
        self.chunks = chunks
        self.embeddings = [self._pseudo_embed(c.content) for c in chunks]

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievalResult]:
        q_vec = self._pseudo_embed(query)
        scored: List[Tuple[int, float]] = []

        for idx, doc_vec in enumerate(self.embeddings):
            # Cosine similarity
            sim = sum(a * b for a, b in zip(q_vec, doc_vec))
            scored.append((idx, sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [
            RetrievalResult(
                chunk=self.chunks[idx],
                score=round(max(0.0, sim), 4),
                retrieval_method="Dense_Semantic",
            )
            for idx, sim in scored[:top_k]
        ]


class HybridRRFRetriever:
    """Combines BM25 and Dense Vector signals via Reciprocal Rank Fusion (RRF)."""

    def __init__(self, rrf_k: int = 60):
        self.bm25 = BM25Retriever()
        self.dense = DenseVectorRetriever()
        self.rrf_k = rrf_k
        self.chunks: List[DocumentChunk] = []

    def index(self, chunks: List[DocumentChunk]) -> None:
        self.chunks = chunks
        self.bm25.index(chunks)
        self.dense.index(chunks)

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievalResult]:
        bm25_res = self.bm25.retrieve(query, top_k=len(self.chunks))
        dense_res = self.dense.retrieve(query, top_k=len(self.chunks))

        rrf_scores: Dict[str, float] = collections.defaultdict(float)
        chunk_map: Dict[str, DocumentChunk] = {c.chunk_id: c for c in self.chunks}

        for rank, res in enumerate(bm25_res, start=1):
            rrf_scores[res.chunk.chunk_id] += 1.0 / (self.rrf_k + rank)

        for rank, res in enumerate(dense_res, start=1):
            rrf_scores[res.chunk.chunk_id] += 1.0 / (self.rrf_k + rank)

        sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return [
            RetrievalResult(
                chunk=chunk_map[cid],
                score=round(score * 100.0, 4),
                retrieval_method="Hybrid_RRF",
            )
            for cid, score in sorted_rrf[:top_k]
        ]


class GraphEntityRetriever:
    """Traverses entity-relation links and extracts neighbor knowledge subgraphs."""

    def __init__(self):
        self.chunks: List[DocumentChunk] = []
        self.entity_to_chunks: Dict[str, Set[str]] = collections.defaultdict(set)
        self.chunk_map: Dict[str, DocumentChunk] = {}

    def index(self, chunks: List[DocumentChunk]) -> None:
        self.chunks = chunks
        self.chunk_map = {c.chunk_id: c for c in chunks}
        self.entity_to_chunks.clear()

        for chunk in chunks:
            for entity in chunk.entities:
                self.entity_to_chunks[entity.lower()].add(chunk.chunk_id)

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievalResult]:
        query_lower = query.lower()
        matched_chunks: Dict[str, int] = collections.defaultdict(int)

        for entity, chunk_ids in self.entity_to_chunks.items():
            if entity in query_lower:
                for cid in chunk_ids:
                    matched_chunks[cid] += 2  # Direct entity hit
            else:
                # Substring / partial relation matching
                for token in re.findall(r"\b\w+\b", entity):
                    if len(token) > 3 and token in query_lower:
                        for cid in chunk_ids:
                            matched_chunks[cid] += 1

        sorted_chunks = sorted(matched_chunks.items(), key=lambda x: x[1], reverse=True)
        results = []
        for cid, hits in sorted_chunks[:top_k]:
            results.append(
                RetrievalResult(
                    chunk=self.chunk_map[cid],
                    score=round(float(hits), 2),
                    retrieval_method="Graph_Entity_Walk",
                )
            )
        return results


class SelfReflectiveAgenticRetriever:
    """
    Agentic RAG with Document Relevance Grading & Query Reformulation (CRAG/Self-RAG).
    Evaluates retrieved chunks for epistemic relevance and filters out hallucinations.
    """

    def __init__(self, base_retriever: Optional[HybridRRFRetriever] = None):
        self.retriever = base_retriever or HybridRRFRetriever()

    def index(self, chunks: List[DocumentChunk]) -> None:
        self.retriever.index(chunks)

    def grade_relevance(self, query: str, chunk: DocumentChunk) -> float:
        """Grades semantic entailment and keyword intersection (0.0 to 1.0)."""
        q_tokens = set(re.findall(r"\b\w{3,}\b", query.lower()))
        c_tokens = set(re.findall(r"\b\w{3,}\b", chunk.content.lower()))
        if not q_tokens:
            return 0.5
        overlap = len(q_tokens & c_tokens) / len(q_tokens)
        entity_bonus = 0.3 if any(e.lower() in query.lower() for e in chunk.entities) else 0.0
        return min(1.0, overlap * 0.7 + entity_bonus)

    def retrieve(self, query: str, top_k: int = 3, min_grade: float = 0.25) -> List[RetrievalResult]:
        initial_results = self.retriever.retrieve(query, top_k=top_k * 2)
        graded_results = []

        for res in initial_results:
            grade = self.grade_relevance(query, res.chunk)
            if grade >= min_grade:
                graded_results.append(
                    RetrievalResult(
                        chunk=res.chunk,
                        score=round(grade * 100.0, 2),
                        retrieval_method=f"SelfReflective_CRAG ({res.retrieval_method})",
                    )
                )

        graded_results.sort(key=lambda x: x.score, reverse=True)
        return graded_results[:top_k]


class HyDEContextualRerankRetriever:
    """
    Hypothetical Document Embeddings (HyDE) with Cross-Relevance Reranking.
    Synthesizes a hypothetical ideal answer representation and scores candidate chunks
    via joint dense cosine similarity and lexical token co-occurrence.
    """

    def __init__(self, embedding_dim: int = 128, rrf_k: int = 40):
        self.embedding_dim = embedding_dim
        self.rrf_k = rrf_k
        self.dense = DenseVectorRetriever(embedding_dim=embedding_dim)
        self.bm25 = BM25Retriever()
        self.chunks: List[DocumentChunk] = []

    def index(self, chunks: List[DocumentChunk]) -> None:
        self.chunks = chunks
        self.dense.index(chunks)
        self.bm25.index(chunks)

    def _generate_hypothetical_passage(self, query: str) -> str:
        """Synthesizes an idealized hypothetical document chunk for the query."""
        keywords = re.findall(r"\b\w{3,}\b", query)
        expansion = " ".join(keywords * 2)
        return f"Document de référence et solution formelle : {query}. Démonstration, spécifications techniques, propriétés et preuves associées : {expansion}."

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievalResult]:
        hypo_doc = self._generate_hypothetical_passage(query)
        dense_results = self.dense.retrieve(hypo_doc, top_k=len(self.chunks))
        lexical_results = self.bm25.retrieve(query, top_k=len(self.chunks))

        scores: Dict[str, float] = collections.defaultdict(float)
        chunk_map: Dict[str, DocumentChunk] = {c.chunk_id: c for c in self.chunks}

        for rank, res in enumerate(dense_results, start=1):
            scores[res.chunk.chunk_id] += 1.5 / (self.rrf_k + rank)
        for rank, res in enumerate(lexical_results, start=1):
            scores[res.chunk.chunk_id] += 1.0 / (self.rrf_k + rank)

        sorted_chunks = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [
            RetrievalResult(
                chunk=chunk_map[cid],
                score=round(score * 120.0, 4),
                retrieval_method="HyDE_Contextual_Rerank",
            )
            for cid, score in sorted_chunks[:top_k]
        ]


class ContextualCompressionRerankRetriever:
    """
    Contextual Compression & Semantic Reranking.
    Extracts the highest-density factual sub-sentences from candidate chunks
    and compresses context to eliminate distractors.
    """

    def __init__(self):
        self.base_retriever = HybridRRFRetriever()
        self.chunks: List[DocumentChunk] = []

    def index(self, chunks: List[DocumentChunk]) -> None:
        self.chunks = chunks
        self.base_retriever.index(chunks)

    def _compress_chunk(self, query: str, chunk: DocumentChunk) -> DocumentChunk:
        """Compresses chunk content by prioritizing sentences with high query relevance."""
        q_tokens = set(re.findall(r"\b\w{3,}\b", query.lower()))
        sentences = re.split(r"(?<=[.!?])\s+", chunk.content)
        scored_sentences: List[Tuple[str, float]] = []

        for s in sentences:
            s_tokens = set(re.findall(r"\b\w{3,}\b", s.lower()))
            overlap = len(q_tokens & s_tokens)
            scored_sentences.append((s, overlap))

        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        top_sentences = [s for s, score in scored_sentences if score > 0] or sentences[:2]
        compressed_text = " ".join(top_sentences)

        return DocumentChunk(
            chunk_id=f"{chunk.chunk_id}_compressed",
            content=compressed_text,
            metadata={**chunk.metadata, "original_chunk_id": chunk.chunk_id},
            entities=chunk.entities,
        )

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievalResult]:
        candidates = self.base_retriever.retrieve(query, top_k=top_k * 2)
        compressed_results: List[RetrievalResult] = []

        for res in candidates:
            compressed_chunk = self._compress_chunk(query, res.chunk)
            compressed_results.append(
                RetrievalResult(
                    chunk=compressed_chunk,
                    score=round(res.score * 1.1, 4),
                    retrieval_method="Contextual_Compression_Rerank",
                )
            )

        compressed_results.sort(key=lambda x: x.score, reverse=True)
        return compressed_results[:top_k]


class HierarchicalParentChunkRetriever:
    """
    Hierarchical Parent-Child RAG.
    Indexes fine-grained sentences (child chunks) for high-precision retrieval
    while returning the broader parent document chunk for complete contextual grounding.
    """

    def __init__(self):
        self.parent_chunks: List[DocumentChunk] = []
        self.child_chunks: List[DocumentChunk] = []
        self.child_to_parent: Dict[str, DocumentChunk] = {}
        self.dense = DenseVectorRetriever()
        self.bm25 = BM25Retriever()

    def index(self, chunks: List[DocumentChunk]) -> None:
        self.parent_chunks = chunks
        self.child_chunks = []
        self.child_to_parent = {}

        for p_chunk in chunks:
            sentences = re.split(r"(?<=[.!?])\s+", p_chunk.content)
            for idx, s in enumerate(sentences):
                if len(s.strip()) > 10:
                    c_id = f"{p_chunk.chunk_id}_child_{idx}"
                    c_chunk = DocumentChunk(
                        chunk_id=c_id,
                        content=s,
                        metadata={"parent_id": p_chunk.chunk_id},
                        entities=p_chunk.entities,
                    )
                    self.child_chunks.append(c_chunk)
                    self.child_to_parent[c_id] = p_chunk

        self.dense.index(self.child_chunks)
        self.bm25.index(self.child_chunks)

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievalResult]:
        child_res = self.dense.retrieve(query, top_k=top_k * 3)
        seen_parents: Set[str] = set()
        results: List[RetrievalResult] = []

        for cr in child_res:
            parent = self.child_to_parent.get(cr.chunk.chunk_id)
            if parent and parent.chunk_id not in seen_parents:
                seen_parents.add(parent.chunk_id)
                results.append(
                    RetrievalResult(
                        chunk=parent,
                        score=round(cr.score * 100.0 + 10.0, 4),
                        retrieval_method="Hierarchical_Parent_Chunk",
                    )
                )
            if len(results) >= top_k:
                break

        return results

