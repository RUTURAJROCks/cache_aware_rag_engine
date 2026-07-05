"""Hybrid BM25 + Dense Indexing with Reciprocal Rank Fusion (RRF), RBAC filtering, and ChromaDB vector store.

Adapted from Phase 19, Lesson 65.
"""

import math
import os
import re
import chromadb
import google.generativeai as genai
from dotenv import load_dotenv
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Set, Any
from .chunker import Chunk

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if API_KEY:
    genai.configure(api_key=API_KEY)


# Simple deterministic word-level tokenizer
_TOK = re.compile(r"[a-z0-9]+")

def tokenize(text: str) -> List[str]:
    return _TOK.findall(text.lower())

_STOP = {
    "the", "a", "an", "is", "are", "of", "to", "in", "on", "at", "for",
    "with", "and", "or", "as", "by", "do", "you", "we", "our", "how",
    "what", "where", "when", "which", "before", "after"
}

def stable_hash(tok: str) -> int:
    """Deterministic hash for creating stable mock embeddings."""
    h = 0
    for ch in tok:
        h = (h * 1315423911) ^ ord(ch)
        h &= 0xFFFFFFFF
    return h

def mock_embed(text: str, dim: int = 96) -> List[float]:
    """Generates a stable, deterministic semantic vector from text.
    
    Used as an offline fallback when no external LLM API keys are provided.
    """
    vec = [0.0] * dim
    for tok in tokenize(text):
        h = stable_hash(tok)
        vec[h % dim] += 1.0
        vec[(h >> 7) % dim] += 0.5
        for i in range(len(tok) - 1):
            bg = (ord(tok[i]) * 31 + ord(tok[i + 1])) & 0xFFFFFFFF
            vec[bg % dim] += 0.25
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]

def get_embedding(text: str, is_query: bool = False) -> List[float]:
    """Generates embeddings. Falls back to mock_embed if GEMINI_API_KEY is not configured."""
    if not API_KEY:
        return mock_embed(text)
    
    try:
        task_type = "retrieval_query" if is_query else "retrieval_document"
        result = genai.embed_content(
            model="models/text-embedding-004",
            contents=text,
            task_type=task_type
        )
        return result["embedding"]
    except Exception as e:
        print(f"Gemini embedding API call failed: {e}. Falling back to mock_embed.")
        return mock_embed(text)

def cosine_similarity(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass
class BM25Index:
    k1: float = 1.5
    b: float = 0.75
    chunks: List[Chunk] = field(default_factory=list)
    doc_lens: List[int] = field(default_factory=list)
    df: Counter = field(default_factory=Counter)
    tf: List[Counter] = field(default_factory=list)
    avgdl: float = 0.0

    def add(self, c: Chunk) -> None:
        tokens = tokenize(c.text)
        counts = Counter(tokens)
        self.chunks.append(c)
        self.doc_lens.append(len(tokens))
        self.tf.append(counts)
        for term in counts:
            self.df[term] += 1
        self.avgdl = sum(self.doc_lens) / max(1, len(self.doc_lens))

    def search(self, query: str, k: int, allowed_user_roles: Set[str]) -> List[Tuple[Chunk, float]]:
        n = len(self.chunks)
        if n == 0:
            return []
        
        scores: List[float] = [0.0] * n
        for term in tokenize(query):
            df = self.df.get(term, 0)
            if df == 0:
                continue
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
            for i, counts in enumerate(self.tf):
                # RBAC filter: skip if user roles do not overlap with chunk's allowed roles
                chunk = self.chunks[i]
                if not allowed_user_roles.intersection(chunk.allowed_roles):
                    continue
                
                f = counts.get(term, 0)
                if f == 0:
                    continue
                dl = self.doc_lens[i]
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                scores[i] += idf * f * (self.k1 + 1) / denom
                
        scored = [(self.chunks[i], scores[i]) for i in range(n) if scores[i] > 0]
        scored.sort(key=lambda x: -x[1])
        return scored[:k]


class DenseIndex:
    def __init__(self, persistent_path: str = "./chromadb_storage", reset: bool = True):
        self.client = chromadb.PersistentClient(path=persistent_path)
        if reset:
            try:
                self.client.delete_collection("rag_dense_chunks")
            except Exception:
                pass
        self.collection = self.client.get_or_create_collection(
            name="rag_dense_chunks",
            metadata={"hnsw:space": "cosine"}
        )

    def add(self, c: Chunk) -> None:
        vector = get_embedding(c.text, is_query=False)
        
        # Serialize roles to metadata booleans for query-level RBAC filtering
        metadata = {
            "doc_id": c.doc_id,
            "chunk_index": c.chunk_index
        }
        for role in c.allowed_roles:
            metadata[f"role_{role}"] = True
            
        self.collection.add(
            ids=[c.anchor()],
            embeddings=[vector],
            documents=[c.text],
            metadatas=[metadata]
        )

    def search_vec(self, qv: List[float], k: int, allowed_user_roles: Set[str]) -> List[Tuple[Chunk, float]]:
        # Map user roles into ChromaDB where-clause filter
        # e.g., where={"$or": [{"role_public": True}, {"role_engineering": True}]}
        if not allowed_user_roles:
            return []
            
        if len(allowed_user_roles) > 1:
            where = {"$or": [{"role_" + role: True} for role in allowed_user_roles]}
        else:
            role = list(allowed_user_roles)[0]
            where = {"role_" + role: True}
            
        results = self.collection.query(
            query_embeddings=[qv],
            n_results=k,
            where=where
        )
        
        chunks = []
        if results and results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                anchor = results["ids"][0][i]
                text = results["documents"][0][i]
                meta = results["metadatas"][0][i]
                dist = results["distances"][0][i]
                
                # Reconstruct allowed_roles list from metadata flags
                allowed_roles = [
                    key[5:] for key in meta.keys()
                    if key.startswith("role_") and meta[key] is True
                ]
                
                chunk = Chunk(
                    doc_id=meta["doc_id"],
                    chunk_index=meta["chunk_index"],
                    text=text,
                    allowed_roles=allowed_roles
                )
                
                # Cosine distance is returned. Cosine similarity = 1 - cosine distance
                similarity = 1.0 - dist
                chunks.append((chunk, similarity))
                
        return chunks

    def search(self, query: str, k: int, allowed_user_roles: Set[str]) -> List[Tuple[Chunk, float]]:
        return self.search_vec(get_embedding(query, is_query=True), k, allowed_user_roles)


def rrf(rankings: List[List[Tuple[Chunk, float]]], k: int = 60) -> List[Tuple[Chunk, float]]:
    """Reciprocal Rank Fusion (RRF) algorithm to merge multiple rank sources.
    
    RRF score = sum( 1 / (k + rank_i) ) across all rank sources.
    """
    score: Dict[str, float] = defaultdict(float)
    by_anchor: Dict[str, Chunk] = {}
    for ranks in rankings:
        for rank, (chunk, _) in enumerate(ranks):
            score[chunk.anchor()] += 1.0 / (k + rank + 1)
            by_anchor[chunk.anchor()] = chunk
    fused = sorted(score.items(), key=lambda x: -x[1])
    return [(by_anchor[anchor], s) for anchor, s in fused]


@dataclass
class HybridIndex:
    bm25: BM25Index = field(default_factory=BM25Index)
    dense: DenseIndex = field(init=False)

    def __post_init__(self):
        # Instantiate ChromaDB-based DenseIndex
        self.dense = DenseIndex()

    def add(self, c: Chunk) -> None:
        self.bm25.add(c)
        self.dense.add(c)

    def search(self, query: str, allowed_user_roles: List[str], k_each: int = 8, k_out: int = 12) -> List[Chunk]:
        user_roles = set(allowed_user_roles)
        b = self.bm25.search(query, k_each, user_roles)
        d = self.dense.search(query, k_each, user_roles)
        return [c for c, _ in rrf([b, d])[:k_out]]

    def search_with_hypothetical(self, query: str, hypothetical: str, allowed_user_roles: List[str],
                                 k_each: int = 8, k_out: int = 12) -> List[Chunk]:
        user_roles = set(allowed_user_roles)
        b = self.bm25.search(query, k_each, user_roles)
        d = self.dense.search_vec(get_embedding(hypothetical, is_query=True), k_each, user_roles)
        return [c for c, _ in rrf([b, d])[:k_out]]
