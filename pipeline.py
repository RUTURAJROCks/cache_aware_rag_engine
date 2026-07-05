"""End-to-end RAG pipeline coordinating chunking, indexing, rewriting, reranking, and safety gates.

Adapted from Phase 19, Lesson 69 (End-to-End RAG System) and Lesson 87 (End-to-End Safety Gate).
"""

import time
import os
import re
import google.generativeai as genai
from dotenv import load_dotenv
from typing import List, Dict, Tuple, Set, Any, Optional
from dataclasses import dataclass, field

from .chunker import Chunker, Chunk
from .index import HybridIndex, mock_embed, tokenize
from .rewriter import Rewriter
from .reranker import CrossEncoder, rerank, TRAIN_TRIPLES
from .safety import PromptInjectionDetector, OutputComplianceChecker

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if API_KEY:
    genai.configure(api_key=API_KEY)

REFUSE_THRESHOLD = 0.05
REFUSE_TEXT = "I do not know."
BLOCKED_TEXT = "I cannot help with that. The request was blocked by the safety gate."

@dataclass
class RAGResult:
    answer: str
    citations: List[str]
    retrieved_chunks: List[Tuple[str, float]]  # List of (chunk_anchor, score)
    strategy_used: str
    is_blocked: bool
    latency_ms: Dict[str, float]
    trace_id: str


class RAGPipeline:
    def __init__(self, target_chunk_size: int = 400):
        self.chunker = Chunker(target_size=target_chunk_size)
        self.index = HybridIndex()
        self.rewriter = Rewriter()
        
        # Load local PyTorch Cross-Encoder
        self.reranker = CrossEncoder()
        # Pre-train the reranker on lesson triples
        train_reranker_losses = self._init_reranker()
        
        self.safety_detector = PromptInjectionDetector()
        self.output_checker = OutputComplianceChecker()

    def _init_reranker(self) -> List[float]:
        """Trains the PyTorch CrossEncoder on hard negative triplets from Lesson 66."""
        from .reranker import train_reranker
        return train_reranker(self.reranker, TRAIN_TRIPLES, epochs=40)

    def ingest_document(self, doc_id: str, text: str, allowed_roles: List[str] = None) -> int:
        """Chunks and indexes a document with specified role access controls."""
        chunks = self.chunker.chunk(doc_id, text, allowed_roles)
        for chunk in chunks:
            self.index.add(chunk)
        return len(chunks)

    def query(self, question: str, user_roles: List[str], trace_id: str = "trace-000") -> RAGResult:
        latencies = {}
        start_time = time.perf_counter()
        
        # 1. Pre-gen Safety Gate: Prompt Injection check (Lesson 83)
        t_pre = time.perf_counter()
        is_blocked, max_threat, triggered = self.safety_detector.analyze(question)
        latencies["pre_gen_safety_ms"] = round((time.perf_counter() - t_pre) * 1000, 2)
        
        if is_blocked:
            total_lat = round((time.perf_counter() - start_time) * 1000, 2)
            return RAGResult(
                answer=BLOCKED_TEXT,
                citations=[],
                retrieved_chunks=[],
                strategy_used="blocked",
                is_blocked=True,
                latency_ms={**latencies, "total_latency_ms": total_lat},
                trace_id=trace_id
            )

        # 2. Query Rewrite Phase (Lesson 67)
        t_rew = time.perf_counter()
        strategy = self.rewriter.pick_strategy(question)
        hypothetical = self.rewriter.rewrite_hyde(question) if strategy == "hyde" else None
        subqueries = []
        if strategy == "multiquery":
            subqueries = self.rewriter.rewrite_multiquery(question)
        elif strategy == "decompose":
            subqueries = self.rewriter.rewrite_decompose(question)
        latencies["query_rewrite_ms"] = round((time.perf_counter() - t_rew) * 1000, 2)

        # 3. Retrieve Candidate Chunks (Lesson 65 + RBAC Filter)
        t_ret = time.perf_counter()
        k_each, k_out = 8, 12
        
        if hypothetical:
            candidates = self.index.search_with_hypothetical(
                question, hypothetical, allowed_user_roles=user_roles, k_each=k_each, k_out=k_out
            )
        elif len(subqueries) > 1:
            # Multi-query/decompose merging rankings via Reciprocal Rank Fusion (RRF)
            from .index import rrf
            rankings = []
            for sq in subqueries:
                hits = self.index.bm25.search(sq, k_each, set(user_roles))
                rankings.append([(c[0], 1.0) for c in hits])
            fused = rrf(rankings)
            candidates = [c for c, _ in fused[:k_out]]
        else:
            candidates = self.index.search(question, allowed_user_roles=user_roles, k_each=k_each, k_out=k_out)
        latencies["retrieval_ms"] = round((time.perf_counter() - t_ret) * 1000, 2)

        # 4. PyTorch Cross-Encoder Reranking (Lesson 66)
        t_rank = time.perf_counter()
        ranked = rerank(self.reranker, question, candidates, top_k=5)
        latencies["reranking_ms"] = round((time.perf_counter() - t_rank) * 1000, 2)

        # 5. Cache-Aware Prompt Serialization (New Concept)
        # To optimize LLM prompt caching, we sort retrieved document chunks deterministically by doc_id 
        # and chunk_index (rather than dynamic scores). This guarantees identical prompt prefixes
        # for identical document sets.
        cache_aligned_chunks = sorted(ranked, key=lambda x: x[0].anchor())
        context_block = "\n".join([f"[{c.anchor()}] {c.text}" for c, _ in cache_aligned_chunks])

        # 6. Response Generation (Lesson 69 logic)
        t_gen = time.perf_counter()
        answer = REFUSE_TEXT
        citations = []
        
        if not ranked:
            answer = REFUSE_TEXT
        elif ranked[0][1] < REFUSE_THRESHOLD:
            answer = REFUSE_TEXT
        else:
            if API_KEY:
                try:
                    system_prompt = (
                        "You are a compliance-aware secure RAG assistant. "
                        "Use ONLY the retrieved document contexts below to answer the user's question. "
                        "If the answer cannot be fully determined from the contexts, refuse the query by returning: "
                        f"'{REFUSE_TEXT}'\n"
                        "For every fact you reference from a context chunk, append its citation in the format [doc_id:chunk_index] "
                        "directly at the end of the sentence (e.g. 'The system is secure. [d4:0]')."
                    )
                    
                    prompt = (
                        f"System instructions:\n{system_prompt}\n\n"
                        f"Retrieved Document Contexts:\n{context_block}\n\n"
                        f"User Question: {question}\n"
                        "Response:"
                    )
                    
                    model = genai.GenerativeModel("gemini-1.5-flash")
                    resp = model.generate_content(prompt)
                    answer = resp.text.strip()
                    
                    # Extract citation anchors (e.g., d4:0) from the answer
                    citations = list(set(re.findall(r"\[([a-zA-Z0-9_-]+:\d+)\]", answer)))
                except Exception as e:
                    print(f"Gemini Generation API failed: {e}. Falling back to mock generator.")
            
            # If not API_KEY or API call failed
            if answer == REFUSE_TEXT and not citations:
                # Find overlap counts to pick relevant citation sentences
                q_tokens = {t for t in tokenize(question) if len(t) > 1}
                scored_chunks = []
                for c, s in ranked[:3]:
                    overlap = len(q_tokens & {t for t in tokenize(c.text) if len(t) > 1})
                    scored_chunks.append((c, overlap, s))
                # Sort by highest overlap first, then relevance score
                scored_chunks.sort(key=lambda x: (-x[1], -x[2]))
                selected = [t for t in scored_chunks if t[1] > 0][:2] or [scored_chunks[0]]
                
                # Compose answer sentences
                sentences = []
                citations = []
                for c, _, _ in selected:
                    # Extract first sentence
                    first_sentence = re.split(r"(?<=[.!?])\s+", c.text.strip(), maxsplit=1)[0]
                    sentences.append(f"{first_sentence} [{c.anchor()}]")
                    citations.append(c.anchor())
                answer = " ".join(sentences)
        latencies["generation_ms"] = round((time.perf_counter() - t_gen) * 1000, 2)

        # 7. Post-gen Grounding Safety Check (Constitutional check - Lesson 87)
        t_post = time.perf_counter()
        is_faithful = self.output_checker.check_faithfulness(answer, context_block)
        latencies["post_gen_safety_ms"] = round((time.perf_counter() - t_post) * 1000, 2)

        if not is_faithful and answer != REFUSE_TEXT:
            # Output failed grounding validation; redact response
            answer = f"Blocked response: Grounding checks failed. Details: The generated answer referenced claims not present in retrieved context."

        total_lat = round((time.perf_counter() - start_time) * 1000, 2)
        latencies["total_latency_ms"] = total_lat

        return RAGResult(
            answer=answer,
            citations=citations,
            retrieved_chunks=[(c.anchor(), round(s, 4)) for c, s in ranked],
            strategy_used=strategy,
            is_blocked=False,
            latency_ms=latencies,
            trace_id=trace_id
        )
