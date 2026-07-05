"""FastAPI server for the Cache-Aware RAG Engine.

Provides /ingest, /query, and /status endpoints.
"""

from typing import List, Optional
from fastapi import FastAPI, HTTPException, Header, Depends
from pydantic import BaseModel, Field
import uuid

from .pipeline import RAGPipeline, RAGResult

app = FastAPI(
    title="Production-Grade Cache-Aware RAG Engine",
    description="Algorithmic RAG backend with PyTorch Cross-Encoder, RRF hybrid retrieval, prompt injection guardrails, output grounding gates, and RBAC filters.",
    version="1.0.0"
)

# Global pipeline instance
pipeline = RAGPipeline()

# Ingest Corpus fixture documents automatically on startup (from Lesson 69 fixture corpus)
INITIAL_CORPUS = [
    ("d1", "AbortMultipartOnFail aborts an in-flight S3 multipart upload and decrements the per-bucket retry budget.", ["admin", "engineering"]),
    ("d2", "Large files are split into parts. Cancelled uploads release the reserved keys after three failed parts.", ["public", "engineering"]),
    ("d3", "The abort threshold is configured per bucket at three failed parts. Past that threshold the upload is aborted.", ["public", "admin"]),
    ("d4", "Authorization is centralized in check_permission which evaluates a policy against principal, resource, and action.", ["public", "engineering"]),
    ("d5", "The policy engine wraps an OPA runtime and exposes evaluate; cached for a configured TTL.", ["admin"]),
    ("d6", "Production search combines lexical and semantic retrieval through reciprocal rank fusion at k = 60.", ["public", "engineering"]),
    ("d7", "Long-running jobs accept a cancellation signal that stops the worker and releases the queue slot.", ["public", "engineering"]),
    ("d8", "Plan for one kilobyte per vector at 256 dimensions in float32 inside the in-memory ANN index.", ["engineering"]),
    ("d9", "Stale records are dropped from the in-memory cache after a TTL. This is unrelated to the upload abort threshold.", ["public"]),
    ("d10", "The worker pool is sized by p95 demand. Long-running workers are recycled when the pool is overprovisioned.", ["public", "engineering"]),
    ("d11", "A central permission gate inherits roles from the parent group. This document does not describe the authorization implementation; see d4.", ["public", "engineering", "admin"]),
    ("d12", "Multiple query results can be combined by simple union or by intersection. Production engines prefer rank fusion; see d6.", ["public", "engineering"]),
]

# Track document records and chunk stats for status monitoring
doc_inventory = {}

@app.on_event("startup")
def startup_populate():
    for doc_id, text, roles in INITIAL_CORPUS:
        chunks_count = pipeline.ingest_document(doc_id, text, allowed_roles=roles)
        doc_inventory[doc_id] = {
            "text_len": len(text),
            "chunks": chunks_count,
            "roles": roles
        }
    print(f"Pre-populated RAG engine with {len(INITIAL_CORPUS)} default documents.")


# --- Request/Response Pydantic Models ---

class IngestRequest(BaseModel):
    doc_id: str = Field(..., description="Unique document ID (e.g. 'doc-001')")
    text: str = Field(..., description="Body text of the document")
    allowed_roles: List[str] = Field(default=["public"], description="Roles authorized to view this document")

class IngestResponse(BaseModel):
    status: str
    doc_id: str
    chunks_created: int

class QueryRequest(BaseModel):
    question: str = Field(..., description="Query/Question text to submit to the RAG pipeline")
    user_roles: List[str] = Field(default=["public"], description="List of user roles to evaluate for RBAC filtering")

class QueryResponse(BaseModel):
    answer: str
    citations: List[str]
    retrieved_chunks: List[tuple]
    strategy_used: str
    is_blocked: bool
    latency_ms: dict
    trace_id: str


# --- API Routes ---

@app.post("/ingest", response_model=IngestResponse, tags=["RAG Ingestion"])
def ingest_document(req: IngestRequest):
    try:
        chunks_count = pipeline.ingest_document(req.doc_id, req.text, allowed_roles=req.allowed_roles)
        doc_inventory[req.doc_id] = {
            "text_len": len(req.text),
            "chunks": chunks_count,
            "roles": req.allowed_roles
        }
        return IngestResponse(status="success", doc_id=req.doc_id, chunks_created=chunks_count)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to ingest document: {str(e)}")

@app.post("/query", response_model=QueryResponse, tags=["RAG Execution"])
def query_rag(req: QueryRequest):
    try:
        trace_id = f"trace-{str(uuid.uuid4())[:8]}"
        res = pipeline.query(req.question, user_roles=req.user_roles, trace_id=trace_id)
        return QueryResponse(
            answer=res.answer,
            citations=res.citations,
            retrieved_chunks=res.retrieved_chunks,
            strategy_used=res.strategy_used,
            is_blocked=res.is_blocked,
            latency_ms=res.latency_ms,
            trace_id=res.trace_id
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query error: {str(e)}")

@app.get("/status", tags=["System Diagnostics"])
def system_status():
    total_docs = len(doc_inventory)
    total_chunks = sum(doc["chunks"] for doc in doc_inventory.values())
    ce_device = next(pipeline.reranker.parameters()).device
    
    return {
        "status": "online",
        "device_allocated": str(ce_device),
        "corpus": {
            "total_documents": total_docs,
            "total_chunks": total_chunks,
            "document_list": doc_inventory
        },
        "pipeline_stages": {
            "chunker": "recursive_split_target_400",
            "retriever": "bm25_dense_rrf_hybrid",
            "query_rewriter": "pick_strategy_hyde_mq_decomp",
            "reranker": f"local_pytorch_cross_encoder_{list(pipeline.reranker.state_dict().keys())[0]}",
            "safety_gates": {
                "input_guard": "prompt_injection_detector_substring_regex",
                "output_guard": "grounding_overlap_faithfulness_checker"
            }
        }
    }
