# Cache-Aware RBAC RAG Engine

A production-grade, secure, and cost-optimized Retrieval-Augmented Generation (RAG) engine built from scratch and integrated with **ChromaDB** and **PyTorch**. 

This repository compiles and expands upon the from-scratch algorithms in **Phase 19 (Capstone Projects)** of the *AI Engineering* curriculum, serving as a robust demonstration of core LLM engineering principles.

---

## 🚀 Key Features

*   **Recursive Splitting Chunker** (*Phase 19, Lesson 64*): Recursively splits documents by structural markers (`\n\n`, `\n`, sentence bounds) to keep text blocks intact under a target token size.
*   **Hybrid BM25 + Dense Retrieval** (*Phase 19, Lesson 65*): Performs parallel keyword searching (BM25) and semantic vector searching (using a **ChromaDB** collection with HNSW Cosine indexing).
*   **Reciprocal Rank Fusion (RRF)** (*Phase 19, Lesson 65*): Algorithmic blend that fuses rank lists of lexical and dense indexing to compute optimized query targets.
*   **PyTorch Cross-Encoder Reranker** (*Phase 19, Lesson 66*): A local neural attention model that scores candidate contexts by computing direct query-doc word token interactions. Trained locally on hard negative triplet samples.
*   **Query Rewriting Engine** (*Phase 19, Lesson 67*): Routes queries to optimal retrieval pathways, implementing **HyDE (Hypothetical Document Embeddings)**, multi-query expansion, and query decomposition for compound questions.
*   **Constitutional Safety Gates** (*Phase 19, Lessons 83, 86, 87*):
    *   *Input Guardrail*: A prompt injection detector scanning queries against 60+ instruction override and prefix smuggling patterns.
    *   *Output Guardrail*: An answer compliance checker verifying that claims generated in the response are mathematically grounded in the retrieved document contexts.
*   **Enterprise Extensions**:
    *   *Role-Based Access Control (RBAC)*: Evaluates document permissions at the database retrieval query level so users only retrieve chunks authorized for their role.
    *   *Cache-Aware Prompting*: Formats prompts consistently and sorts retrieved contexts by document ID to align query prefixes, maximizing API caching discounts (up to 90% savings).

---

## 🛠️ Architecture Flow

```
[ User Query ] ──► [ Prompt Injection Guardrail ]
                         │
                         ├── (If Attack) ──► Block Request (Safety Refusal)
                         │
                         ▼ (If Safe)
                   [ Query Rewriter ] ──► HyDE / Decomposition / Multi-Query
                         │
                         ▼
                   [ Hybrid Retriever ] ──► BM25 + Dense (ChromaDB + Cosine)
                         │                  (Filtered by user's RBAC roles)
                         ▼
                   [ PyTorch Cross-Encoder Reranking ]
                         │
                         ▼ (Deterministic Cache-Aware Sorting)
                   [ Prompt Augmentation ]
                         │
                         ▼
                   [ Gemini LLM / Mock Generator ] ──► [ Output Grounding Guardrail ]
                                                             │
                                                             ├── (If Grounded) ──► Final Response
                                                             ▼ (If Hallucinated)
                                                           Redacted Response
```

---

## 🔧 Installation & Setup

1.  **Clone the repository** (or navigate to the workspace directory).
2.  **Activate virtual environment** and install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run Offline Unit Tests & Verification**:
    Tests the entire RAG lifecycle, RBAC filters, prompt injection, and grounding checkers using local mock fallbacks (no API key required):
    ```bash
    python3 -m cache_aware_rag_engine.verify
    ```

4.  **Run with Live Google Gemini API**:
    Set your Gemini API key in your terminal session, and the engine will automatically switch from local mock fallbacks to live Google Generative AI embeddings and text generation:
    ```bash
    export GEMINI_API_KEY="your-actual-api-key"
    ```

5.  **Start the FastAPI Server**:
    ```bash
    uvicorn main:app --reload --host 0.0.0.0 --port 8000
    ```
    Open your browser to `http://localhost:8000/docs` to interact with the API Swagger documentation.

---

## 📁 Code Structure

*   [`chunker.py`](chunker.py) — Recursive split document parser.
*   [`index.py`](index.py) — Lexical search, ChromaDB vector store collection, and RRF fusion.
*   [`rewriter.py`](rewriter.py) — Query refactoring and strategy routing.
*   [`reranker.py`](reranker.py) — PyTorch model definition and local training loop.
*   [`safety.py`](safety.py) — Injection detector and grounding checker.
*   [`pipeline.py`](pipeline.py) — The main pipeline coordinator with RBAC and prompt caching formatting.
*   [`main.py`](main.py) — FastAPI routing endpoints.
*   [`verify.py`](verify.py) — Offline unit test harness.
