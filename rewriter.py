"""Query rewriter component.

Adapted from Phase 19, Lesson 67 (Query Rewriting: HyDE, Multi-Query, and Decomposition).
"""

import re
from typing import List
from .index import tokenize

# Pre-defined HyDE responses for demo queries (as in Lesson 69)
# Helps the system remain deterministic and offline-capable, while offering realistic RAG outputs
_DEMO_HYDE_RESPONSES = {
    "what is the threshold before a multipart upload is dropped":
        "The abort threshold is configured per bucket at three failed parts. Past that threshold the upload is aborted.",
    "where is the central permission gate":
        "Authorization is centralized in check_permission which evaluates a policy against the principal, the resource, and the action.",
    "how do production search engines fuse two retrievers":
        "Production search combines lexical and semantic retrieval through reciprocal rank fusion.",
    "how do you stop a long-running worker":
        "Long-running jobs accept a cancellation signal that stops the worker and releases the queue slot.",
}

class Rewriter:
    def __init__(self, demo_hyde: dict = None):
        self.demo_hyde = demo_hyde if demo_hyde is not None else _DEMO_HYDE_RESPONSES

    def pick_strategy(self, query: str) -> str:
        """Heuristics to pick the query rewriting strategy.
        
        - If query has "and", decompose into sub-queries.
        - If query is highly technical (API, config, endpoints), use HyDE.
        - Otherwise, use Multi-Query.
        """
        query_lower = query.lower()
        if " and " in query_lower:
            return "decompose"
        
        tokens = set(tokenize(query))
        tech_keywords = {"api", "function", "endpoint", "config", "threshold", "permission", "gate"}
        if tokens.intersection(tech_keywords):
            return "hyde"
            
        return "multiquery"

    def rewrite_hyde(self, query: str) -> str:
        """Returns hypothetical document based on query to perform semantic retrieval."""
        cleaned_query = query.strip().rstrip("?").lower()
        # Returns mock response if present, otherwise returns query itself as fallback
        return self.demo_hyde.get(cleaned_query, f"Here is context explaining {cleaned_query}.")

    def rewrite_multiquery(self, query: str) -> List[str]:
        """Creates alternative variations of the query by removing stop words."""
        base = query.strip().rstrip("?")
        tokens = tokenize(base)
        stop_words = {
            "what", "is", "where", "the", "how", "do", "you", "a", "an", "to", "in", "on", "at", "for"
        }
        filtered_tokens = [t for t in tokens if t not in stop_words]
        
        variants = [base]
        if filtered_tokens:
            variants.append(" ".join(filtered_tokens))
            
        return list(dict.fromkeys(variants))  # Deduplicate

    def rewrite_decompose(self, query: str) -> List[str]:
        """Splits compound queries containing 'and' into list of sub-queries."""
        parts = re.split(r"\s+and\s+", query, flags=re.IGNORECASE)
        sub_queries = [p.strip().rstrip("?") for p in parts if p.strip()]
        return sub_queries if sub_queries else [query.strip().rstrip("?")]
