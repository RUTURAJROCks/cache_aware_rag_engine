"""Cross-Encoder Reranker using PyTorch.

Adapted from Phase 19, Lesson 66 (Cross-Encoder Reranker).
"""

import sys
import torch
import torch.nn as nn
from typing import List, Tuple
from .chunker import Chunk
from .index import tokenize, stable_hash

VOCAB_SIZE = 8192
PAD_ID = 0
SEP_ID = 1
CLS_ID = 2
SEED = 19660101

def token_to_id(token: str) -> int:
    return 3 + (stable_hash(token) % (VOCAB_SIZE - 3))

def tokenize_pair(query: str, document: str, max_len: int = 96) -> Tuple[List[int], List[int]]:
    q = [token_to_id(t) for t in tokenize(query)]
    d = [token_to_id(t) for t in tokenize(document)]
    ids = [CLS_ID] + q + [SEP_ID] + d + [SEP_ID]
    type_ids = ([0] * (len(q) + 2)) + ([1] * (len(d) + 1))
    
    if len(ids) > max_len:
        ids = ids[:max_len]
        type_ids = type_ids[:max_len]
    else:
        pad = max_len - len(ids)
        ids = ids + [PAD_ID] * pad
        type_ids = type_ids + [0] * pad
    return ids, type_ids


class CrossEncoder(nn.Module):
    def __init__(self, d_model: int = 48, n_heads: int = 4, ff_hidden: int = 96, max_len: int = 96) -> None:
        super().__init__()
        torch.manual_seed(SEED)
        self.token_emb = nn.Embedding(VOCAB_SIZE, d_model, padding_idx=PAD_ID)
        self.type_emb = nn.Embedding(2, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_hidden),
            nn.GELU(),
            nn.Linear(ff_hidden, d_model)
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        self.max_len = max_len

    def forward(self, ids: torch.Tensor, tids: torch.Tensor) -> torch.Tensor:
        b, s = ids.shape
        pos = torch.arange(s, device=ids.device).unsqueeze(0).expand(b, s)
        x = self.token_emb(ids) + self.type_emb(tids) + self.pos_emb(pos)
        mask = (ids == PAD_ID)
        
        a, _ = self.attn(x, x, x, key_padding_mask=mask)
        x = self.ln1(x + a)
        x = self.ln2(x + self.ff(x))
        
        keep = (~mask).unsqueeze(-1).float()
        pooled = (x * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)
        return self.head(pooled).squeeze(-1)


# Triplet training set containing query, document context, and target relevance score
TRAIN_TRIPLES: List[Tuple[str, str, float]] = [
    # Authorization queries
    ("function for centralized auth check",
     "Authorization is centralized in check_permission which evaluates a policy against principal, resource, and action.", 1.0),
    ("function for centralized auth check",
     "A central permission gate inherits roles from the parent group. This document does not describe the authorization implementation; see d4.", 0.1),
    ("function for centralized auth check",
     "Plan for one kilobyte per vector at 256 dimensions.", 0.0),
    ("which document implements authorization",
     "Authorization is centralized in check_permission which evaluates a policy against principal, resource, and action.", 1.0),
    ("which document implements authorization",
     "A central permission gate inherits roles from the parent group. This document does not describe the authorization implementation; see d4.", 0.0),
    # Abort upload queries
    ("what controls the upload abort policy",
     "AbortMultipartOnFail aborts an in-flight S3 multipart upload and decrements the per-bucket retry budget.", 1.0),
    ("what controls the upload abort policy",
     "The abort threshold is configured per bucket at three failed parts. Past that threshold the upload is aborted.", 0.95),
    ("what controls the upload abort policy",
     "Stale records are dropped from the in-memory cache after a TTL. This is unrelated to the upload abort threshold.", 0.1),
    ("what controls the upload abort policy",
     "Long-running jobs accept a cancellation signal that stops the worker.", 0.0),
    ("at what point is a multipart upload aborted",
     "The abort threshold is configured per bucket at three failed parts. Past that threshold the upload is aborted.", 1.0),
    ("at what point is a multipart upload aborted",
     "Stale records are dropped from the in-memory cache after a TTL. This is unrelated to the upload abort threshold.", 0.0),
    # Rank fusion queries
    ("how is rank fusion performed",
     "Production search combines lexical and semantic retrieval through reciprocal rank fusion at k = 60.", 1.0),
    ("how is rank fusion performed",
     "Multiple query results can be combined by simple union or by intersection. Production engines prefer rank fusion; see d6.", 0.1),
    ("how is rank fusion performed",
     "Plan for one kilobyte per vector at 256 dimensions.", 0.0),
    # Long running worker queries
    ("how is a worker cancelled",
     "Long-running jobs accept a cancellation signal that stops the worker and releases the queue slot.", 1.0),
    ("how is a worker cancelled",
     "The worker pool is sized by p95 demand. Long-running workers are recycled when the pool is overprovisioned.", 0.1),
    ("how is a worker cancelled",
     "Authorization is centralized in check_permission.", 0.0),
]


def train_reranker(model: CrossEncoder, triples: List[Tuple[str, str, float]], epochs: int = 80, lr: float = 5e-3) -> List[float]:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    fn = nn.MSELoss()
    ids = []
    tids = []
    labels = []
    
    for q, d, label in triples:
        a, b = tokenize_pair(q, d, max_len=model.max_len)
        ids.append(a)
        tids.append(b)
        labels.append(label)
        
    ids_t = torch.tensor(ids, dtype=torch.long)
    tids_t = torch.tensor(tids, dtype=torch.long)
    labels_t = torch.tensor(labels, dtype=torch.float)
    losses = []
    
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(ids_t, tids_t)
        loss = fn(pred, labels_t)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        
    return losses


def rerank(model: CrossEncoder, query: str, candidates: List[Chunk], top_k: int, overlap_weight: float = 0.3) -> List[Tuple[Chunk, float]]:
    """Reranks retrieved candidate chunks.
    
    Blends the PyTorch CrossEncoder relevance score with a content token overlap bonus
    to ensure robust grading of out-of-distribution queries.
    """
    if not candidates:
        return []
        
    model.eval()
    ids: List[List[int]] = []
    tids: List[List[int]] = []
    
    for c in candidates:
        a, b = tokenize_pair(query, c.text, max_len=model.max_len)
        ids.append(a)
        tids.append(b)
        
    with torch.no_grad():
        ce_scores = model(
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(tids, dtype=torch.long)
        ).tolist()
        
    # Helper to calculate token overlap
    q_tokens = {t for t in tokenize(query) if len(t) > 1}
    blended: List[Tuple[Chunk, float]] = []
    
    for c, ce in zip(candidates, ce_scores):
        c_tokens = {t for t in tokenize(c.text) if len(t) > 1}
        overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
        blended.append((c, ce + overlap_weight * overlap))
        
    blended.sort(key=lambda x: -x[1])
    return blended[:top_k]
