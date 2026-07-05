"""Recursive text chunker.

Adapted from Phase 19, Lesson 64 (Chunking Strategies, Compared).
"""

from dataclasses import dataclass
from typing import List

DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ")

@dataclass
class Chunk:
    doc_id: str
    chunk_index: int
    text: str
    allowed_roles: List[str]  # Added for Role-Based Access Control (RBAC)

    def anchor(self) -> str:
        return f"{self.doc_id}:{self.chunk_index}"


def _recursive_split(text: str, separators: tuple, target_size: int) -> List[str]:
    if len(text) <= target_size or not separators:
        return [text] if text else []
    
    sep = separators[0]
    rest = separators[1:]
    
    if sep not in text:
        return _recursive_split(text, rest, target_size)
    
    parts = text.split(sep)
    pieces = []
    
    for p in parts:
        if not p:
            continue
        if len(p) <= target_size:
            pieces.append(p)
        else:
            pieces.extend(_recursive_split(p, rest, target_size))
            
    # Combine adjacent pieces that together fit in the target size
    packed = []
    for p in pieces:
        if packed and len(packed[-1]) + len(sep) + len(p) <= target_size:
            packed[-1] = packed[-1] + sep + p
        else:
            packed.append(p)
            
    return packed


class Chunker:
    def __init__(self, target_size: int = 400, separators: tuple = DEFAULT_SEPARATORS):
        self.target_size = target_size
        self.separators = separators

    def chunk(self, doc_id: str, text: str, allowed_roles: List[str] = None) -> List[Chunk]:
        """Split a document into chunks. Default access to all if no roles provided."""
        roles = allowed_roles if allowed_roles is not None else ["public"]
        pieces = _recursive_split(text, self.separators, self.target_size)
        return [
            Chunk(doc_id=doc_id, chunk_index=i, text=p.strip(), allowed_roles=roles)
            for i, p in enumerate(pieces)
            if p.strip()
        ]
