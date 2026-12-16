"""Shared formatting, identity and validation for policy and query embeddings."""

from hashlib import sha256

import numpy as np

from .privacy import mask_credentials

MODEL = "gemini-embedding-2"
DIM = 768
FORMAT = f"vertex/us/{MODEL}/{DIM}/v1"
HOST = "aiplatform.us.rep.googleapis.com"


def passage_input(doc: dict, passage: dict) -> str:
    title = " ".join(mask_credentials(f"{doc['code'] or ''} {doc['title'] or ''}").split())
    return f"title: {title} | text: {' '.join(mask_credentials(passage['text']).split())}"


def query_input(query: str) -> str:
    return f"task: search result | query: {' '.join(mask_credentials(query).split())}"


def vector_key(text: str) -> str:
    return sha256(f"{FORMAT}\n{text}".encode()).hexdigest()


def unit_vector(values: list) -> np.ndarray:
    vector = np.asarray(values, dtype="<f4")
    if vector.shape != (DIM,):
        raise ValueError("Unexpected embedding dimension")
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid embedding norm")
    return vector / norm
