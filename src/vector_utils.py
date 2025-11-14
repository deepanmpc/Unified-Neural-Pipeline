# src/vector_utils.py
import faiss
import numpy as np
import pickle
from sklearn.preprocessing import normalize

def build_faiss_index(embeddings: np.ndarray, metric="cosine"):
    """
    embeddings: shape (N, D)
    metric: "cosine" or "l2"
    """
    embeddings = embeddings.astype('float32')
    if metric == "cosine":
        # Normalize to unit length and use inner product
        faiss.normalize_L2(embeddings)
        index = faiss.IndexFlatIP(embeddings.shape[1])
    else:
        index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index

def search_faiss(index, queries: np.ndarray, topk=5, metric="cosine"):
    q = queries.astype('float32')
    if metric == "cosine":
        faiss.normalize_L2(q)
    D, I = index.search(q, topk)
    return I, D