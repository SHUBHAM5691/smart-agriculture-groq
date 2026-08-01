from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from utils.config import settings

KNOWLEDGE_PATH = Path(__file__).resolve().parent.parent / "data" / "agriculture_knowledge.txt"


@lru_cache(maxsize=1)
def load_chunks() -> list[dict]:
    text = KNOWLEDGE_PATH.read_text(encoding="utf-8")
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""],
    ).split_text(text)
    return [{"content": chunk, "source": str(KNOWLEDGE_PATH)} for chunk in chunks]


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(settings.embedding_model)


@lru_cache(maxsize=1)
def get_vector_index() -> faiss.IndexFlatIP:
    embeddings = get_embedding_model().encode(
        [chunk["content"] for chunk in load_chunks()],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def semantic_search(query: str, limit: int) -> list[tuple[int, float]]:
    query_embedding = get_embedding_model().encode(
        [query], normalize_embeddings=True, convert_to_numpy=True
    ).astype(np.float32)
    scores, indices = get_vector_index().search(query_embedding, limit)
    return [
        (int(index), float(score))
        for index, score in zip(indices[0], scores[0])
        if index >= 0
    ]
