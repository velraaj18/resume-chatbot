from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.core.config import get_settings
from app.retrieval.embeddings import get_embeddings
from functools import lru_cache

COLLECTION_NAME = "resume"

@lru_cache
def get_vector_store() -> Chroma:
    settings = get_settings()
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_dir,
        collection_metadata={"hnsw:space": "cosine"},
    )


def index_documents(documents: list[Document]) -> int:
    store = get_vector_store()

    # Full rebuild: remove old chunks so a shorter resume leaves no stale entries
    existing_ids = store.get()["ids"]
    if existing_ids:
        store.delete(ids=existing_ids)

    ids = [f"chunk-{doc.metadata['chunk_index']}" for doc in documents]
    store.add_documents(documents, ids=ids)
    return len(documents)


def search(query: str, k: int = 4) -> list[tuple[Document, float]]:
    return get_vector_store().similarity_search_with_relevance_scores(query, k=k)