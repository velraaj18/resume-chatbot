from crewai.tools import tool

from app.core.config import get_settings
from app.retrieval.vector_store import search


@tool("search_resume")
def search_resume(query: str) -> str:
    """Search Velraaj's resume for passages relevant to the query. Use short, specific queries such as 'backend technologies' or 'education'. Returns numbered passages with chunk ids, or NO_EVIDENCE if nothing relevant is found."""
    settings = get_settings()
    results = [
        (doc, score)
        for doc, score in search(query, k=settings.retrieval_k)
        if score >= settings.retrieval_min_score
    ]

    if not results:
        return "NO_EVIDENCE: nothing relevant was found in the resume for this query."

    return "\n\n".join(
        f"[chunk {doc.metadata['chunk_index']}]\n{doc.page_content}"
        for doc, _ in results
    )