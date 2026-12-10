from mcp.server.fastmcp import FastMCP

from app.generation.llm import get_llm
from app.retrieval.vector_store import get_vector_store, search
from app.services.rag_service import answer_question

mcp = FastMCP("velraaj-resume")


@mcp.tool()
def search_resume(query: str, k: int = 4) -> list[dict]:
    """Search Velraaj's resume and return the passages most relevant to the query, with similarity scores."""
    results = search(query, k=min(max(k, 1), 10))
    return [
        {
            "chunk_index": doc.metadata["chunk_index"],
            "score": round(score, 3),
            "text": doc.page_content,
        }
        for doc, score in results
    ]


@mcp.tool()
def ask_resume(question: str) -> dict:
    """Answer a question about Velraaj's background using only the resume. Refuses when the resume does not contain the answer."""
    result = answer_question(question)
    return {"answer": result.text, "sources": result.sources}


if __name__ == "__main__":
    # Load the index and models before accepting requests, as the API does at startup
    get_vector_store()
    get_llm()
    mcp.run()