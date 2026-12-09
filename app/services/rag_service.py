from dataclasses import dataclass

from langchain_core.output_parsers import StrOutputParser

from app.core.config import get_settings
from app.generation.llm import get_llm
from app.generation.prompts import RAG_PROMPT
from app.retrieval.vector_store import search

NO_ANSWER = "I don't have that information in the resume."


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[int]


def answer_question(question: str) -> Answer:
    settings = get_settings()
    results = search(question, k=settings.retrieval_k)

    relevant = [
        (doc, score)
        for doc, score in results
        if score >= settings.retrieval_min_score
    ]

    # Guard: if nothing relevant was found, skip the LLM entirely
    if not relevant:
        return Answer(text=NO_ANSWER, sources=[])

    context = "\n\n---\n\n".join(doc.page_content for doc, _ in relevant)
    chain = RAG_PROMPT | get_llm() | StrOutputParser()
    text = chain.invoke({"context": context, "question": question})

    return Answer(
        text=text.strip(),
        sources=[doc.metadata["chunk_index"] for doc, _ in relevant],
    )