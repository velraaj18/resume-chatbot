import logging

from fastapi import APIRouter, HTTPException

from app.api.schemas import AskRequest, AskResponse, HealthResponse
from app.services.rag_service import answer_question

logger = logging.getLogger(__name__)
router = APIRouter()

@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")

@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    try:
        result = answer_question(request.question)
    except Exception as exc:
        logger.exception("RAG pipeline failed")
        raise HTTPException(status_code=502, detail="The language model is unavailable") from exc

    return AskResponse(answer=result.text, sources=result.sources)