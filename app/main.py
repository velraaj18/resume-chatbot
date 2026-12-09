import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.generation.llm import get_llm
from app.retrieval.vector_store import get_vector_store

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at startup: load the embedding model, open the index, create the LLM client
    get_vector_store()
    get_llm()
    logger.info("Resume index and models loaded")
    yield

app = FastAPI(
    title="Resume Chatbot",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)