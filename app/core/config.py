from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict( env_file=".env")

    groq_api_key: str
    llm_model: str = "openai/gpt-oss-20b"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    resume_path: str = "data/resume/resume.pdf"
    chroma_dir: str = "data/chroma"
    retrieval_k: int = 4
    retrieval_min_score: float = 0.20

@lru_cache
def get_settings():
    return Settings()