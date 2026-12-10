from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root: app/core/config.py -> app/core -> app -> project root
ROOT = Path(__file__).resolve().parents[2]

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    groq_api_key: str
    llm_model: str = "openai/gpt-oss-20b"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    resume_path: str = str(ROOT / "data" / "resume" / "resume.pdf")
    chroma_dir: str = str(ROOT / "data" / "chroma")
    retrieval_k: int = 4
    retrieval_min_score: float = 0.20

@lru_cache
def get_settings():
    return Settings()