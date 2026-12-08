from app.core.config import get_settings
from app.ingestion.chunker import chunk_resume
from app.ingestion.loader import load_resume
from app.retrieval.vector_store import index_documents


def main() -> None:
    settings = get_settings()
    text = load_resume(settings.resume_path)
    documents = chunk_resume(text)
    count = index_documents(documents)
    print(f"Indexed {count} chunks from {settings.resume_path}")


if __name__ == "__main__":
    main()