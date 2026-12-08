from app.core.config import get_settings
from app.ingestion.chunker import chunk_resume
from app.ingestion.loader import load_resume

def main() -> None:
    settings = get_settings()
    text = load_resume(settings.resume_path)
    documents = chunk_resume(text)

    print(f"Total chunks: {len(documents)}\n")
    for doc in documents:
        preview = doc.page_content[:70].replace("\n", " / ")
        print(f"[{doc.metadata['chunk_index']}] {len(doc.page_content)} chars")
        print(f"    {preview}")


if __name__ == "__main__":
    main()