from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader


def load_resume(path: str) -> str:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Resume not found at: {file_path.resolve()}")
    if file_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, got: {file_path.suffix}")

    pages = PyPDFLoader(str(file_path)).load()
    return "\n".join(page.page_content for page in pages if page.page_content.strip())