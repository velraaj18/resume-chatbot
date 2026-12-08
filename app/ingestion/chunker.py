from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_resume(text: str, chunk_size: int = 300, overlap: int = 100) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )
    pieces = splitter.split_text(text)

    return [
        Document(page_content=piece, metadata={"chunk_index": i})
        for i, piece in enumerate(pieces)
    ]