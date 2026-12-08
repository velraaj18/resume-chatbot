import sys

from app.retrieval.vector_store import search


def main() -> None:
    query = " ".join(sys.argv[1:]) or "What projects have you built?"
    results = search(query, k=3)

    print(f"Query: {query}\n")
    for doc, score in results:
        preview = doc.page_content[:90].replace("\n", " / ")
        print(f"score={score:.3f} | chunk {doc.metadata['chunk_index']} | {preview}")


if __name__ == "__main__":
    main()