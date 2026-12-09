import sys

from app.services.rag_service import answer_question


def main() -> None:
    question = " ".join(sys.argv[1:]) or "What projects have you built?"
    result = answer_question(question)
    print(result.text)
    print(f"\n(sources: chunks {result.sources})")


if __name__ == "__main__":
    main()