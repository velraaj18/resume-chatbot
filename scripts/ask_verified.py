import sys
import time

from app.services.rag_service import answer_question
from app.agents.verified_answer import verified_answer


def main() -> None:
    question = " ".join(sys.argv[1:]) or "What projects have you built?"

    start = time.perf_counter()
    fast = answer_question(question)
    fast_seconds = time.perf_counter() - start

    start = time.perf_counter()
    checked = verified_answer(question)
    checked_seconds = time.perf_counter() - start

    print(f"Question: {question}\n")
    print(f"FAST ({fast_seconds:.1f}s, 1 LLM call):\n{fast.text}\n")
    print(f"VERIFIED ({checked_seconds:.1f}s, 3 agents):\n{checked}")


if __name__ == "__main__":
    main()