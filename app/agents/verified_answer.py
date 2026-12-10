from crewai import LLM, Agent, Crew, Process, Task

from app.agents.tools import search_resume
from app.core.config import get_settings

NO_ANSWER = "I don't have that information in the resume."


def _build_llm() -> LLM:
    settings = get_settings()
    # The "groq/" prefix tells CrewAI to route this model through Groq
    return LLM(
        model=f"groq/{settings.llm_model}",
        api_key=settings.groq_api_key,
        temperature=0,
    )


def _build_crew() -> Crew:
    llm = _build_llm()

    researcher = Agent(
        role="Resume Researcher",
        goal="Find the resume passages that bear on the question.",
        backstory="You search a candidate's resume and report only what the text says.",
        tools=[search_resume],
        llm=llm,
        allow_delegation=False,
    )

    writer = Agent(
        role="Answer Writer",
        goal="Write a short, accurate answer using only the research evidence.",
        backstory="You write concise answers about a candidate and never add facts that are not in the evidence.",
        llm=llm,
        allow_delegation=False,
    )

    reviewer = Agent(
        role="Fact Checker",
        goal="Make sure every claim in the draft is supported by the evidence.",
        backstory="You are strict. You remove or correct any claim the evidence does not support.",
        llm=llm,
        allow_delegation=False,
    )

    research_task = Task(
        description=(
            "Find resume evidence for this question: {question}\n"
            "Search with short, specific queries. Report the passages you find, "
            "with their chunk ids. If nothing relevant exists, report NO_EVIDENCE."
        ),
        expected_output="Numbered evidence passages with chunk ids, or NO_EVIDENCE.",
        agent=researcher,
    )

    write_task = Task(
        description=(
            "Answer this question: {question}\n"
            "Use only the evidence from the research task. If the evidence is NO_EVIDENCE, "
            f"reply exactly: {NO_ANSWER}. Refer to Velraaj in the third person. Do not use 'I'."
        ),
        expected_output="A short answer of one to three sentences, or the exact refusal sentence.",
        agent=writer,
        context=[research_task],
    )

    review_task = Task(
        description=(
            "You are given a draft answer and research evidence from the resume.\n"
            "Compare each claim in the draft with the evidence.\n"
            "- If every claim is supported by the evidence, return the draft unchanged.\n"
            "- If a claim is not supported, delete that claim and keep the rest.\n"
            "- Never reject a draft that the evidence supports.\n"
            "- Refer to Velraaj in the third person. Do not use 'I'.\n"
            "Return only the final answer text, with no commentary about the check."
        ),
        expected_output="The final answer text only.",
        agent=reviewer,
        context=[research_task, write_task],
    )

    return Crew(
        agents=[researcher, writer, reviewer],
        tasks=[research_task, write_task, review_task],
        process=Process.sequential,
        verbose=False,
    )


def verified_answer(question: str) -> str:
    crew = _build_crew()
    result = crew.kickoff(inputs={"question": question})
    return result.raw.strip()