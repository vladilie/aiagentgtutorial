from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage


def generate_answer(llm: ChatOllama, question: str, reflection: str | None) -> str:
    reflection_text = reflection or "None."
    response = llm.invoke(
        [
            SystemMessage(content="You are a helpful, concise assistant."),
            HumanMessage(
                content=(
                    "Answer the question clearly and accurately.\n"
                    f"Question: {question}\n"
                    f"Reflection (critic feedback): {reflection_text}\n"
                )
            ),
        ]
    )
    return response.content.strip()


def reflect_on_answer(llm: ChatOllama, question: str, answer: str) -> str:
    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a strict reviewer. Find issues, gaps, or improvements."
                    " If the answer is solid, reply with 'LGTM' only."
                )
            ),
            HumanMessage(
                content=(
                    "Review the answer for factuality, completeness, and clarity.\n"
                    f"Question: {question}\n"
                    f"Answer: {answer}\n"
                )
            ),
        ]
    )
    return response.content.strip()


def main() -> None:
    llm = ChatOllama(model="gemma3", temperature=0.3)
    question = "Explain reflexion learning in one paragraph and give one simple example."

    reflection: str | None = None
    answer = ""
    max_iters = 5

    for i in range(max_iters):
        answer = generate_answer(llm, question, reflection)
        reflection = reflect_on_answer(llm, question, answer)
        print(f"\n--- Iteration {i+1} Answer ---")
        print(answer)
        print(f"\n--- Iteration {i+1} Reflection ---")
        print(reflection)
        if reflection.strip().upper().endswith("LGTM"):
            break

if __name__ == "__main__":
    main()
