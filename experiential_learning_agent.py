from dataclasses import dataclass, field

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage


@dataclass
class Experience:
    prompt: str
    response: str
    feedback: str


@dataclass
class ExperienceMemory:
    items: list[Experience] = field(default_factory=list)

    def add(self, prompt: str, response: str, feedback: str) -> None:
        self.items.append(Experience(prompt, response, feedback))

    def summary(self) -> str:
        if not self.items:
            return "No prior experience."
        lines = []
        for idx, item in enumerate(self.items, start=1):
            lines.append(
                f"{idx}) Prompt: {item.prompt}\n"
                f"   Response: {item.response}\n"
                f"   Feedback: {item.feedback}"
            )
        return "\n".join(lines)


def generate_with_experience(
    llm: ChatOllama, task: str, memory: ExperienceMemory
) -> str:
    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a helpful assistant. Use past feedback to improve."
                )
            ),
            HumanMessage(
                content=(
                    "Task:\n"
                    f"{task}\n\n"
                    "Past experience:\n"
                    f"{memory.summary()}\n"
                )
            ),
        ]
    )
    return response.content.strip()


def simulated_feedback(answer: str) -> str:
    # Simple heuristic feedback for demo purposes.
    if len(answer.split()) < 40:
        return "Too short; add one concrete example."
    if "example" not in answer.lower():
        return "Missing an explicit example; include one."
    return "Good structure and clarity. Keep this style."


def main() -> None:
    llm = ChatOllama(model="gemma3", temperature=0.4)
    memory = ExperienceMemory()

    task = (
        "Explain experiential learning in plain language and include one example."
    )
    rounds = 3

    answer = ""
    for i in range(rounds):
        answer = generate_with_experience(llm, task, memory)
        feedback = simulated_feedback(answer)
        memory.add(task, answer, feedback)
        print(f"\n--- Round {i + 1} Answer ---")
        print(answer)
        print(f"\n--- Round {i + 1} Feedback ---")
        print(feedback)

    print("\n--- Final Answer ---")
    print(answer)
    print("\n--- Experience Memory ---")
    print(memory.summary())


if __name__ == "__main__":
    main()
