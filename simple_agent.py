from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage


def main() -> None:
    llm = ChatOllama(model="gemma3", temperature=1)
    response = llm.invoke([
        HumanMessage(content="What is a node in LangGraph?"),
        SystemMessage(content="You are a python AI ML Engineer.")
        ])
    print(response.content)


if __name__ == "__main__":
    main()
