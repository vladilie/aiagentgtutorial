from langchain_ollama import ChatOllama
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain_classic import hub

# 1. Setup the Model
llm = ChatOllama(
    model="ebdm/gemma3-enhanced:12b",
    temperature=0, # Lower temperature is better for tool accuracy
)

# 2. Configure the Wikipedia Tool
api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=2000)
wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)
tools = [wiki_tool]

# 3. Get a ReAct Prompt Template
# This tells the LLM exactly how to use the tools (Thought/Action/Observation)
prompt = hub.pull("hwchase17/react")

# 4. Create the Agent Logic
agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)

# 5. Create the Executor (The "Engine")
agent_executor = AgentExecutor(
    agent=agent, 
    tools=tools, 
    verbose=True, # Set to True to see the "Thinking" process
    handle_parsing_errors=True
)

# 6. Run the Query
input_text = "Who is Buzz Aldrin and what was his role in the Apollo 11 mission?"
response = agent_executor.invoke({"input": input_text})

print("\n--- Final Answer ---")
print(response["output"])
