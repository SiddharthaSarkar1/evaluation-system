import rag.tools as t1
from rag.prompts import system_agent_prompt
from rag.objects import Answer
from rag.tools import collecting_info

from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain.messages import HumanMessage

ollama_remote_base_url = "https://reentry-subject-mannish.ngrok-free.dev"

llm = ChatOllama(
    model="qwen3.5:9b", 
    temperature=0,
    base_url=ollama_remote_base_url
)

llm2 = ChatOllama(
    model="gemma4:latest",
    temperature=0,
    base_url=ollama_remote_base_url
)

llm3 = ChatOllama(
    model="deepseek-r1:14b",
    temperature=0,
    base_url=ollama_remote_base_url
)

agent = create_agent(
    model=llm,
    tools=[collecting_info],
    system_prompt=system_agent_prompt,
    response_format=Answer,
)

def ask(question) -> dict:
    """
    Answer user's question about the pdf
    """

    t1.last_retrieved_context = []

    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content=question
                )
            ]
        }
    )

    print(result)
    structured_response = result.get("structured_response")

    if structured_response is None:
        return {
            "answer": "Agent failed to return a structured response.",
            "context": [],
        }

    return{
        "answer": structured_response.answer,
        "context": structured_response.context,
    }


# Test
# print(ask("What is the diet of Penguins according to data?"))
