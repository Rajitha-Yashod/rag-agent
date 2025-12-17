# agent.py

from langchain.agents import initialize_agent
from langchain.chat_models import ChatOpenAI

def create_agent(tools):
    """
    Initialize a LangChain agent with the given tools.

    Args:
        tools (list): List of LangChain Tool objects.

    Returns:
        Initialized agent instance.
    """
    llm = ChatOpenAI(temperature=0)
    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent="zero-shot-react-description",
        verbose=True
    )
    return agent
