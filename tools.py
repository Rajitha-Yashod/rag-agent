# tools.py

from langchain.agents import Tool

def create_document_search_tool(retriever):
    """
    Wraps a retriever into a LangChain Tool.

    Args:
        retriever: LangChain retriever instance.

    Returns:
        Tool object for agent use.
    """
    return Tool(
        name="Document Search",
        func=retriever.run,
        description="Use this tool to answer questions based on uploaded documents."
    )
