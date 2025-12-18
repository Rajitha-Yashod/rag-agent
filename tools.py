# from langchain_core.tools import Tool

from langchain_core.tools import Tool


def create_document_search_tool(retriever):
    """
    Create a tool for document search using a retriever.
    """

    return Tool(
        name="document_search",
        description="Search through the document to find relevant information.",
        func=retriever.invoke,
    )
