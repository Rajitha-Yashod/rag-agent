from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI


def create_agent(tools):
    """
    Initialize a simple RAG chain with retrieval capabilities.

    Args:
        tools (list): List of LangChain Tool objects.

    Returns:
        Runnable chain instance.
    """

    # --------------------------------------------------
    # Initialize LLM
    # --------------------------------------------------
    llm = ChatOpenAI(
        temperature=0,
        model="gpt-3.5-turbo"
    )

    # --------------------------------------------------
    # Extract retriever tool
    # --------------------------------------------------
    retriever_tool = tools[0]

    # --------------------------------------------------
    # Prompt template
    # --------------------------------------------------
    prompt = ChatPromptTemplate.from_template(
        """
        Use the following context to answer the question.

        Context:
        {context}

        Question:
        {question}

        Answer:
        """
    )

    # --------------------------------------------------
    # Document retrieval logic
    # --------------------------------------------------
    def retrieve_docs(input_dict):
        query = input_dict["question"]
        docs = retriever_tool.func(query)

        return "\n\n".join(
            doc.page_content for doc in docs
        )

    # --------------------------------------------------
    # Build RAG chain
    # --------------------------------------------------
    chain = (
        {
            "context": retrieve_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain
