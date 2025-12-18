# from langchain_community.vectorstores import FAISS
# from langchain_openai import OpenAIEmbeddings


# def create_vector_store(documents):
#     """
#     Create a FAISS vector store from document chunks.

#     Args:
#         documents (list): List of split Document objects.

#     Returns:
#         FAISS: FAISS vector store instance.
#     """

#     # --------------------------------------------------
#     # Initialize embeddings
#     # --------------------------------------------------
#     embeddings = OpenAIEmbeddings()

#     # --------------------------------------------------
#     # Create FAISS vector store
#     # --------------------------------------------------
#     vector_store = FAISS.from_documents(
#         documents=documents,
#         embedding=embeddings
#     )

#     return vector_store



from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


def create_vector_store(documents):
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    vector_store = FAISS.from_documents(
        documents=documents,
        embedding=embeddings
    )

    return vector_store
