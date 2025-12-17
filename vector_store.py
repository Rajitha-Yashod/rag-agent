# vector_store.py

from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings

def create_vector_store(documents):
    """
    Create a FAISS vector store from a list of documents.

    Args:
        documents (list): List of document chunks.

    Returns:
        FAISS vector store instance.
    """
    embeddings = OpenAIEmbeddings()
    vector_store = FAISS.from_documents(documents, embeddings)
    return vector_store
