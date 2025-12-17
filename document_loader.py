# document_loader.py

from langchain.document_loaders.text import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

def load_and_split_document(file_path):
    """
    Loads a text document and splits it into smaller chunks.

    Args:
        file_path (str): Path to the text file.

    Returns:
        List of document chunks.
    """
    # Load the document
    loader = TextLoader(file_path, encoding='utf-8')
    documents = loader.load()

    # Split document into smaller chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    split_docs = text_splitter.split_documents(documents)

    return split_docs
