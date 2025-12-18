from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_and_split_document(file_path: str):
    """
    Load a text document and split it into smaller chunks.

    Args:
        file_path (str): Path to the text file.

    Returns:
        list: List of split Document objects.
    """

    # --------------------------------------------------
    # Load document
    # --------------------------------------------------
    loader = TextLoader(
        file_path=file_path,
        encoding="utf-8"
    )
    documents = loader.load()

    # --------------------------------------------------
    # Split document into chunks
    # --------------------------------------------------
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    return splitter.split_documents(documents)
