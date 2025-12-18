# app.py

from document_loader import load_and_split_document
from vector_store import create_vector_store
from tools import create_document_search_tool
from agent import create_agent
from dotenv import load_dotenv
import os

# Load variables from .env file
load_dotenv()

# Verify API Key is loaded
print("API Key Loaded:", bool(os.getenv("OPENAI_API_KEY")))

DOCUMENT_PATH = "data/sample.txt"

# Load and split document
documents = load_and_split_document(DOCUMENT_PATH)

# Create vector store
vector_store = create_vector_store(documents)

# Create retriever
retriever = vector_store.as_retriever()

# Create tools
tools = [create_document_search_tool(retriever)]

# Create agent
agent = create_agent(tools)

print("\n🤖 Personal RAG Agent Ready!")
print("Ask questions or type 'exit' to quit.")

while True:
    query = input("\nYou: ")

    if query.lower() == "exit":
        print("Goodbye 👋")
        break

    response = agent.invoke({"question": query})
    answer = response.get("output", response)
    print(f"🤖 {answer}")
    #print("\nAgent:", response)
