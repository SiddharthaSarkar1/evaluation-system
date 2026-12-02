from dotenv import load_dotenv
from .file_reader import extract_paragraphs
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings

load_dotenv()

ollama_remote_base_url = "https://reentry-subject-mannish.ngrok-free.dev"

# 1. Initialize the embedding model
embedding = OllamaEmbeddings(
    model="mxbai-embed-large:latest",
    base_url=ollama_remote_base_url, 
)

vector_store = InMemoryVectorStore(embedding)

chunks = extract_paragraphs("pdfs/penguins_data.pdf")
vector_store.add_texts(texts=chunks)
print(f"indexed {len(chunks)} chunks")
