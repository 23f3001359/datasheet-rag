
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. Load all PDF documents

documents = []

for path in Path("documents").glob("*.pdf"):
    loader = PyPDFLoader(str(path))
    print(f"Extracting contents from: {path}")
    documents.extend(loader.load())

if not documents:
    raise ValueError("No PDF documents found.")

print("Pages loaded:", len(documents))

# 2. Split documents into chunks

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)

print("Chunks created:", len(chunks))

# 3. Initialize embedding model

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. Connect to ChromaDB

vectorstore = Chroma(
    collection_name="datasheets",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# Reset the collection to avoid duplicate chunks

vectorstore.reset_collection()

# 5. Store document chunks and embeddings

vectorstore.add_documents(chunks)

print("Indexing completed successfully.")
