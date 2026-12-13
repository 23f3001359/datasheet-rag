from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    collection_name="datasheets",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

retriever = vectorstore.as_retriever(
    search_kwargs = {"k":3}
)

docs = retriever.invoke(
    "whats the safe operating range of voltage?"
)

for doc in docs:
    print(doc.page_content)
    print("Source:", doc.metadata)
    print()