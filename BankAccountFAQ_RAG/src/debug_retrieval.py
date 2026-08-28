from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

query = "What is the minimum balance requirement?"

results = vectorstore.similarity_search_with_score(query, k=10)

print("\n===== RETRIEVED DOCUMENTS =====\n")

for i, (doc, score) in enumerate(results, 1):
    page = doc.metadata.get("page", "Unknown")

    print(f"--- Result {i} ---")
    print(f"Page: {page + 1}")
    print(f"Score: {score}")
    print(doc.page_content[:800])
    print("=" * 70)