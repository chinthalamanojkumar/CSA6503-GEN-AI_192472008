from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ==========================================
# STEP 1: Load the embedding model
# ==========================================

print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")


# ==========================================
# STEP 2: Connect to existing Chroma database
# ==========================================

print("\nConnecting to Chroma database...")

vectorstore = Chroma(
    persist_directory="chroma_db",
    collection_name="sbi_service_charges",
    embedding_function=embeddings
)

print("Connected to Chroma database successfully!")


# ==========================================
# STEP 3: Ask a test question
# ==========================================

question = "What charges apply for non-maintenance of Monthly Average Balance?"

print("\nQuestion:")
print(question)


# ==========================================
# STEP 4: Retrieve top 4 relevant chunks
# ==========================================

results = vectorstore.similarity_search(
    question,
    k=4
)


# ==========================================
# STEP 5: Display results
# ==========================================

print("\nNumber of retrieved chunks:", len(results))

print("\n========== RETRIEVED CHUNKS ==========")

for i, result in enumerate(results, start=1):

    page = result.metadata.get("page", "Unknown")

    print(f"\n--- Result {i} ---")
    print("Page:", page)

    print("Content:")
    print(result.page_content[:800])

    print("=" * 60)