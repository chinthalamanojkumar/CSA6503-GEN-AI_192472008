import os
import chromadb
from sentence_transformers import SentenceTransformer
import ollama

# -----------------------------------------
# 1. Load embedding model
# -----------------------------------------

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# -----------------------------------------
# 2. Create ChromaDB
# -----------------------------------------

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name="engineering_documents"
)

# -----------------------------------------
# 3. Read engineering document
# -----------------------------------------

file_path = "./documents/engineering_notes.txt"

with open(file_path, "r", encoding="utf-8") as file:
    text = file.read()

# -----------------------------------------
# 4. Split document into chunks
# -----------------------------------------

chunk_size = 500

chunks = [
    text[i:i + chunk_size]
    for i in range(0, len(text), chunk_size)
]

print("Number of chunks:", len(chunks))

# -----------------------------------------
# 5. Generate embeddings and store
# -----------------------------------------

print("Creating embeddings...")

embeddings = embedding_model.encode(
    chunks
).tolist()

ids = [
    f"chunk_{i}"
    for i in range(len(chunks))
]

collection.upsert(
    ids=ids,
    documents=chunks,
    embeddings=embeddings
)

print("Documents stored in ChromaDB.")

# -----------------------------------------
# 6. Ask technical question
# -----------------------------------------

question = input(
    "\nEnter your engineering question: "
)

# -----------------------------------------
# 7. Convert question to embedding
# -----------------------------------------

question_embedding = embedding_model.encode(
    [question]
).tolist()

# -----------------------------------------
# 8. Retrieve relevant documents
# -----------------------------------------

results = collection.query(
    query_embeddings=question_embedding,
    n_results=3
)

retrieved_chunks = results["documents"][0]

context = "\n\n".join(retrieved_chunks)

# -----------------------------------------
# 9. Generate answer using Ollama
# -----------------------------------------

prompt = f"""
You are an engineering assistant.

Answer the question using ONLY the provided
engineering information.

If the information is not available, say:
"The information is not available in the document."

Engineering information:
{context}

Question:
{question}

Provide a clear and technically correct answer.
"""

print("\nGenerating answer using Llama 3.2...")

response = ollama.chat(
    model="llama3.2",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

# -----------------------------------------
# 10. Display results
# -----------------------------------------

print("\n========================================")
print("RETRIEVED INFORMATION")
print("========================================")

for i, chunk in enumerate(retrieved_chunks):
    print(f"\n--- Chunk {i + 1} ---")
    print(chunk)

print("\n========================================")
print("FINAL ANSWER")
print("========================================")

print(response["message"]["content"])