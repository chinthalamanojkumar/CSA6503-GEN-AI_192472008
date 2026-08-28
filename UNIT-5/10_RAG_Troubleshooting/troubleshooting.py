import chromadb
from sentence_transformers import SentenceTransformer
import ollama

print("==============================================")
print("   LOCAL RAG ENGINEERING TROUBLESHOOTING")
print("==============================================")

# -----------------------------------------
# 1. Load embedding model
# -----------------------------------------

print("\nLoading embedding model...")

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
    name="troubleshooting_documents"
)

# -----------------------------------------
# 3. Read technical document
# -----------------------------------------

file_path = "./documents/troubleshooting_notes.txt"

with open(file_path, "r", encoding="utf-8") as file:
    text = file.read()

# -----------------------------------------
# 4. Split document into chunks
# -----------------------------------------

chunk_size = 600

chunks = [
    text[i:i + chunk_size]
    for i in range(0, len(text), chunk_size)
]

print("Number of document chunks:", len(chunks))

# -----------------------------------------
# 5. Generate embeddings
# -----------------------------------------

print("Creating document embeddings...")

embeddings = embedding_model.encode(
    chunks
).tolist()

ids = [
    f"trouble_chunk_{i}"
    for i in range(len(chunks))
]

collection.upsert(
    ids=ids,
    documents=chunks,
    embeddings=embeddings
)

print("Technical documents stored in ChromaDB.")

# -----------------------------------------
# 6. Get user problem
# -----------------------------------------

problem = input(
    "\nDescribe the engineering problem: "
)

# -----------------------------------------
# 7. Create problem embedding
# -----------------------------------------

problem_embedding = embedding_model.encode(
    [problem]
).tolist()

# -----------------------------------------
# 8. Retrieve relevant information
# -----------------------------------------

results = collection.query(
    query_embeddings=problem_embedding,
    n_results=3
)

retrieved_chunks = results["documents"][0]

context = "\n\n".join(retrieved_chunks)

# -----------------------------------------
# 9. Generate troubleshooting solution
# -----------------------------------------

prompt = f"""
You are an engineering troubleshooting assistant.

Use ONLY the information provided in the
technical reference below.

Provide a clear step-by-step troubleshooting
recommendation.

Do not invent technical information.

If the problem is not covered by the reference,
say:

"The problem is not covered in the available
technical document."

Technical reference:
{context}

Engineering problem:
{problem}

Format the response as:

Problem:
Brief description

Possible Causes:
- Cause 1
- Cause 2
- Cause 3

Step-by-Step Troubleshooting:
1. Step one
2. Step two
3. Step three

Safety Note:
Mention that appropriate safety procedures
and qualified personnel should be used.
"""

print("\nGenerating troubleshooting recommendation...")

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
# 10. Display retrieved information
# -----------------------------------------

print("\n==============================================")
print("RETRIEVED TECHNICAL INFORMATION")
print("==============================================")

for i, chunk in enumerate(retrieved_chunks):
    print(f"\n--- Retrieved Chunk {i + 1} ---")
    print(chunk)

# -----------------------------------------
# 11. Display final recommendation
# -----------------------------------------

print("\n==============================================")
print("TROUBLESHOOTING RECOMMENDATION")
print("==============================================")

print(response["message"]["content"])

print("\n==============================================")
print("RAG TROUBLESHOOTING COMPLETED")
print("==============================================")