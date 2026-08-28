import os
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("Please put your Groq API key in the .env file.")

docs = []
folder = "documents"

for name in os.listdir(folder):
    path = os.path.join(folder, name)

    if name.lower().endswith((".txt", ".md")):
        with open(path, "r", encoding="utf-8") as f:
            docs.append(
                Document(
                    page_content=f.read(),
                    metadata={"source": name}
                )
            )

if not docs:
    raise ValueError("No documents found in the documents folder.")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.from_documents(docs, embeddings)
db.save_local("faiss_index")

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

retriever = db.as_retriever(search_kwargs={"k": 3})

print("\nUNIT 3 LAB EXERCISE - RAG AI ASSISTANT")
print("Semantic Search + FAISS + RAG + Groq")
print("Type 'exit' to stop.\n")

while True:
    question = input("You: ").strip()

    if question.lower() == "exit":
        break

    if not question:
        continue

    documents = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in documents
    )

    prompt = f"""
Answer the question using only the following context.

Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)

    print("\nAssistant:", response.content)

    sources = {
        doc.metadata.get("source", "unknown")
        for doc in documents
    }

    print("Sources:", ", ".join(sources), "\n")