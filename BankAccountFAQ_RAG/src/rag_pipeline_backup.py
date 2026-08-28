import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found in .env file")


# --------------------------------------------------
# 2. Load embedding model
# --------------------------------------------------

print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")


# --------------------------------------------------
# 3. Load ChromaDB
# --------------------------------------------------

vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

print("ChromaDB loaded successfully!")


# --------------------------------------------------
# 4. Create retriever
# --------------------------------------------------

# Retrieve 8 chunks instead of 4
# This improves recall for questions such as MAB
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 8}
)


# --------------------------------------------------
# 5. Create Groq LLM
# --------------------------------------------------

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)


# --------------------------------------------------
# 6. RAG function
# --------------------------------------------------

def ask_question(question):

    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return (
            "The available SBI documents do not provide "
            "enough information to answer this. "
            "Please contact your SBI branch for assistance."
        ), []


    # --------------------------------------------------
    # Build context
    # --------------------------------------------------

    context_parts = []

    for doc in retrieved_docs:

        page = doc.metadata.get("page", "Unknown")

        if isinstance(page, int):
            display_page = page + 1
        else:
            display_page = page

        context_parts.append(
            f"[SBI PDF Page {display_page}]\n"
            f"{doc.page_content}"
        )

    context = "\n\n".join(context_parts)


    # --------------------------------------------------
    # Prompt
    # --------------------------------------------------

    prompt = f"""
You are an SBI Bank Service Charges FAQ Assistant.

You MUST answer the user's question using ONLY the
retrieved SBI PDF context below.

IMPORTANT:

- Carefully read ALL retrieved context.
- If the answer appears anywhere in the context,
  use it.
- Do NOT say information is unavailable when the
  information is present in the context.
- Do NOT use outside knowledge.
- Do NOT invent information.
- Preserve exact ₹ amounts and MAB values.
- If several account variants are shown, list them.
- For MAB questions, look specifically for the words
  "Monthly Average Balance", "MAB", and "AMB".
- The PDF may contain information across several pages.

FALLBACK RULE:

Only use this fallback if the retrieved context truly
contains no information relevant to the question:

"The available SBI documents do not provide enough
information to answer this. Please contact your SBI
branch for assistance."

========================================
RETRIEVED SBI PDF CONTEXT
========================================

{context}

========================================
USER QUESTION
========================================

{question}

========================================
ANSWER
========================================
"""

    response = llm.invoke(prompt)

    return response.content, retrieved_docs


# --------------------------------------------------
# 7. Interactive system
# --------------------------------------------------

print("\n======================================")
print(" SBI BANK ACCOUNT FAQ ASSISTANT")
print("======================================")

print("\nType 'exit' to stop.\n")


while True:

    question = input("Ask your question: ").strip()


    if question.lower() == "exit":

        print("\nGoodbye!")

        break


    answer, documents = ask_question(question)


    # --------------------------------------------------
    # Display answer
    # --------------------------------------------------

    print("\nAnswer:")
    print(answer)


    # --------------------------------------------------
    # Display sources
    # --------------------------------------------------

    if documents:

        print("\nSources used:")

        pages = set()

        for doc in documents:

            page = doc.metadata.get("page", "Unknown")

            if isinstance(page, int):
                pages.add(page + 1)
            else:
                pages.add(page)

        for page in sorted(pages, key=str):

            print(
                f"- SBI Service Charges PDF — Page {page}"
            )


    print("\n" + "=" * 50)