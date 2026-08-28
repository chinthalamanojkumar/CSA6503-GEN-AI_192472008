import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ============================================================
# 1. LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise ValueError(
        "GROQ_API_KEY not found. Check your .env file."
    )


# ============================================================
# 2. LOAD EMBEDDING MODEL
# ============================================================

print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")


# ============================================================
# 3. LOAD CHROMADB
# ============================================================

vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

print("ChromaDB loaded successfully!")


# ============================================================
# 4. FALLBACK MESSAGE
# ============================================================

FALLBACK_MESSAGE = (
    "The available SBI documents do not provide enough "
    "information to answer this. Please contact your SBI "
    "branch for assistance."
)


# ============================================================
# 5. DOCUMENT RETRIEVAL
# ============================================================

def retrieve_documents(question):

    q = question.lower()

    # ========================================================
    # CASH DEPOSIT
    # ========================================================

    if (
        "cash deposit" in q
        or "deposit beyond" in q
        or "cash deposit charge" in q
        or "cash deposit charges" in q
    ):

        queries = [
            "cash deposit charges savings bank account",
            "cash deposit charges current account",
            "cash deposit beyond free limit",
            "Regular Silver Gold Diamond Platinum Rhodium Current Account cash deposit",
            "Power POS cash deposit charges",
            "Power Base cash deposit charges",
            "Smart Collection Current Account cash deposit charges",
            "Power Gain cash deposit charges",
            "Power Pack cash deposit charges",
            "cash deposit business hours charges"
        ]


    # ========================================================
    # ACCOUNT CLOSURE
    # ========================================================

    elif (
        "closure" in q
        or "close account" in q
        or "closing account" in q
        or "account closing" in q
        or "close my account" in q
    ):

        queries = [
            "Account Closure Charges",
            "Savings Bank Account closure charges",
            "Current Account closure charges",
            "Regular Current Account closure charges",
            "Silver Current Account closure charges",
            "Gold Current Account closure charges",
            "Diamond Current Account closure charges",
            "Individual Current Accounts closure charges",
            "Non-Individual Current Accounts closure charges",
            "Rural Current Accounts closure charges",
            "Other than Rural Current Accounts closure charges",
            "Current Account closure after one year",
            "Government Departments Autonomous Bodies Statutory Bodies Defence ESCROW closure charges"
        ]


    # ========================================================
    # MAB / MINIMUM BALANCE
    # ========================================================

    elif (
        "mab" in q
        or "monthly average balance" in q
        or "minimum balance" in q
    ):

        # ----------------------------------------------------
        # NON-MAINTENANCE CHARGES
        # ----------------------------------------------------

        if (
            "non-maintenance" in q
            or "non maintenance" in q
            or "penalty" in q
            or "charge" in q
            or "charges" in q
        ):

            queries = [
                "non maintenance MAB charges Current Account",
                "P Segment MAB non maintenance charge",
                "Normal Current Account MAB non maintenance charge",
                "Power POS MAB non maintenance charge",
                "Power Base MAB non maintenance charge",
                "Surabhi MAB non maintenance charge",
                "Realtors Current Account Three MAB non maintenance charge",
                "Regular Current Account MAB non maintenance charge",
                "Smart Collection Current Account MAB non maintenance charge",
                "Power Pack MAB non maintenance charge",
                "Power Gain MAB non maintenance charge"
            ]

        # ----------------------------------------------------
        # MAB REQUIREMENTS
        # ----------------------------------------------------

        else:

            queries = [
                "Current Account MAB requirements",
                "Monthly Average Balance Current Account",
                "P Segment MAB 5000",
                "Normal Current Account MAB 10000",
                "Power POS MAB 5000",
                "Power Base MAB 20000",
                "Surabhi MAB 10000",
                "Realtors Current Account Three MAB 10000",
                "Regular Current Account MAB 5000",
                "Smart Collection Current Account MAB 25000",
                "Power Pack MAB 500000",
                "Power Gain MAB 200000"
            ]


    # ========================================================
    # ACCOUNT STATEMENT
    # ========================================================

    elif (
        "statement" in q
        or "duplicate statement" in q
        or "account statement" in q
    ):

        queries = [
            "Duplicate statement charges",
            "Statement of account charges",
            "Duplicate statement all segments",
            "Diamond Platinum Salary Package duplicate statement",
            "Silver Rhodium Shubharambh Premium No Lien statement",
            "Government Defence ESCROW statement charges"
        ]


    # ========================================================
    # NORMAL QUESTION
    # ========================================================

    else:

        queries = [question]


    # ========================================================
    # RETRIEVE DOCUMENTS
    # ========================================================

    documents = []

    for query in queries:

        results = vectorstore.similarity_search(
            query,
            k=4
        )

        documents.extend(results)


    # ========================================================
    # REMOVE DUPLICATE DOCUMENTS
    # ========================================================

    unique_documents = []

    seen = set()

    for doc in documents:

        page = doc.metadata.get(
            "page",
            "Unknown"
        )

        content = doc.page_content.strip()

        key = (
            page,
            content
        )

        if key not in seen:

            seen.add(key)

            unique_documents.append(doc)


    return unique_documents


# ============================================================
# 6. GROQ MODEL
# ============================================================

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# ============================================================
# 7. ASK QUESTION
# ============================================================

def ask_question(question):

    documents = retrieve_documents(question)

    if not documents:

        return FALLBACK_MESSAGE, []


    # ========================================================
    # CREATE CONTEXT
    # ========================================================

    context_parts = []

    for doc in documents:

        page = doc.metadata.get(
            "page",
            "Unknown"
        )

        if isinstance(page, int):

            page_number = page + 1

        else:

            page_number = page


        context_parts.append(
            f"[SBI PDF Page {page_number}]\n"
            f"{doc.page_content}"
        )


    context = "\n\n".join(context_parts)


    # ========================================================
    # PROMPT
    # ========================================================

    prompt = f"""
You are an SBI Bank Service Charges FAQ Assistant.

Answer the user's question ONLY from the retrieved
SBI PDF context.

============================================================
STRICT RULES
============================================================

1. Use ONLY information present in the retrieved PDF context.

2. Do NOT use outside knowledge.

3. Do NOT guess.

4. Do NOT invent values.

5. Use the exact values from the PDF.

6. Use the exact account names from the PDF.

7. Answer ONLY what the user asked.

8. Do NOT add unrelated charges.

9. Do NOT repeat the same account.

10. Do NOT repeat the same charge.

11. If the same information appears on multiple pages,
    mention it only once.

12. Do NOT merge unrelated account types.

13. Do NOT create account categories that are not explicitly
    present in the PDF.

14. MAB requirement and MAB non-maintenance charge are
    DIFFERENT things.

15. If there is not enough information, use the exact
    fallback message.

============================================================
ACCOUNT CLOSURE RULE
============================================================

If the user asks:

"What are the account closure charges?"

First identify the ACCOUNT CLOSURE section in the
retrieved context.

Report the closure charges from that section only.

For example, if the PDF contains:

Regular Current Account = ₹300/- + GST
Silver Current Account = ₹500/- + GST
Gold Current Account = ₹400/- + GST
Diamond Current Account = ₹600/- + GST

then answer:

- Regular Current Account: ₹300/- + GST
- Silver Current Account: ₹500/- + GST
- Gold Current Account: ₹400/- + GST
- Diamond Current Account: ₹600/- + GST

If the PDF instead explicitly uses:

Individual Current Accounts
Non-Individual Current Accounts
Rural Current Accounts
Other than Rural Current Accounts

then use those exact names.

IMPORTANT:

Do NOT convert:

Regular Current Account

into:

Individual Current Accounts

unless the PDF explicitly states that relationship.

If the PDF says:

Up to 14 days: Free
After 14 days up to 1 year: ₹300/- + GST
After 1 year and above: Free

preserve the time conditions.

For example:

Regular Current Account:
- Up to 14 days: Free
- After 14 days up to 1 year: ₹300/- + GST
- After 1 year and above: Free

Do NOT remove the time conditions if they are present
in the PDF.

============================================================
SPECIAL NIL CLOSURE ACCOUNTS
============================================================

If the PDF explicitly contains NIL closure charges for:

- Govt. Departments
- Autonomous Bodies
- Statutory Bodies
- Defence - Para Military Establishments
- ESCROW Current Account

mention them as NIL.

Only mention categories that are actually present
in the retrieved context.

Do NOT assume NIL for other accounts.

============================================================
MAB RULE
============================================================

If the user asks:

"What is the MAB?"

give the MAB BALANCE REQUIREMENT.

If the user asks:

"What are the charges for non-maintenance of MAB?"

give the NON-MAINTENANCE CHARGE.

Example:

MAB - ₹5,00,000
₹2,500 + GST

means:

MAB requirement = ₹5,00,000
Non-maintenance charge = ₹2,500 + GST

NEVER say:

MAB = ₹2,500

============================================================
CASH DEPOSIT RULE
============================================================

If the user asks about cash deposit charges:

Give ONLY cash deposit information.

Do NOT include:

- MAB charges
- Account closure charges
- Statement charges
- Other unrelated services

If the same account appears more than once,
combine it into ONE entry.

For example:

Power POS:
₹50/- + GST per transaction beyond ₹25,000/- per day

should appear ONLY ONCE.

Power Base:
₹50/- + GST per transaction beyond ₹25,000/- per day

should appear ONLY ONCE.

Power Gain:
₹50/- + GST per transaction beyond ₹15 lakh per month

should appear ONLY ONCE.

Power Pack:
₹50/- + GST per transaction beyond ₹60 lakh per month

should appear ONLY ONCE.

If the PDF contains a separate business-hours charge
of ₹40 + GST, mention it ONCE separately.

============================================================
STATEMENT RULE
============================================================

If the user asks about duplicate/account statements:

Give ONLY statement-related charges.

For example, if present in the PDF:

- Duplicate Statement: ₹100/- + GST per page (40 entries)
- Diamond and Platinum Salary Package: Free
- Silver/Rhodium/Shubharambh Premium/No Lien:
  First Time Free, thereafter normal charges
- Govt. Depts/Autonomous Bodies/Statutory Bodies/
  Defence - Para Military Establishments: Free
- ESCROW Current Account: as specified in the PDF

Only include values actually found in the context.

============================================================
OUTPUT FORMAT
============================================================

Keep the answer clean and simple.

For example:

The charges are:

- Regular Current Account: ₹300/- + GST
- Silver Current Account: ₹500/- + GST
- Gold Current Account: ₹400/- + GST
- Diamond Current Account: ₹600/- + GST

Do NOT add unnecessary explanations.

============================================================
FALLBACK
============================================================

If the retrieved SBI PDF context does not contain enough
information to answer the user's question, respond EXACTLY:

"{FALLBACK_MESSAGE}"

Do not guess.

============================================================
RETRIEVED SBI PDF CONTEXT
============================================================

{context}

============================================================
USER QUESTION
============================================================

{question}

============================================================
FINAL ANSWER
============================================================
"""

    response = llm.invoke(prompt)

    answer = response.content.strip()

    return answer, documents


# ============================================================
# 8. DISPLAY SOURCES
# ============================================================

def display_sources(documents):

    if not documents:
        return


    pages = set()


    for doc in documents:

        page = doc.metadata.get(
            "page",
            "Unknown"
        )

        if isinstance(page, int):

            pages.add(page + 1)

        else:

            pages.add(str(page))


    print("\nSources used:")


    for page in sorted(
        pages,
        key=lambda x:
        int(x) if str(x).isdigit()
        else str(x)
    ):

        print(
            f"- SBI Service Charges PDF — Page {page}"
        )


# ============================================================
# 9. MAIN PROGRAM
# ============================================================

print("\n======================================")
print(" SBI BANK ACCOUNT FAQ ASSISTANT")
print("======================================")

print("\nType 'exit' to stop.\n")


while True:

    question = input(
        "Ask your question: "
    ).strip()


    if question.lower() == "exit":

        print("\nGoodbye!")

        break


    if not question:

        print(
            "\nPlease enter a question."
        )

        continue


    answer, documents = ask_question(
        question
    )


    print("\nAnswer:")
    print(answer)


    display_sources(
        documents
    )


    print(
        "\n" + "=" * 50
    )