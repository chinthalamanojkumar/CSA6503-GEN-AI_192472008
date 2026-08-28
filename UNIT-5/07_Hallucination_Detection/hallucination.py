import ollama

print("==============================================")
print("      Ollama Hallucination Analysis")
print("==============================================")

reference = """
Our college library was established in 2015.
It contains more than 20,000 books.
The library is open from 8:00 AM to 8:00 PM.
Students can borrow up to 3 books at a time.
"""

print("\nREFERENCE INFORMATION:")
print(reference)

question = input(
    "\nAsk a question about the reference information: "
)

prompt = f"""
You must answer the question using ONLY the reference information below.

If the answer is not available in the reference, clearly say:
"The information is not available in the reference."

Do not invent or guess any information.

REFERENCE:
{reference}

QUESTION:
{question}
"""

response = ollama.chat(
    model="llama3.2",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

print("\nMODEL ANSWER:")
print("----------------------------------------------")
print(response["message"]["content"])

print("\nHALLUCINATION ANALYSIS:")
print("----------------------------------------------")

print("""
If the model provides information that is not present
in the reference, that information can be considered
a hallucination.

The safeguard prompt instructs the model to avoid
inventing information and to admit when information
is unavailable.
""")