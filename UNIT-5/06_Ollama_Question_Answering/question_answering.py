import ollama

print("======================================")
print("   Ollama Local LLM Question Answering")
print("======================================")

question = input("\nEnter your question: ")

if question.strip() == "":
    print("Please enter a question.")
else:
    response = ollama.chat(
        model="llama3.2",
        messages=[
            {
                "role": "user",
                "content": question
            }
        ]
    )

    print("\nAnswer:")
    print("--------------------------------------")
    print(response["message"]["content"])