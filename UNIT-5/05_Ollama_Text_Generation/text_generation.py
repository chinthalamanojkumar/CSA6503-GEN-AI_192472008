import ollama

print("======================================")
print("   Ollama Local LLM Text Generation")
print("======================================")

prompt = input("\nEnter your prompt: ")

if prompt.strip() == "":
    print("Please enter a prompt.")
else:
    response = ollama.chat(
        model="llama3.2",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    print("\nGenerated Text:")
    print("--------------------------------------")
    print(response["message"]["content"])