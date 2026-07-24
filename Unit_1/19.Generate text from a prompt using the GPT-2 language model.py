from transformers import pipeline


generator = pipeline("text-generation", model="gpt2")


prompt = "Artificial Intelligence is"


result = generator(prompt, max_length=30)


print(result[0]["generated_text"])