from transformers import pipeline

gen = pipeline("text-generation", model="gpt2")
print(gen("Python is", max_length=20))