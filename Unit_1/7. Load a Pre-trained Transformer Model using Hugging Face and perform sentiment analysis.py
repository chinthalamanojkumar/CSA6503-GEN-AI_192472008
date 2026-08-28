from transformers import pipeline

classifier = pipeline("sentiment-analysis")

print(classifier("This movie is very good."))
print(classifier("This movie is very bad."))