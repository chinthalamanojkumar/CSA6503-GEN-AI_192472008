from transformers import pipeline

sentiment = pipeline("sentiment-analysis")
print(sentiment("Python is easy"))