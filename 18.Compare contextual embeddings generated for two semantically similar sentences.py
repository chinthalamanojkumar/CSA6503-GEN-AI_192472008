from transformers import BertTokenizer, BertModel
import torch


tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased")


sentence1 = "I love Python."
sentence2 = "I like Python."


inputs1 = tokenizer(sentence1, return_tensors="pt")
inputs2 = tokenizer(sentence2, return_tensors="pt")


outputs1 = model(**inputs1)
outputs2 = model(**inputs2)


print("Sentence 1:", outputs1.last_hidden_state.shape)
print("Sentence 2:", outputs2.last_hidden_state.shape)