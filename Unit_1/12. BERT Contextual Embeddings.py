from transformers import BertTokenizer, BertModel

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased")

inputs = tokenizer("I love AI", return_tensors="pt")
output = model(**inputs)

print(output.last_hidden_state.shape)