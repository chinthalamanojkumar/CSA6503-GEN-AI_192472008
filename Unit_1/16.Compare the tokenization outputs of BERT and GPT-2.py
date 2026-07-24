from transformers import BertTokenizer, GPT2Tokenizer


bert = BertTokenizer.from_pretrained("bert-base-uncased")
gpt2 = GPT2Tokenizer.from_pretrained("gpt2")

text = "Artificial Intelligence"


bert_tokens = bert.tokenize(text)
gpt2_tokens = gpt2.tokenize(text)


print("Input Text:", text)
print("BERT Tokens:", bert_tokens)
print("GPT-2 Tokens:", gpt2_tokens)