import torch
from transformers import BertTokenizer, BertModel
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sb

bert_model_verion = "bert-base-uncased"
model = BertModel.from_pretrained(bert_model_verion, output_attentions=True)
tokenizer = BertTokenizer.from_pretrained(bert_model_verion)

token_length = [len(token) for token in tokenizer.vocab.keys()]

print("Max token length: ", len(token_length))


# Print the original sentence.
print(' Original: ', sentences[0])

# Print the sentence split into tokens.
print('Tokenized: ', tokenizer.tokenize(sentences[0]))
print('Tokenized: ', tokenizer.encode_plus(sentences[0]))

# Print the sentence mapped to token ids.
print('Token IDs: ', tokenizer.convert_tokens_to_ids(tokenizer.tokenize(sentences[0])))


