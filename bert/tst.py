import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer

# Load pre-trained BERT model and tokenizer
model_name = 'bert-base-uncased'
tokenizer = BertTokenizer.from_pretrained(model_name)
bert_model = BertModel.from_pretrained(model_name)

# Example input sentence
sentence = "Example input sentence for BERT"

# Tokenize input
inputs = tokenizer(sentence, return_tensors='pt', padding=True, truncation=True)

# Forward pass through BERT
output = bert_model(**inputs)

# Get CLS token representation from all attention heads of each layer
cls_embeddings = []
print("test: ", len(output['last_hidden_state']))
for layer_output in output['last_hidden_state']:
    cls_embeddings.append(layer_output[0])  # CLS token is at index 0
cls_embeddings = torch.stack(cls_embeddings)

# cls_embeddings will be a tensor of shape (num_layers, num_attention_heads, hidden_size)
print(cls_embeddings.shape)
