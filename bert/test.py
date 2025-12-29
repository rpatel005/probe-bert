import torch
from transformers import BertTokenizer, BertModel

## load base-uncased, pre-trained bert model and tokenizer
bert_model = 'bert-base-uncased'
model = BertModel.from_pretrained(bert_model, output_attentions=True, output_hidden_states=True)
tokenizer = BertTokenizer.from_pretrained(bert_model)
sentence_a = "The cat sat on the mat in the park."
sentence_b = "The dog is playing in the park."
inputs = tokenizer.encode_plus(sentence_a, sentence_b, return_tensors='pt', add_special_tokens=True)
print("inputs: ", inputs['input_ids'])

with torch.no_grad():
    outputs = model(**inputs)

cls_tokens = [layer[:, 0, :].squeeze() for layer in outputs.hidden_states]
print("cls_tokens: ", len(cls_tokens))
print("cls_tokens: ", cls_tokens[0].shape)

layer_outputs = outputs.hidden_states  

print("output_layer1: ", layer_outputs[0].shape)
print("output_layer2: ", layer_outputs[1].shape)
print("output_layer2: ", layer_outputs[1][:,0,:].shape) ## cls token at layer2
print("output_layer3: ", layer_outputs[2].shape)
print("output_layer4: ", layer_outputs[3].shape)
print("output_layer5: ", layer_outputs[4].shape)
print("output_layer9: ", layer_outputs[8].shape)
print("output_layer10: ", layer_outputs[9].shape)
print("output_layer11: ", layer_outputs[10].shape)
print("output_layer12: ", layer_outputs[11].shape)
print("output_layer13: ", layer_outputs[12].shape)



print("Layer1 attention: ", outputs.attentions[0].shape)
print("Layer2 attention: ", outputs.attentions[1].shape)
print("Layer3 attention: ", outputs.attentions[2].shape)
print("Layer4 attention: ", outputs.attentions[3].shape)
print("Layer5 attention: ", outputs.attentions[4].shape)
print("Layer10 attention: ", outputs.attentions[9].shape)
print("Layer11 attention: ", outputs.attentions[10].shape)
print("Layer12 attention: ", outputs.attentions[11].shape)

attention_layer_cls_tokens = [layer[:, :, 0, 0].squeeze() for layer in outputs.attentions] ## attention/weight of [cls] token to [cls] token
print("attention_layer_cls_tokens: ", attention_layer_cls_tokens)

# attentions = outputs.attentions
# print("attentions tuple size is no layers: ", len(attentions))
# print("layer1: ", attentions[0])

# tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'].squeeze())
# print("token: ", tokens)


# last_hidden_states = outputs.last_hidden_state

# # Convert the tensor to a list of lists
# # Each list corresponds to a token and contains the token's embedding
# embeddings = last_hidden_states.squeeze(0).tolist()

# # Print word embeddings
# for token, embedding in zip(tokenizer.convert_ids_to_tokens(inputs['input_ids'][0]), embeddings):
#     print(token, len(embedding))

