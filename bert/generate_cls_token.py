import pandas as pd
import torch
import numpy as np
from transformers import BertModel, BertTokenizer

bert_model = 'bert-base-uncased'
model = BertModel.from_pretrained(bert_model, output_attentions=True, output_hidden_states=True)
tokenizer = BertTokenizer.from_pretrained(bert_model)

#stories_file = r"C:\Thesis\probe-bert\dataset\stories.xlsx"
#stories_file = r"stories.xlsx"
stories_file = r"achim_stories_test.xlsx"
story_cls_token = {'StoryName': [], 'Story': [], 'Style':[],'Label':[], 'layer1':[], 'layer2':[], 'layer3':[], 'layer4':[], 'layer5':[],'layer6':[],'layer7':[], 'layer8':[], 'layer9':[], 'layer10':[], 'layer11':[], 'layer12':[]}

df = pd.read_excel(stories_file)
#stories = df['Story']

for index, row in df.iterrows():
    story_name = str(row['Story Name'])
    story = str(row['Story'])
    story_style = str(row['Style'])
    #print("story: ", story)
    inputs = tokenizer.encode_plus(story, return_tensors='pt', add_special_tokens=True)
    with torch.no_grad():
        outputs = model(**inputs)
    cls_tokens = [layer[:, 0, :].squeeze() for layer in outputs.hidden_states]

    story_cls_token['StoryName'].append(story_name)
    story_cls_token['Story'].append(story)
    story_cls_token['Style'].append(story_style)

    # if(story_style == "adventure"):
    #     story_cls_token['Label'].append(0)
    # if(story_style == "comedy"):
    #     story_cls_token['Label'].append(1)
    # if(story_style == "horror"):
    #     story_cls_token['Label'].append(2)
    # if(story_style == "mystery"):
    #     story_cls_token['Label'].append(3)
    # if(story_style == "philosophy"):
    #     story_cls_token['Label'].append(4)
    # if(story_style == "romance"):
    #     story_cls_token['Label'].append(5)
    # if(story_style == "scifi"):
    #     story_cls_token['Label'].append(6)
    if(story_style == "Adventure Tale"):
        story_cls_token['Label'].append(0)
    if(story_style == "Children Story"):
        story_cls_token['Label'].append(1)
    if(story_style == "Comedy Version"):
        story_cls_token['Label'].append(2)
    if(story_style == "Historical Context"):
        story_cls_token['Label'].append(3)
    if(story_style == "Mystery Story"):
        story_cls_token['Label'].append(4)
    if(story_style == "Role Switch"):
        story_cls_token['Label'].append(5)
    if(story_style == "Science-Fiction Setting"):
        story_cls_token['Label'].append(6)

    story_cls_token['layer1'].append(cls_tokens[1].numpy())
    story_cls_token['layer2'].append(cls_tokens[2].numpy())
    story_cls_token['layer3'].append(cls_tokens[3].numpy())
    story_cls_token['layer4'].append(cls_tokens[4].numpy())
    story_cls_token['layer5'].append(cls_tokens[5].numpy())
    story_cls_token['layer6'].append(cls_tokens[6].numpy())
    story_cls_token['layer7'].append(cls_tokens[7].numpy())
    story_cls_token['layer8'].append(cls_tokens[8].numpy())
    story_cls_token['layer9'].append(cls_tokens[9].numpy())
    story_cls_token['layer10'].append(cls_tokens[10].numpy())
    story_cls_token['layer11'].append(cls_tokens[11].numpy())
    story_cls_token['layer12'].append(cls_tokens[12].numpy())

# Create a DataFrame from the dictionary
df = pd.DataFrame(story_cls_token)

# Save the DataFrame to an Excel file
df.index = np.arange(1, len(df) + 1)
df.to_excel('achim_stories_cls_token_test.xlsx', index=True)
