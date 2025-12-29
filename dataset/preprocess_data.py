import pandas as pd
import numpy as np
import os

story_dict = {'Story Name': [], 'Story': [], 'Style':[]}

def process_data():
    data_dir = r"C:\Thesis\probe-bert\dataset"
    for root, dirs, files in os.walk(data_dir):
        for folder in dirs:
            folder_path = os.path.join(root, folder)+'/test.txt'
            with open(folder_path, 'r') as file:
                data = file.read()
            stories = data.split('\n\n')
            print("folder: ", folder)
            for i in range(0, len(stories), 2):
                story_name = stories[i][stories[i].find('.')+1:]
                story_text = stories[i + 1]
                story_dict['Story Name'].append(story_name.strip())
                story_dict['Story'].append(story_text)
                story_dict['Style'].append(folder)

    # Create a DataFrame from the dictionary
    df = pd.DataFrame(story_dict)

    # Save the DataFrame to an Excel file
    df.index = np.arange(1, len(df) + 1)
    df.to_excel('stories_test.xlsx', index=True)

def preprocess_dataset():
    data_dir = r"C:\Thesis\probe-bert\dataset\Achim_dataset\test"
    for root, dirs, files in os.walk(data_dir):
        for folder in dirs:
           print("folder: ", folder)
           folder_path = os.path.join(root, folder)
           for r, d, file_list in os.walk(folder_path):
                for file_name in file_list:
                    file_path = os.path.join(folder_path, file_name)           
                    with open(file_path, 'r', encoding='utf-8') as content:                      
                        data = content.read()
                        story_dict['Story Name'].append(file_name.strip())
                        story_dict['Story'].append(data.strip())
                        story_dict['Style'].append(folder)

    # Create a DataFrame from the dictionary
    df = pd.DataFrame(story_dict)

    # Save the DataFrame to an Excel file
    df.index = np.arange(1, len(df) + 1)
    df.to_excel('achim_stories_test.xlsx', index=True)

preprocess_dataset()