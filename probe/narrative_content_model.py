import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
import matplotlib.pyplot as plt

train_data_file = r"achim_stories_cls_token.xlsx"
test_data_file = r"achim_stories_cls_token_test.xlsx"
data = pd.read_excel(train_data_file)
data_test = pd.read_excel(test_data_file)
layers = ['layer1', 'layer2', 'layer3', 'layer4', 'layer5', 'layer6', 'layer7', 'layer8', 'layer9', 'layer10', 'layer11', 'layer12']
losses_at_layers = []
accuracies_at_layers = []
test_accuracy_at_layers = []

class NarrativeClassificationModel(nn.Module):
    def __init__(self, input_size=768, hidden_layer=128, num_of_classes=10):
        super(NarrativeClassificationModel, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_layer)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_layer, num_of_classes)
        self.Softmax = nn.Softmax()

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.Softmax(out)
        return out
    
def train_probe(bert_layer):
    X = data[bert_layer]
    X_numeric = np.array([np.fromstring(token[1:-1], sep=' ') for token in X], dtype=np.float32)
    x_tensor = torch.tensor(X_numeric)
    
    Y = data['StoryName']
    y_label = np.array(Y)
    y_label = y_label.reshape(-1, 1)
    ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(y_label)
    y_label = ohe.transform(y_label)
    y_tensor = torch.tensor(y_label, dtype=torch.float32)

    ## test data start
    X_test = data_test[bert_layer]
    X_test_numeric = np.array([np.fromstring(token[1:-1], sep=' ') for token in X_test], dtype=np.float32)
    x_tensor_test = torch.tensor(X_test_numeric)

    Y_test = data['StoryName']
    y_label_test = np.array(Y_test)
    y_label_test = y_label_test.reshape(-1, 1)
    ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(y_label_test)
    y_label_test = ohe.transform(y_label_test)
    y_tensor_test = torch.tensor(y_label_test, dtype=torch.float32)
    ## test data end
    train_data = TensorDataset(x_tensor, y_tensor)
    test_data = TensorDataset(x_tensor_test, y_tensor_test)
    accuracies = []
    losses = []

    model = NarrativeClassificationModel()
    loss_fun = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    no_epochs = 32
    batch_size = 16
    no_of_classes = 10 ## Story content/narrative
    train_dataloader = DataLoader(train_data, batch_size)
    test_dataloader = DataLoader(test_data, batch_size)
    
    for epoch in range(no_epochs):
        epoch_loss_total = 0.0
        epoch_correct_total = 0
        total_sample = 0
        total = 0
        for inputs, labels in train_dataloader:
            ## foward pass
            logits = model(inputs)
            ## loss for the batch
            loss = loss_fun(logits, labels) 

            ## backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

             ## training calculation
            epoch_loss_total += loss.item()
            predicted_labels = torch.sigmoid(logits)
            # print("predicted_labels: ", predicted_labels)
            # print("labels.data: ", labels.data)
            max_logit, predicted = torch.max(predicted_labels, 1)
            max_label, label_idx = torch.max(labels, 1)
            # print("predicted: ", predicted.shape, predicted)
            # print("Labels: ", labels.shape, label_idx)
            epoch_correct_total += (label_idx == predicted).sum().item()
            total += labels.size(0)
        epoch_loss = epoch_loss_total / total
        epoch_accuracy = (epoch_correct_total * 100)/ total
        accuracies.append(epoch_accuracy)
        losses.append(epoch_loss)
        #print(f'Epoch {epoch +1}/{no_epochs} | Loss: {epoch_loss:.4f} | Accuracy: {epoch_accuracy:.4f}%')

    ## save layer-wise accuracies and losses
    accuracies_at_layers.append(accuracies)
    losses_at_layers.append(losses)

    ## save the model weight
    model_weight = 'model_weight_' + bert_layer + '.pth'
    torch.save(model.state_dict(), '../weight/'+'narrative_content/'+model_weight)

     ## test the model
    with torch.no_grad():
        test_correct = 0
        test_total = 0
        for test_inputs, test_labels in test_dataloader:
            test_logits = model(test_inputs)
            test_predicted_labels = torch.sigmoid(test_logits)
            test_max_logit, test_predicted = torch.max(test_predicted_labels, 1)
            test_max_label, test_label_idx = torch.max(test_labels, 1)

            test_correct += (test_label_idx == test_predicted).sum().item()
            test_total += test_labels.size(0)
    test_accuracy = (test_correct * 100)/ test_total
    test_accuracy_at_layers.append(test_accuracy)
    #print('Accuracy on test set: {:.2f}%'.format(test_correct / test_total * 100))

def plot_loss_curve():
    ## plot loss curves w.r.t epoch
    plt.figure(figsize=(10, 5))
    epoch = list(range(1,33))
    for idx, loss in enumerate(losses_at_layers):
        label=f'Layer {idx + 1}'
        plt.plot(epoch, loss, label=label)    
    plt.title("Loss curves")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(loc='best')
    plt.savefig("narrative_train_loss_curve.png")
    plt.show()

def plot_acc_curve():
    ## plot accuracy curves w.r.t epoch
    plt.figure(figsize=(10, 5))
    epoch = list(range(1,33))
    for idx, acc in enumerate(accuracies_at_layers):
        label1=f'Layer {idx + 1}'
        plt.plot(epoch, acc, label=label1)
    plt.title("Accuracy curves")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy") 
    plt.legend(loc='best')
    plt.savefig("narrative_train_accuracy_curve.png")
    plt.show()

def plot_test_accuracy():
    ## plot accuracy curves at each layer
    plt.figure(figsize=(10, 5))
    layers = list(range(1,13))
    plt.plot(layers, test_accuracy_at_layers, marker='o')
    plt.title("Test accuracy curve")
    plt.xlabel("Layers")
    plt.ylabel("Accuracy") 
    plt.legend(loc='best')
    plt.savefig("narrative_test_accuracy_curve.png")
    plt.show()

def main():
    for layer in layers:
        train_probe(layer)
    plot_loss_curve()
    plot_acc_curve()
    plot_test_accuracy()


main()

     