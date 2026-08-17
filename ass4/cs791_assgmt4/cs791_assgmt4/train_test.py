### Add necessary imports ###
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
from models import SimpleNN, CNN
import numpy as np

def train_and_test_NN(datasets, hyperparams, seed=42):
    """
    Train and test a Neural Network model
    datasets: tuple of (train_dataset, test_dataset)
    hyperparams: data structure containing hyperparameters like learning rate, epochs, etc.

    Returns:
    accuracy: accuracy on validation dataset
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    train_dataset, validation_dataset, test_dataset = datasets


    torch.manual_seed(seed)
    np.random.seed(seed)
    ### Implement training loop here ###
    
    # fixing imp size and numclasses due to nature of input
    model = SimpleNN(input_size=hyperparams['input_size'], hidden_size=hyperparams['hidden_size'], dropout_rate=hyperparams['dropout']).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(),
                           lr=hyperparams['lr'],
                           weight_decay=hyperparams['weight_decay'])
    train_loader = DataLoader(train_dataset, batch_size=hyperparams['batch_size'], shuffle=True)
    val_loader = DataLoader(validation_dataset, batch_size=hyperparams['batch_size'], shuffle=False)
    if test_dataset:
        test_loader = DataLoader(test_dataset, batch_size=hyperparams['batch_size'])
    #  training
    model.train()
    for epoch in range(hyperparams['epochs']):
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{hyperparams['epochs']}], Loss: {avg_loss:.4f}")

    accuracy = None

    ### Implement validation loop here ###
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total
    print(f'Validation Accuracy: {accuracy * 100:.2f}%')
    
    test_acc = None
   
    if test_dataset:
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        test_acc = correct / total
        print(f'Test Accuracy: {test_acc * 100:.2f}%')
    return accuracy, test_acc



def train_and_test_CNN(datasets, hyperparams, seed=42):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    train_dataset, validation_dataset, test_dataset = datasets

    torch.manual_seed(seed)
    np.random.seed(seed)

    model = CNN(num_classes=10, dropout=hyperparams['dropout']).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=hyperparams['lr'],
        weight_decay=hyperparams['weight_decay']
    )

    train_loader = DataLoader(train_dataset, batch_size=hyperparams['batch_size'], shuffle=True)
    val_loader = DataLoader(validation_dataset, batch_size=hyperparams['batch_size'], shuffle=False)
    test_loader = None
    if test_dataset:
        test_loader = DataLoader(test_dataset, batch_size=hyperparams['batch_size'], shuffle=False)

    model.train()
    for epoch in range(hyperparams['epochs']):
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch + 1}/{hyperparams['epochs']}], Loss: {avg_loss:.4f}")

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    val_acc = correct / total
    print(f'Validation Accuracy: {val_acc * 100:.2f}%')

    test_acc = None
    if test_loader:
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        test_acc = correct / total
        print(f'Test Accuracy: {test_acc * 100:.2f}%')

    return val_acc, test_acc
