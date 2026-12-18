from pathlib import Path
from torch.utils.data import Dataset, DataLoader, Subset
import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt

def test_model(model, criterion, dataloader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    correct = 0
    total = 0
    total_loss = 0

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            total_loss += loss.item() * labels.size(0)

    return correct / total, total_loss / total

def train(model, train_loader, val_loader, num_epochs, plot_path=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    train_losses = []
    val_losses = []

    for epoch in range(num_epochs):

        total_loss = 0
        correct = 0
        total = 0

        model.train()

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        

        train_loss = total_loss / total
        train_accuracy = correct / total

        val_accuracy, val_loss = test_model(model, criterion, val_loader)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.4f} | "
            f"Validation Accuracy: {val_accuracy:.4f}"
        )
    if plot_path:
        plt.xlabel("Num epochs")
        plt.ylabel("Loss")
        plt.plot(range(num_epochs), train_losses, label="train")
        plt.plot(range(num_epochs), val_losses, label="val")
        plt.title("Training vs validation loss curves")
        plt.savefig(plot_path)