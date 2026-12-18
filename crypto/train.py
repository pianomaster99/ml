from pathlib import Path
from torch.utils.data import Dataset, DataLoader, Subset
import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt

def test(model, criterion, dataloader, num_classes=3):
    device = next(model.parameters()).device
    model.eval()

    correct = [0] * num_classes
    total = [0] * num_classes
    total_loss = 0

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            predictions = outputs.argmax(dim=1)

            for i in range(num_classes):
                correct[i] += ((predictions == labels) & (labels == i)).sum()
                total[i] += (labels == i).sum()

            total_loss += loss.detach() * labels.size(0)

    correct = torch.stack(correct).tolist()
    total = torch.stack(total).tolist()
    return correct, total, total_loss.item() / sum(total)

def train(model, optimizer, train_loader, val_loader, num_epochs, plot_path=None, precision=torch.float32):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optimizer(model.parameters(), lr=0.001)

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

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=precision,
                enabled=(precision != torch.float32)
            ):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.detach().float() * labels.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum()
            total += labels.size(0)

        train_loss = total_loss.item() / total
        train_accuracy = correct.item() / total

        val_correct, val_total, val_loss = test(model, criterion, val_loader)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.4f} | "
            f"Validation Accuracy: {sum(val_correct) / sum(val_total):.4f}"
        )
    if plot_path:
        plt.xlabel("Num epochs")
        plt.ylabel("Loss")
        plt.plot(range(num_epochs), train_losses, label="train")
        plt.plot(range(num_epochs), val_losses, label="val")
        plt.title("Training vs validation loss curves")
        plt.savefig(plot_path)