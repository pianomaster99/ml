from pathlib import Path
from torch.utils.data import Dataset, DataLoader, Subset
import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt


def test(model, criterion, dataloader, num_classes=3, regression=False):
    device = next(model.parameters()).device
    model.eval()

    num_categories = 1 if regression else num_classes

    correct = torch.zeros(num_categories, device=device, dtype=torch.long)
    total = torch.zeros(num_categories, device=device, dtype=torch.long)
    total_loss = torch.zeros((), device=device)

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            if regression:
                labels = labels.float()
                loss = criterion(outputs, labels)

                correct[0] += (outputs.sign() == labels.sign()).sum()
                total[0] += labels.size(0)

            else:
                labels = labels.long()
                loss = criterion(outputs, labels)
                predictions = outputs.argmax(dim=1)

                for i in range(num_classes):
                    correct[i] += ((predictions == labels) & (labels == i)).sum()
                    total[i] += (labels == i).sum()

            total_loss += loss.detach().float() * labels.size(0)

    correct = correct.tolist()
    total = total.tolist()

    return correct, total, total_loss.item() / sum(total)


def train(
    model,
    optimizer,
    train_loader,
    val_loader,
    num_epochs,
    plot_path=None,
    precision=torch.float32,
    regression=False,
    lr=0.001,
    num_classes=3
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    model = model.to(device)

    criterion = nn.MSELoss() if regression else nn.CrossEntropyLoss()
    optimizer = optimizer(model.parameters(), lr=lr)

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda" and precision == torch.float16)
    )

    train_losses = []
    val_losses = []

    metric = "Directional Accuracy" if regression else "Accuracy"

    for epoch in range(num_epochs):

        total_loss = torch.zeros((), device=device)
        correct = torch.zeros((), device=device, dtype=torch.long)
        total = 0

        model.train()

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            if regression:
                labels = labels.float()
            else:
                labels = labels.long()

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=precision,
                enabled=(precision != torch.float32)
            ):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.detach().float() * labels.size(0)

            if regression:
                correct += (outputs.sign() == labels.sign()).sum()
            else:
                predictions = outputs.argmax(dim=1)
                correct += (predictions == labels).sum()

            total += labels.size(0)

        train_loss = total_loss.item() / total
        train_accuracy = correct.item() / total

        val_correct, val_total, val_loss = test(
            model,
            criterion,
            val_loader,
            num_classes=num_classes,
            regression=regression
        )

        val_accuracy = sum(val_correct) / sum(val_total)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Validation Loss: {val_loss:.6f} | "
            f"Train {metric}: {train_accuracy:.4f} | "
            f"Validation {metric}: {val_accuracy:.4f}"
        )

    if plot_path:
        plt.figure()
        plt.xlabel("Num epochs")
        plt.ylabel("Loss")
        plt.plot(range(1, num_epochs + 1), train_losses, label="train")
        plt.plot(range(1, num_epochs + 1), val_losses, label="val")
        plt.title("Training vs validation loss curves")
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()