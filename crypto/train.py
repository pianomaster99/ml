from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import time


# ==================== Grading Functions ====================

def classification_grade(outputs, labels):
    return outputs.argmax(dim=1) == labels.reshape(-1)


def regression_grade(outputs, labels):
    return (
        outputs.reshape(-1).sign()
        == labels.reshape(-1).sign()
    )


def gaussian_grade(outputs, labels):
    mean, variance = outputs
    return regression_grade(mean, labels)


# ==================== Loss Functions ====================

def regression_loss(outputs, labels):
    return nn.functional.mse_loss(
        outputs.reshape(-1),
        labels.reshape(-1)
    )


def gaussian_loss(outputs, labels):
    mean, variance = outputs

    return nn.functional.gaussian_nll_loss(
        mean.reshape(-1),
        labels.reshape(-1),
        variance.reshape(-1)
    )


# ==================== Testing ====================

def test(model, criterion, dataloader, grade):
    device = next(model.parameters()).device

    model.eval()

    correct = torch.zeros(
        (), device=device, dtype=torch.long
    )

    total_loss = torch.zeros((), device=device)
    total = 0

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            correct += grade(outputs, labels).sum()
            total_loss += loss.detach().float() * labels.size(0)
            total += labels.size(0)

    if total == 0:
        raise ValueError("DataLoader is empty.")

    accuracy = correct.item() / total
    average_loss = total_loss.item() / total

    return accuracy, average_loss


# ==================== Training ====================

def train(
    model,
    optimizer,
    criterion,
    grade,
    train_loader,
    val_loader,
    num_epochs,
    plot_path=None,
    precision=torch.float32,
):
    device = next(model.parameters()).device

    print(f"Training on {device}")

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(
            device.type == "cuda"
            and precision == torch.float16
        )
    )

    train_losses = []
    val_losses = []

    train_accuracies = []
    val_accuracies = []

    for epoch in range(num_epochs):
        start_time = time.perf_counter()

        total_loss = torch.zeros((), device=device)

        correct = torch.zeros(
            (), device=device, dtype=torch.long
        )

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

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                correct += grade(outputs, labels).sum()

                total_loss += (
                    loss.detach().float() * labels.size(0)
                )

                total += labels.size(0)

        if total == 0:
            raise ValueError("Training DataLoader is empty.")

        train_loss = total_loss.item() / total
        train_accuracy = correct.item() / total

        # Validation
        val_accuracy, val_loss = test(
            model,
            criterion,
            val_loader,
            grade,
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        train_accuracies.append(train_accuracy)
        val_accuracies.append(val_accuracy)

        elapsed = time.perf_counter() - start_time

        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Validation Loss: {val_loss:.6f} | "
            f"Train Accuracy: {train_accuracy:.4f} | "
            f"Validation Accuracy: {val_accuracy:.4f} | "
            f"Time: {elapsed:.2f}s"
        )

    # Plot training and validation losses
    if plot_path is not None:
        plot_path = Path(plot_path)
        plot_path.parent.mkdir(parents=True, exist_ok=True)

        epochs = range(1, num_epochs + 1)

        plt.figure()

        plt.xlabel("Epoch")
        plt.ylabel("Loss")

        plt.plot(epochs, train_losses, label="Train")
        plt.plot(epochs, val_losses, label="Validation")

        plt.title("Training vs Validation Loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()

    return {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accuracies": train_accuracies,
        "val_accuracies": val_accuracies,
    }