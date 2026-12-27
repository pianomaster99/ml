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

import torch.nn.functional as F

def directional_loss(outputs, labels, temperature=1.0):
    outputs = outputs.reshape(-1)
    labels = labels.reshape(-1)

    margin = outputs * labels.sign() / temperature

    losses = F.softplus(-margin)

    # Ignore exactly zero realized returns
    mask = labels != 0

    return (losses * mask).sum() / mask.sum().clamp_min(1)


def combined_loss(outputs, labels, weight=0.1):
    outputs = outputs.reshape(-1)
    labels = labels.reshape(-1)

    mse = F.mse_loss(outputs, labels)
    direction = directional_loss(outputs, labels)

    return mse + weight * direction

def gaussian_combined_loss(outputs, labels, weight=0.1):
    mean, variance = outputs

    nll = gaussian_loss(outputs, labels)
    direction = directional_loss(mean, labels)

    return nll + weight * direction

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
    precision=torch.float32,
    scheduler=None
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

    history = {
        "train_losses": [],
        "val_losses": [],
        "train_accuracies": [],
        "val_accuracies": [],
        "epoch_times": [],
    }

    for epoch in range(num_epochs):
        start_time = time.perf_counter()

        lr = optimizer.param_groups[0]["lr"]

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

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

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

        if scheduler is not None:
            scheduler.step()

        elapsed = time.perf_counter() - start_time

        history["train_losses"].append(train_loss)
        history["val_losses"].append(val_loss)
        history["train_accuracies"].append(train_accuracy)
        history["val_accuracies"].append(val_accuracy)
        history["epoch_times"].append(elapsed)

        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Validation Loss: {val_loss:.6f} | "
            f"Train Accuracy: {train_accuracy:.4f} | "
            f"Validation Accuracy: {val_accuracy:.4f} | "
            f"LR: {lr:.8f} | "
            f"Time: {elapsed:.2f}s"
        )

    return history

def plot_history(history, plot_path=None, metric="loss"):
    if metric == "loss":
        train_values = history["train_losses"]
        val_values = history["val_losses"]

    elif metric == "accuracy":
        train_values = history["train_accuracies"]
        val_values = history["val_accuracies"]

    else:
        raise ValueError("Metric must be 'loss' or 'accuracy'.")

    epochs = range(1, len(train_values) + 1)

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(epochs, train_values, label="Train")
    ax.plot(epochs, val_values, label="Validation")

    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric.capitalize())
    ax.set_title(f"Training vs Validation {metric.capitalize()}")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    if plot_path is not None:
        plot_path = Path(plot_path)
        plot_path.parent.mkdir(parents=True, exist_ok=True)

        fig.savefig(plot_path, dpi=150)

    plt.show()
    plt.close(fig)