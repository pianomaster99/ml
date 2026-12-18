from crypto.data_pipeline import label, transform_features, BTCDataset
from pathlib import Path
from torch.utils.data import Dataset, DataLoader, Subset
import torch
import torch.nn as nn
import random
import pandas as pd
from crypto.models import LSTM, Transformer
from crypto.train import train

path = Path("crypto/data/klines/5m/btcusdt/")
df = pd.read_parquet(path / "parquet" / "all.parquet")
labels = label(df, 0.0005, 1)
df = transform_features(df)
print(labels.value_counts(normalize=True))

data = BTCDataset(df, labels, 15)

train_split = 0.8 * 0.005
val_split = 0.1 * 0.005
test_split = 0.1 * 0.005

n = len(data)

train_end = int(train_split * n)
val_end = int((train_split + val_split) * n)
test_end = int((train_split + val_split + test_split) * n)

train_data = Subset(data, range(train_end))
val_data = Subset(data, range(train_end, val_end))
test_data = Subset(data, range(val_end, test_end))

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

def test_model(model, criterion, dataloader):
    model.eval()
    correct = [0, 0, 0]
    total = [0, 0, 0]
    total_loss = 0

    with torch.no_grad():
        for inputs, labels in dataloader:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            predictions = outputs.argmax(dim=1)

            for i in range(3):
                mask = labels == i

                correct[i] += ((predictions == labels) & mask).sum().item()
                total[i] += mask.sum().item()
            total_loss += loss

    accuracy = [
        correct[i] / total[i] if total[i] > 0 else float("nan")
        for i in range(3)
    ]

    return accuracy, total_loss / len(dataloader)

small_data = Subset(data, range(32))

small_loader = DataLoader(small_data, batch_size=32, shuffle=False)

criterion = nn.CrossEntropyLoss()
model = Transformer(5, 3, 16, 2, 4, 15)
#model = LSTM(5, 16, 3, 2)
train(model, small_loader, val_loader, 200, "crypto/plots/test.png")

#print(test_model(model, criterion, test_loader))
#print(test_model(model, criterion, small_loader))
