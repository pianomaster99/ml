import zipfile
from pathlib import Path
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
import torch

klines_columns = ["Open time", 
                  "Open", 
                  "High", 
                  "Low",
                  "Close", 
                  "Volume",
                  "Close time", 
                  "Quote asset volume",
                  "Number of trades", 
                  "Taker buy base asset volume",
                  "Taker buy quote asset volume",
                  "Ignore"]


class BTCDataset(Dataset):
    def __init__(self, df, labels, seq_len, regression=False):
        labels = labels.loc[labels.index.intersection(df.index)]

        self.index = labels.index

        self.inputs = torch.from_numpy(
            df[["Open", "Close", "High", "Low", "Volume"]]
            .loc[labels.index].to_numpy()
        ).float()

        self.outputs = torch.from_numpy(labels.to_numpy())

        if regression:
            self.outputs = self.outputs.float()
        else:
            self.outputs = self.outputs.long() + 1

        self.seq_len = seq_len

    @property
    def target_index(self):
        return self.index[self.seq_len - 1:]

    def __len__(self):
        return len(self.outputs) - self.seq_len + 1

    def __getitem__(self, idx):
        return (
            self.inputs[idx : idx + self.seq_len],
            self.outputs[idx + self.seq_len - 1]
        )

# Load klines from directory of zip files into pandas dataframe
# Optionally choose the most recent num_files files to load
def load_csv_zip(archives: list[Path]):
    # sort zip files by their month-year formatted filename
    archives = sorted(archives, key=lambda x:list(map(int, x.stem.split("-")[-2:])))
    frames = []
    for archive in archives:
        with zipfile.ZipFile(archive, "r") as z:
            # Load first csv file found in namelist
            assert len(z.namelist()) == 1, "More than one file found in zip file"
            filename = z.namelist()[0]
            assert filename.endswith(".csv"), "File inside zip file is not csv file"

            with z.open(filename) as f:
                df = pd.read_csv(f, header=None, names=klines_columns)
                # Delete useless 'Ignore' column
                df.drop(columns=['Ignore'])
                frames.append(df)

    df = pd.concat(frames, ignore_index=True)

    # If df is not sorted by its Open time, sort it
    if not df["Open time"].is_monotonic_increasing:
        df = df.sort_values(by="Open time")

    return df

def transform_features(df):
    features = pd.DataFrame(index=df.index)

    prev_close = df["Close"].shift(1)

    for col in ["Open", "Close", "High", "Low"]:
        features[col] = np.log(df[col] / prev_close)

    features["Volume"] = np.log1p(df["Volume"])

    return features.dropna()

def normalize_features(df):
    mean = df.mean()
    std = df.std()

    return (df - mean) / std.clip(lower=1e-8)

# Takes in klines dataframe and uses close column to create labels
def categorical_label(df, threshold: float, horizon: int):
    prices = df["Close"]
    returns = (prices.shift(-horizon) / prices - 1).iloc[:-horizon]

    return (returns > threshold).astype(int) - (returns < -threshold).astype(int)

def continuous_label(df, horizon: int):
    prices = df["Close"]
    returns = (prices.shift(-horizon) / prices - 1).iloc[:-horizon]
    return returns