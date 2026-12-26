"""Evaluation metrics for a BTCUSDT return-regression model."""

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata


def pearson(x, y):
    """Calculate Pearson correlation."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)

    x1 = x - np.mean(x)
    y1 = y - np.mean(y)

    denom = np.linalg.norm(x1) * np.linalg.norm(y1)

    if denom == 0:
        return np.nan

    return float(np.dot(x1, y1) / denom)


def spearman(x, y):
    """Calculate Spearman rank correlation (IC)."""
    return pearson(rankdata(x), rankdata(y))


def daily_ic(df):
    """Calculate Spearman IC separately for each calendar day.

    The DataFrame must have a DatetimeIndex and columns
    named 'prediction' and 'label'.
    """
    ics = {}

    for date, day in df.groupby(df.index.date):
        predictions = day["prediction"].to_numpy()
        labels = day["label"].to_numpy()

        ics[date] = spearman(predictions, labels)

    return pd.Series(ics, name="IC", dtype=float)


def directional_wins(predictions, labels):
    """Return a Boolean array indicating correct nonzero directions."""
    return (
        ((predictions > 0) & (labels > 0))
        | ((predictions < 0) & (labels < 0))
    )


def directional_accuracy(predictions, labels):
    """Calculate overall directional accuracy."""
    return float(directional_wins(predictions, labels).mean())


def winning_ratio(predictions, labels, threshold):
    """Calculate winning ratio for predictions exceeding a threshold.

    Only predictions satisfying abs(prediction) > threshold
    are considered.
    """
    predictions = np.asarray(predictions).reshape(-1)
    labels = np.asarray(labels).reshape(-1)

    mask = np.abs(predictions) > threshold

    wins = directional_wins(
        predictions[mask],
        labels[mask]
    )

    num_trades = int(mask.sum())
    num_wins = int(wins.sum())

    return {
        "threshold": float(threshold),
        "num_trades": num_trades,
        "num_wins": num_wins,
        "coverage": num_trades / predictions.size,
        "winning_ratio": (
            num_wins / num_trades if num_trades else np.nan
        ),
    }


def metrics_from_returns(
    predictions,
    labels,
    percentiles=(75, 90, 95, 99),
    timestamps=None,
):
    """Calculate evaluation metrics from predicted and actual returns."""

    predictions = np.asarray(
        predictions, dtype=np.float64
    ).reshape(-1)

    labels = np.asarray(
        labels, dtype=np.float64
    ).reshape(-1)

    if predictions.size == 0 or predictions.size != labels.size:
        raise ValueError(
            "Predictions and labels must have the same nonzero length."
        )

    if not np.isfinite(predictions).all() or not np.isfinite(labels).all():
        raise ValueError(
            "Predictions and labels must contain only finite returns."
        )

    # Pooled metrics
    results = {
        "correlation": pearson(predictions, labels),
        "ic": spearman(predictions, labels),
        "directional_accuracy": directional_accuracy(
            predictions, labels
        ),
        "num_samples": predictions.size,
        "percentiles": {},
    }

    # Winning ratio at different confidence percentiles
    confidence = np.abs(predictions)

    for p in percentiles:
        threshold = np.percentile(confidence, p)

        results["percentiles"][p] = winning_ratio(
            predictions,
            labels,
            threshold,
        )

    # Daily IC metrics
    if timestamps is not None:
        if len(timestamps) != predictions.size:
            raise ValueError(
                "Each prediction must have a corresponding timestamp."
            )

        df = pd.DataFrame(
            {
                "prediction": predictions,
                "label": labels,
            },
            index=pd.to_datetime(timestamps, utc=True),
        )

        if df.index.hasnans:
            raise ValueError("Timestamps must not contain NaT.")

        ics = daily_ic(df)

        ic_mean = ics.mean()
        ic_std = ics.std()

        results["daily_ic"] = ics
        results["ic_mean"] = ic_mean
        results["ic_std"] = ic_std
        results["icir"] = (
            ic_mean / ic_std if ic_std > 0 else np.nan
        )

    return results


def evaluate(
    model,
    dataloader,
    *,
    output_to_return=None,
    label_to_return=None,
    percentiles=(75, 90, 95, 99),
    timestamps=None,
):
    """Run a PyTorch model on a validation/test DataLoader.

    The DataLoader must yield (inputs, labels).

    Both outputs and labels must have shape (batch_size,)
    or (batch_size, 1).

    If targets were normalized, supply the corresponding
    inverse transformations.

    Timestamps must be datetime-like values corresponding
    to predictions in the exact order yielded by the DataLoader.
    """

    device = next(model.parameters()).device

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)

            if outputs.ndim not in (1, 2) or (
                outputs.ndim == 2 and outputs.shape[1] != 1
            ):
                raise ValueError(
                    "Expected one scalar prediction per sample."
                )

            if labels.ndim not in (1, 2) or (
                labels.ndim == 2 and labels.shape[1] != 1
            ):
                raise ValueError(
                    "Expected one scalar label per sample."
                )

            if outputs.shape[0] != labels.shape[0]:
                raise ValueError(
                    "Prediction and label batch sizes must match."
                )

            all_predictions.append(
                outputs.reshape(-1).cpu().double().numpy()
            )

            all_labels.append(
                labels.reshape(-1).cpu().double().numpy()
            )

    if not all_predictions:
        raise ValueError("The DataLoader is empty.")

    predictions = np.concatenate(all_predictions)
    labels = np.concatenate(all_labels)

    # Convert predictions and labels back to return space
    if output_to_return is not None:
        predictions = output_to_return(predictions)

    if label_to_return is not None:
        labels = label_to_return(labels)

    results = metrics_from_returns(
        predictions,
        labels,
        percentiles=percentiles,
        timestamps=timestamps,
    )

    print_evaluation(results)

    return results


def print_evaluation(results):
    """Print evaluation metrics."""

    print(f"Pearson correlation:    {results['correlation']:.6f}")
    print(f"Pooled IC:              {results['ic']:.6f}")
    print(f"Directional accuracy:   {results['directional_accuracy']:.2%}")
    print(f"Total samples:          {results['num_samples']:,}")

    if "daily_ic" in results:
        print()
        print(f"Total days:             {len(results['daily_ic'])}")
        print(f"Valid IC days:          {results['daily_ic'].count()}")
        print(f"IC Mean:                {results['ic_mean']:.6f}")
        print(f"IC Std:                 {results['ic_std']:.6f}")
        print(f"ICIR:                   {results['icir']:.6f}")

    print()

    print(
        f"{'Percentile':>10} | "
        f"{'|Return| threshold':>18} | "
        f"{'Samples':>10} | "
        f"{'Coverage':>9} | "
        f"{'Win ratio':>9}"
    )

    print("-" * 70)

    for p, stats in results["percentiles"].items():
        print(
            f"{p:>10g} | "
            f"{stats['threshold']:>18.6%} | "
            f"{stats['num_trades']:>10,} | "
            f"{stats['coverage']:>9.2%} | "
            f"{stats['winning_ratio']:>9.2%}"
        )
