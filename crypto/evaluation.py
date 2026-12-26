"""Evaluation metrics for return-regression models."""

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata


# ==================== Correlation Metrics ====================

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
    """Calculate IC separately for each calendar day."""
    ics = {}

    for date, day in df.groupby(df.index.date):
        predictions = day["prediction"].to_numpy()
        labels = day["label"].to_numpy()

        ics[date] = spearman(predictions, labels)

    return pd.Series(ics, name="IC", dtype=float)


# ==================== Directional Metrics ====================

def directional_wins(predictions, labels):
    """Return a Boolean array indicating correct nonzero directions."""
    return (
        ((predictions > 0) & (labels > 0))
        | ((predictions < 0) & (labels < 0))
    )


def directional_accuracy(predictions, labels):
    """Calculate overall directional accuracy."""
    return float(directional_wins(predictions, labels).mean())


def winning_ratio(predictions, labels, threshold, confidence=None):
    """Calculate winning ratio above a confidence threshold.

    If confidence is None, use absolute predicted returns.
    """
    predictions = np.asarray(predictions).reshape(-1)
    labels = np.asarray(labels).reshape(-1)

    if confidence is None:
        confidence = np.abs(predictions)
    else:
        confidence = np.asarray(confidence).reshape(-1)

    if (
        predictions.size == 0
        or predictions.size != labels.size
        or predictions.size != confidence.size
    ):
        raise ValueError("Predictions, labels and confidence must align.")

    mask = confidence > threshold

    wins = directional_wins(
        predictions[mask],
        labels[mask],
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


# ==================== Prediction Functions ====================

def regression_prediction(outputs):
    """Extract predicted returns from a regression model."""
    return outputs.reshape(-1)


def gaussian_prediction(outputs):
    """Extract predicted mean from a Gaussian model."""
    mean, variance = outputs

    return mean.reshape(-1)


# ==================== Confidence Functions ====================

def regression_confidence(outputs):
    """Use absolute predicted returns as confidence."""
    return regression_prediction(outputs).abs()


def gaussian_confidence(outputs, label_mean=0.0, label_std=1.0):
    """Calculate directional confidence under a Gaussian assumption."""
    mean, variance = outputs

    mean = mean.reshape(-1).float()
    variance = variance.reshape(-1).float()

    if label_std <= 0:
        raise ValueError("Label standard deviation must be positive.")

    # Convert back to return space if labels were standardized
    mean = mean * label_std + label_mean
    variance = variance * label_std**2

    if torch.any(variance <= 0):
        raise ValueError("Predicted variance must be positive.")

    std = variance.sqrt()

    return torch.special.ndtr(mean.abs() / std)


# ==================== Regression Metrics ====================

def metrics_from_returns(
    predictions,
    labels,
    percentiles=(75, 90, 95, 99),
    timestamps=None,
    confidence=None,
):
    """Calculate metrics from predicted and actual returns."""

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

    # Winning ratios ranked by absolute predicted return
    absolute_returns = np.abs(predictions)

    for p in percentiles:
        threshold = np.percentile(absolute_returns, p)

        results["percentiles"][p] = winning_ratio(
            predictions,
            labels,
            threshold,
        )

    # Winning ratios ranked by custom confidence
    if confidence is not None:
        confidence = np.asarray(
            confidence, dtype=np.float64
        ).reshape(-1)

        if confidence.size != predictions.size:
            raise ValueError(
                "Each prediction must have a confidence score."
            )

        if not np.isfinite(confidence).all():
            raise ValueError(
                "Confidence scores must be finite."
            )

        results["confidence_percentiles"] = {}

        for p in percentiles:
            threshold = np.percentile(confidence, p)

            results["confidence_percentiles"][p] = winning_ratio(
                predictions,
                labels,
                threshold,
                confidence=confidence,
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


# ==================== Regression Evaluation ====================

def regression_evaluate(
    model,
    dataloader,
    *,
    prediction_fn=regression_prediction,
    confidence_fn=None,
    output_to_return=None,
    label_to_return=None,
    percentiles=(75, 90, 95, 99),
    timestamps=None,
):
    """Evaluate a regression model on a validation/test DataLoader.

    prediction_fn extracts one predicted return per sample.
    confidence_fn optionally extracts one confidence score per sample.

    Timestamps must correspond to the exact DataLoader sample order.
    """

    device = next(model.parameters()).device

    model.eval()

    all_predictions = []
    all_labels = []
    all_confidence = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)

            # Raw model outputs
            outputs = model(inputs)

            # Extract predicted returns
            predictions = prediction_fn(outputs)

            batch_size = inputs.size(0)

            if predictions.shape not in (
                (batch_size,),
                (batch_size, 1),
            ):
                raise ValueError(
                    "Expected one scalar prediction per sample."
                )

            if labels.shape not in (
                (batch_size,),
                (batch_size, 1),
            ):
                raise ValueError(
                    "Expected one scalar label per sample."
                )

            all_predictions.append(
                predictions.reshape(-1).cpu().double().numpy()
            )

            all_labels.append(
                labels.reshape(-1).cpu().double().numpy()
            )

            # Extract model-specific confidence
            if confidence_fn is not None:
                confidence = confidence_fn(outputs)

                if confidence.shape not in (
                    (batch_size,),
                    (batch_size, 1),
                ):
                    raise ValueError(
                        "Expected one confidence score per sample."
                    )

                all_confidence.append(
                    confidence.reshape(-1).cpu().double().numpy()
                )

    if not all_predictions:
        raise ValueError("The DataLoader is empty.")

    predictions = np.concatenate(all_predictions)
    labels = np.concatenate(all_labels)

    confidence = (
        np.concatenate(all_confidence)
        if confidence_fn is not None
        else None
    )

    # Convert predictions and labels back to return space
    if output_to_return is not None:
        predictions = output_to_return(predictions)

    if label_to_return is not None:
        labels = label_to_return(labels)

    # Calculate metrics
    results = metrics_from_returns(
        predictions,
        labels,
        percentiles=percentiles,
        timestamps=timestamps,
        confidence=confidence,
    )

    print_regression_evaluation(results)

    return results


# ==================== Printing ====================

def print_winning_ratios(stats, threshold_name):
    """Print a table of percentile-based winning ratios."""

    print(
        f"{'Percentile':>10} | "
        f"{threshold_name:>18} | "
        f"{'Samples':>10} | "
        f"{'Coverage':>9} | "
        f"{'Win ratio':>9}"
    )

    print("-" * 70)

    for p, values in stats.items():
        print(
            f"{p:>10g} | "
            f"{values['threshold']:>18.6%} | "
            f"{values['num_trades']:>10,} | "
            f"{values['coverage']:>9.2%} | "
            f"{values['winning_ratio']:>9.2%}"
        )


def print_regression_evaluation(results):
    """Print regression evaluation metrics."""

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
    print("Winning ratios by absolute predicted return")
    print()

    print_winning_ratios(
        results["percentiles"],
        "|Return| threshold",
    )

    if "confidence_percentiles" in results:
        print()
        print("Winning ratios by custom confidence")
        print()

        print_winning_ratios(
            results["confidence_percentiles"],
            "Confidence threshold",
        )