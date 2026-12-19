"""Evaluation metrics for a BTCUSDT return-regression model."""

import numpy as np


def metrics_from_returns(predictions, labels, percentiles=(75, 90, 95, 99)):
    """Evaluate scalar predicted and realized returns (not class labels).

    Percentile thresholds are computed from the absolute predictions on the
    supplied dataset. A win means both predicted and actual returns have the
    same nonzero sign. A zero realized return counts as a non-win.
    """
    predictions = np.asarray(predictions, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.float64).reshape(-1)

    if predictions.size == 0 or predictions.size != labels.size:
        raise ValueError("Predictions and labels must have the same nonzero length.")
    if not np.isfinite(predictions).all() or not np.isfinite(labels).all():
        raise ValueError("Predictions and labels must contain only finite returns.")

    # Pearson correlation in return space (before any absolute value).
    if np.ptp(predictions) == 0 or np.ptp(labels) == 0:
        correlation = float("nan")  # Undefined for a constant series.
    else:
        correlation = float(np.corrcoef(predictions, labels)[0, 1])

    # Directional success for both positive and negative return predictions.
    wins = ((predictions > 0) & (labels > 0)) | (
        (predictions < 0) & (labels < 0)
    )
    confidence = np.abs(predictions)

    results = {
        "correlation": correlation,
        "directional_accuracy": float(wins.mean()),
        "num_samples": predictions.size,
        "percentiles": {},
    }

    for p in percentiles:
        threshold = float(np.percentile(confidence, p))
        mask = confidence > threshold
        count = int(mask.sum())

        results["percentiles"][p] = {
            "threshold": threshold,
            "num_trades": count,
            "num_wins": int(wins[mask].sum()),
            "coverage": count / predictions.size,
            "winning_ratio": float(wins[mask].mean()) if count else float("nan"),
        }

    return results


def evaluate(
    model,
    dataloader,
    *,
    output_to_return=None,
    label_to_return=None,
    percentiles=(75, 90, 95, 99),
):
    """Run a PyTorch model on a validation/test DataLoader and print metrics.

    The DataLoader must yield (inputs, labels). Both model output and labels
    must have shape (batch_size,) or (batch_size, 1).

    If training targets were normalized, supply the corresponding inverse
    transformation(s). Each callable receives a 1D NumPy array. Leave both
    unset if predictions and labels are already fractional returns, e.g.
    0.005 for a 0.5% return.
    """
    import torch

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
                raise ValueError("Expected one scalar predicted return per sample.")
            if labels.ndim not in (1, 2) or (
                labels.ndim == 2 and labels.shape[1] != 1
            ):
                raise ValueError("Expected one scalar realized return per sample.")
            if outputs.shape[0] != labels.shape[0]:
                raise ValueError("Prediction and label batch sizes must match.")

            all_predictions.append(outputs.reshape(-1).detach().cpu().double().numpy())
            all_labels.append(labels.reshape(-1).detach().cpu().double().numpy())

    if not all_predictions:
        raise ValueError("The DataLoader is empty.")

    predictions = np.concatenate(all_predictions)
    labels = np.concatenate(all_labels)

    if output_to_return is not None:
        predictions = output_to_return(predictions)
    if label_to_return is not None:
        labels = label_to_return(labels)

    results = metrics_from_returns(predictions, labels, percentiles)
    print_evaluation(results)
    return results


def print_evaluation(results):
    """Print the overall metrics and high-confidence directional win rates."""
    print(f"Pearson correlation:    {results['correlation']:.6f}")
    print(f"Directional accuracy:   {results['directional_accuracy']:.2%}")
    print(f"Total samples:          {results['num_samples']:,}")
    print()
    print(f"{'Percentile':>10} | {'|Return| threshold':>18} | "
          f"{'Samples':>10} | {'Coverage':>9} | {'Win ratio':>9}")
    print("-" * 70)
    for p, stats in results["percentiles"].items():
        print(f"{p:>10g} | {stats['threshold']:>18.6%} | "
              f"{stats['num_trades']:>10,} | {stats['coverage']:>9.2%} | "
              f"{stats['winning_ratio']:>9.2%}")
