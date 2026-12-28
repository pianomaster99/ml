"""Vectorized backtesting for chronological, non-overlapping return labels.

A strategy is any callable mapping a 1D prediction array into a 1D array
of signed positions: +1 long, -1 short, 0 flat, or fractional exposure.
Use actual fractional returns, not normalized labels. Cost is the
one-way proportional transaction cost per unit of position turnover.

This is a fixed-exposure return backtest, not an execution simulator.
It assumes positions can be established at the label's starting price.
"""

import numpy as np


# ==================== Strategies ====================

def directional_strategy(predictions):
    """Follow the predicted direction at every step."""
    return np.sign(predictions)


def threshold_strategy(predictions, threshold):
    """Trade only when absolute predicted return exceeds threshold."""
    return np.where(
        np.abs(predictions) > threshold,
        np.sign(predictions),
        0,
    )


def confidence_strategy(predictions, confidence, threshold):
    """Trade only when the custom confidence exceeds threshold."""
    confidence = _array(confidence, "confidence")
    if confidence.size != len(predictions):
        raise ValueError("Confidence must match predictions.")
    return np.where(confidence > threshold, np.sign(predictions), 0)


def combined_strategy(
    predictions, confidence, magnitude_threshold, confidence_threshold
):
    """Require both magnitude and confidence thresholds."""
    confidence = _array(confidence, "confidence")
    if confidence.size != len(predictions):
        raise ValueError("Confidence must match predictions.")
    mask = (
        (np.abs(predictions) > magnitude_threshold)
        & (confidence > confidence_threshold)
    )
    return np.where(mask, np.sign(predictions), 0)


def random_strategy(predictions, coverage=1.0, seed=42):
    """Randomly select long, short, or flat with expected coverage."""
    if not 0 <= coverage <= 1:
        raise ValueError("Coverage must be between 0 and 1.")
    rng = np.random.default_rng(seed)
    return rng.choice(
        [-1, 0, 1],
        size=len(predictions),
        p=[coverage / 2, 1 - coverage, coverage / 2],
    )


def random_direction_strategy(predictions, reference_strategy, seed=42):
    """Randomize directions at exactly the reference strategy's exposures."""
    positions = _array(reference_strategy(predictions), "positions")
    if positions.size != len(predictions):
        raise ValueError("Positions must match predictions.")
    rng = np.random.default_rng(seed)
    return np.abs(positions) * rng.choice([-1, 1], size=len(predictions))


def buy_and_hold(predictions):
    """Always hold one unit of long exposure in the simulator."""
    return np.ones(len(predictions))


def no_trade(predictions):
    """Always remain flat."""
    return np.zeros(len(predictions))


# ==================== Backtesting ====================

def _array(values, name):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} must be a nonempty 1D array.")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values.")
    return values


def backtest(predictions, labels, strategy, cost=0.0, close_final=True):
    """Evaluate a position strategy and return per-step arrays and metrics.

    cost=0.001 means 0.1% per one-way unit of traded exposure.
    Starts flat; by default closes any remaining position at the end.
    Turnover uses changes in target exposure, not simulated order fills.
    Compounding assumes positions are fractions of current capital.
    A nonpositive equity factor terminates the compounded equity at zero.
    """
    predictions = _array(predictions, "predictions")
    labels = _array(labels, "labels")
    if predictions.size != labels.size:
        raise ValueError("Predictions and labels must have equal length.")
    if not np.isfinite(cost) or cost < 0:
        raise ValueError("Cost must be finite and nonnegative.")
    if not callable(strategy):
        raise TypeError("Strategy must be callable.")

    positions = _array(strategy(predictions), "positions")
    if positions.size != labels.size:
        raise ValueError("Strategy must return one position per label.")

    gross_pnl = positions * labels
    turnover = np.abs(np.diff(positions, prepend=0.0))
    if close_final:
        turnover[-1] += abs(positions[-1])

    transaction_costs = cost * turnover
    net_pnl = gross_pnl - transaction_costs
    cumulative_pnl = np.cumsum(net_pnl)

    # Do not compound a bankrupt strategy back into positive equity.
    equity = np.cumprod(np.maximum(1.0 + net_pnl, 0.0))
    peak = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    drawdown = equity / peak - 1.0

    active = positions != 0
    num_active = int(active.sum())
    wins = gross_pnl > 0

    return {
        "positions": positions,
        "gross_pnl": gross_pnl,
        "net_pnl": net_pnl,
        "turnover": turnover,
        "transaction_costs": transaction_costs,
        "cumulative_pnl": cumulative_pnl,
        "equity": equity,
        "drawdown": drawdown,
        "total_gross_pnl": float(gross_pnl.sum()),
        "total_net_pnl": float(net_pnl.sum()),
        "total_costs": float(transaction_costs.sum()),
        "total_turnover": float(turnover.sum()),
        "compounded_return": float(equity[-1] - 1),
        "max_drawdown": float(-drawdown.min()),
        "num_samples": labels.size,
        "num_active": num_active,
        "coverage": float(active.mean()),
        "winning_ratio": float(wins[active].mean()) if num_active else np.nan,
    }


def pnl(predictions, labels, strategy, cost=0.0, close_final=True):
    """Return the per-interval net PnL array."""
    return backtest(predictions, labels, strategy, cost, close_final)["net_pnl"]


def compare_strategies(predictions, labels, strategies, cost=0.0, close_final=True):
    """Evaluate a dictionary mapping strategy names to callables."""
    return {
        name: backtest(predictions, labels, strategy, cost, close_final)
        for name, strategy in strategies.items()
    }


def random_baseline(
    predictions, labels, num_runs=1000, coverage=1.0, cost=0.0,
    seed=42, reference_strategy=None, close_final=True,
):
    """Return additive net PnL across independent random strategy runs.

    If reference_strategy is supplied, match its exposure magnitude and
    trading timestamps instead of drawing positions using coverage.
    Turnover may still differ, because directions are randomized.
    """
    if not isinstance(num_runs, (int, np.integer)) or num_runs < 1:
        raise ValueError("num_runs must be a positive integer.")
    rng = np.random.default_rng(seed)
    totals = np.empty(num_runs)
    for i in range(num_runs):
        run_seed = int(rng.integers(0, 2**63 - 1))
        if reference_strategy is None:
            def strategy(x):
                return random_strategy(x, coverage, run_seed)
        else:
            def strategy(x):
                return random_direction_strategy(x, reference_strategy, run_seed)
        totals[i] = pnl(predictions, labels, strategy, cost, close_final).sum()
    return totals


# ==================== Reporting ====================

def print_backtest(results):
    """Print results from compare_strategies."""
    print(
        f"{'Strategy':<24} | {'Net PnL':>10} | {'Compounded':>11} | "
        f"{'Max DD':>9} | {'Coverage':>9} | {'Gross win':>10}"
    )
    print("-" * 89)
    for name, stats in results.items():
        print(
            f"{name:<24} | {stats['total_net_pnl']:>10.2%} | "
            f"{stats['compounded_return']:>11.2%} | "
            f"{stats['max_drawdown']:>9.2%} | {stats['coverage']:>9.2%} | "
            f"{stats['winning_ratio']:>10.2%}"
        )


def plot_pnls(results, timestamps=None, compounded=False, plot_path=None):
    """Plot comparison results or a dictionary of per-step PnL arrays."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from pathlib import Path

    fig, ax = plt.subplots(figsize=(14, 6))
    for name, stats in results.items():
        profits = stats["net_pnl"] if isinstance(stats, dict) else _array(stats, name)
        if compounded:
            cumulative = np.cumprod(np.maximum(1 + profits, 0)) - 1
        else:
            cumulative = np.cumsum(profits)
        x = np.arange(len(profits)) if timestamps is None else timestamps
        if len(x) != len(profits):
            raise ValueError("Timestamps must match the number of intervals.")
        ax.plot(x, cumulative, label=name)

    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Interval" if timestamps is None else "Time")
    ax.set_ylabel("Compounded return" if compounded else "Cumulative additive PnL")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Trading Strategy Comparison")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if plot_path is not None:
        path = Path(plot_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)
