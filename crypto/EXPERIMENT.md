# BTCUSDT 5-minute Transformer Experiment

- **Data:** Binance public BTCUSDT 5-minute kline archives, covering August 2017–October 2026.
- **Run size:** 125,000 most recent candles, producing 99,988 training windows and 25,000 test windows.
- **Test data:** The final chronological 20% of the selected candles. Test windows may use earlier candles as context, but their prediction targets occur after the split.
- **Input:** 12 previous candles (one hour), with seven normalized/log-scaled price, volume, trade-count, and taker-buy features.
- **Labels:** Next-candle return below −0.10% = decrease; above +0.10% = increase; otherwise stationary.
- **Model:** 2 transformer encoder layers, 4 attention heads, 64-dimensional embeddings; 101,699 parameters.
- **Regularization:** Training-only standardization, LayerNorm, 20% dropout, AdamW weight decay, label smoothing, and gradient clipping.
- **Result:** Three epochs completed in about five minutes. Final train loss: `0.77619`; test loss: `0.66230`.

The loss plot is saved at `outputs/experiment_10m/loss_curve.png`.
