# Turbofan RUL Prediction

Predicting the **Remaining Useful Life (RUL)** of jet engines on the NASA C-MAPSS dataset — with a **physics-aware loss** that encodes a simple fact the data doesn't: *an engine cannot heal itself*. Standard models optimize RMSE and happily predict that an engine gains life from one cycle to the next. This project penalizes that during training and measures what it costs in accuracy.

Everything is tracked and reproducible: data versioned with **DVC**, every run logged to **MLflow** on **DagsHub**, environment pinned with **uv**.

## Results (FD001)

| Model | Test RMSE ↓ | Test MAE ↓ | NASA score ↓ | RUL increases ↓ |
|---|---|---|---|---|
| Random Forest (rolling features) | 17.17 | – | – | – |
| LSTM (MSE only, λ=0) | **13.45** | 10.63 | **284** | 12.8 % |
| LSTM + physics loss (λ=10) | 13.69 | **10.49** | 338 | 9.5 % |
| LSTM + physics loss (λ=100) | 14.38 | 10.95 | 400 | **8.2 %** |

*RUL increases* = share of consecutive validation cycles in the degradation phase (true RUL < 125) where the predicted RUL rises by more than 1 cycle. Single seed (42) — multi-seed runs are on the roadmap.

**Takeaway:** the physics loss works — it cuts physically impossible predictions by ~35 % — but trades off some accuracy. A clear accuracy/plausibility trade-off, controlled by λ.

![RUL trajectory](reports/figures/rul_trajectory.png)

![Trade-off](reports/figures/tradeoff.png)

## How it works

1. **Windows.** Each engine's sensor history is cut into sliding windows of 30 cycles. The label is the RUL at the last cycle, clipped at 125 (early life is indistinguishable from "healthy").
2. **No leakage.** Train/validation split is done by *engine*, not by row, and the scaler is fit on training engines only.
3. **Pairs.** For the physics loss, the model sees two consecutive windows (cycle *t* and *t+1*) of the same engine.
4. **Loss.**

   ```
   loss = MSE + λ · mean( relu(RUL_pred(t+1) − RUL_pred(t))² )
   ```

   Zero penalty when the predicted RUL goes down, quadratic penalty when it goes up.
5. **Evaluation.** RMSE and MAE on the official test set, plus the **NASA score** (PHM08), which punishes *late* predictions harder than early ones — a late prediction means the engine fails before maintenance.

## Getting started

```bash
git clone https://github.com/SahanDurak/turbofan-rul-prediction.git
cd turbofan-rul-prediction
uv sync
```

Pull the data from DagsHub (needs a free DagsHub token):

```bash
uv run dvc remote modify origin --local access_key_id <TOKEN>
uv run dvc remote modify origin --local secret_access_key <TOKEN>
uv run dvc pull
```

For MLflow logging, create a `.env`:

```
MLFLOW_TRACKING_USERNAME=<your DagsHub user>
MLFLOW_TRACKING_PASSWORD=<TOKEN>
```

Train and plot:

```bash
uv run python -m turbofan_rul.train_physics --lambda-mono 0     # baseline
uv run python -m turbofan_rul.train_physics --lambda-mono 100   # physics-aware
uv run python -m turbofan_rul.plots                             # README figures
```

All runs: [MLflow on DagsHub](https://dagshub.com/SahanDurak/turbofan-rul-prediction.mlflow)

## File structure

```
.
├── data/raw/CMaps.dvc            # DVC pointer to the C-MAPSS dataset
├── notebooks/
│   ├── 01_eda.ipynb              # EDA: RUL labels, sensor analysis
│   └── 02_sequences_check.ipynb  # Sanity checks for window building
├── reports/figures/              # Plots used in this README
├── src/turbofan_rul/
│   ├── data.py                   # Load C-MAPSS files, compute RUL labels
│   ├── features.py               # Rolling-window features (Random Forest)
│   ├── sequences.py              # Scaling, sliding windows, consecutive pairs
│   ├── model.py                  # LSTM regressor
│   ├── losses.py                 # Physics-aware monotonicity loss
│   ├── metrics.py                # NASA score
│   ├── train_baseline.py         # Random Forest baseline
│   ├── train_features.py         # Random Forest + rolling features
│   ├── train_lstm.py             # LSTM with early stopping
│   ├── train_physics.py          # LSTM + physics loss, λ via CLI
│   └── plots.py                  # Generate README figures
├── pyproject.toml
└── uv.lock
```

## Roadmap

- [x] MLOps scaffolding (uv, DVC, MLflow via DagsHub)
- [x] EDA + Random Forest baseline
- [x] LSTM with early stopping
- [x] Physics-aware monotonicity loss + NASA score
- [ ] Multi-seed runs for robust comparison
- [ ] Early stopping on a combined accuracy/plausibility criterion
- [ ] FD002–FD004 (multiple operating conditions)
- [ ] Cost-based evaluation vs. fixed-interval maintenance
- [ ] Tests + CI

## Dataset

A. Saxena, K. Goebel, D. Simon, N. Eklund, *"Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation"*, PHM 2008. NASA Prognostics Data Repository.

## License

MIT