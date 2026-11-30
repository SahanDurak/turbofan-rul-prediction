"""Generate README figures from trained models and MLflow runs.

Usage:
    uv run python -m turbofan_rul.plots
"""

from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import torch
from dotenv import load_dotenv

from turbofan_rul.data import load_train
from turbofan_rul.model import RULLSTM
from turbofan_rul.sequences import fit_scaler, make_train_sequences
from turbofan_rul.train_lstm import split_engines
from turbofan_rul.train_physics import (
    DATASET, DROPOUT, HIDDEN_SIZE, NUM_LAYERS, RUL_CLIP, SEQ_LEN, VAL_FRACTION,
)

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "reports" / "figures"
MODEL_DIR = ROOT / "models"
SEED = 42


def load_model(lambda_mono: float, n_features: int) -> RULLSTM:
    model = RULLSTM(n_features, HIDDEN_SIZE, NUM_LAYERS, DROPOUT)
    path = MODEL_DIR / f"lstm_physics_lambda{lambda_mono}_seed{SEED}.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def plot_trajectory():
    """True vs. predicted RUL over the life of one validation engine."""
    full = load_train(DATASET)
    cols = [c for c in full.columns if c not in {"engine_id", "cycle", "rul"}]
    train_df, val_df = split_engines(full, VAL_FRACTION, SEED)
    scaler = fit_scaler(train_df, cols)

    # Longest-running validation engine -> shows the full degradation curve
    engine_id = val_df.groupby("engine_id")["cycle"].max().idxmax()
    engine = val_df[val_df["engine_id"] == engine_id].sort_values("cycle")
    X, y = make_train_sequences(engine, cols, scaler, SEQ_LEN, RUL_CLIP)
    cycles = engine["cycle"].values[SEQ_LEN - 1:]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(cycles, y, color="black", lw=2, label="True RUL (clipped at 125)")
    for lam, color in [(0.0, "tab:red"), (100.0, "tab:blue")]:
        model = load_model(lam, len(cols))
        with torch.no_grad():
            pred = model(torch.from_numpy(X)).numpy()
        label = "LSTM (MSE only)" if lam == 0 else f"LSTM + physics loss (λ={lam:g})"
        ax.plot(cycles, pred, color=color, lw=1.3, alpha=0.85, label=label)

    ax.set_xlabel("Cycle")
    ax.set_ylabel("Remaining Useful Life (cycles)")
    ax.set_title(f"Validation engine {engine_id}: predicted vs. true RUL")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(FIG_DIR / "rul_trajectory.png", dpi=150, bbox_inches="tight")
    print(f"Saved {FIG_DIR / 'rul_trajectory.png'}")


def plot_tradeoff():
    """Accuracy vs. physical plausibility for each lambda, pulled from MLflow."""
    load_dotenv()
    mlflow.set_tracking_uri("https://dagshub.com/SahanDurak/turbofan-rul-prediction.mlflow")
    runs = mlflow.search_runs(experiment_names=["lstm_physics"])

    viol_col = "metrics.best_val_violation_rate_degr"
    runs = runs.dropna(subset=[viol_col])  # older runs lack this metric
    runs["lambda"] = runs["params.lambda_mono"].astype(float)
    summary = runs.groupby("lambda")[["metrics.test_rmse", viol_col]].mean()

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    x, y = summary[viol_col] * 100, summary["metrics.test_rmse"]
    ax.plot(x, y, "o-", color="tab:blue", ms=8)
    for lam, xi, yi in zip(summary.index, x, y):
        ax.annotate(f"λ={lam:g}", (xi, yi), textcoords="offset points", xytext=(8, 6))

    ax.set_xlabel("RUL increases in degradation phase (%)  ← more physical")
    ax.set_ylabel("Test RMSE (cycles)  ← more accurate")
    ax.set_title("Accuracy vs. physical plausibility")
    ax.grid(alpha=0.3)
    fig.savefig(FIG_DIR / "tradeoff.png", dpi=150, bbox_inches="tight")
    print(f"Saved {FIG_DIR / 'tradeoff.png'}")


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_trajectory()
    plot_tradeoff()