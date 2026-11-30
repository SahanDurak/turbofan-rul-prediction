"""Train LSTM with physics-aware (monotonicity) loss, log to MLflow.

Usage:
    uv run python -m turbofan_rul.train_physics --lambda-mono 1.0 --seed 42
    uv run python -m turbofan_rul.train_physics --lambda-mono 0   # plain MSE baseline
"""

import argparse
import copy
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error
from dotenv import load_dotenv
import mlflow

from turbofan_rul.data import load_train, load_test
from turbofan_rul.sequences import fit_scaler, make_train_pairs, make_test_sequences
from turbofan_rul.model import RULLSTM
from turbofan_rul.losses import PhysicsAwareLoss
from turbofan_rul.metrics import nasa_score
from turbofan_rul.train_lstm import split_engines


# --- Config (same as LSTM baseline) --------------------------------------------
SEQ_LEN = 30
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
EPOCHS = 60
PATIENCE = 5
VAL_FRACTION = 0.2
RUL_CLIP = 125
DATASET = "FD001"


def predict_pairs(model, X_t, X_next):
    """Predict RUL for both windows of each pair in a single forward pass."""
    preds = model(torch.cat([X_t, X_next]))
    n = X_t.shape[0]
    return preds[:n], preds[n:]


def evaluate_pairs(model, X_t, X_next, y_t, tol: float = 1.0):
    """Return RMSE and monotonicity metrics on a set of window pairs.

    A violation only counts if the predicted RUL rises by more than `tol`
    cycles — tiny jitter (e.g. +0.1 on the 125 plateau) is ignored.
    The degradation-zone rate only looks at pairs where true RUL < RUL_CLIP,
    i.e. where the engine is actually wearing out.
    """
    model.eval()
    with torch.no_grad():
        p_t, p_next = predict_pairs(model, X_t, X_next)
    p_t, p_next = p_t.cpu().numpy(), p_next.cpu().numpy()

    rmse = float(np.sqrt(mean_squared_error(y_t, p_t)))
    increase = p_next - p_t
    violations = increase > tol
    degr = y_t < RUL_CLIP

    violation_rate = float(violations.mean())
    violation_rate_degr = float(violations[degr].mean())
    violation_mean = float(np.maximum(increase, 0).mean())
    return rmse, violation_rate, violation_rate_degr, violation_mean


def main(lambda_mono: float, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    load_dotenv()
    mlflow.set_tracking_uri("https://dagshub.com/SahanDurak/turbofan-rul-prediction.mlflow")
    mlflow.set_experiment("lstm_physics")

    # 1. Data
    full_train_df = load_train(DATASET)
    test_df, y_test = load_test(DATASET)
    exclude = {"engine_id", "cycle", "rul"}
    feature_cols = [c for c in full_train_df.columns if c not in exclude]

    train_df, val_df = split_engines(full_train_df, VAL_FRACTION, seed)
    scaler = fit_scaler(train_df, feature_cols)

    Xt_tr, Xn_tr, yt_tr, yn_tr = make_train_pairs(train_df, feature_cols, scaler, SEQ_LEN, RUL_CLIP)
    Xt_va, Xn_va, yt_va, _ = make_train_pairs(val_df, feature_cols, scaler, SEQ_LEN, RUL_CLIP)
    X_test = make_test_sequences(test_df, feature_cols, scaler, SEQ_LEN)
    y_test_clipped = np.minimum(np.asarray(y_test), RUL_CLIP).astype(np.float32)

    print(f"Pairs — train: {Xt_tr.shape[0]}, val: {Xt_va.shape[0]} | test engines: {X_test.shape[0]}")

    # 2. Tensors
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | lambda_mono={lambda_mono} | seed={seed}")

    train_ds = TensorDataset(*(torch.from_numpy(a) for a in (Xt_tr, Xn_tr, yt_tr, yn_tr)))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    Xt_va_t = torch.from_numpy(Xt_va).to(device)
    Xn_va_t = torch.from_numpy(Xn_va).to(device)
    X_test_t = torch.from_numpy(X_test).to(device)

    # 3. Model, loss, optimizer
    model = RULLSTM(len(feature_cols), HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(device)
    loss_fn = PhysicsAwareLoss(lambda_mono=lambda_mono)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 4. Training with early stopping
    with mlflow.start_run(run_name=f"physics_lambda{lambda_mono}_seed{seed}"):
        mlflow.log_params({
            "lambda_mono": lambda_mono, "seed": seed, "seq_len": SEQ_LEN,
            "hidden_size": HIDDEN_SIZE, "num_layers": NUM_LAYERS, "dropout": DROPOUT,
            "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
            "max_epochs": EPOCHS, "patience": PATIENCE, "rul_clip": RUL_CLIP,
            "dataset": DATASET,
        })

        best_val_rmse, best_epoch, best_state, bad_epochs = float("inf"), 0, None, 0

        for epoch in range(1, EPOCHS + 1):
            model.train()
            mse_sum, mono_sum, n_batches = 0.0, 0.0, 0
            for xt, xn, yt, yn in train_loader:
                xt, xn, yt, yn = xt.to(device), xn.to(device), yt.to(device), yn.to(device)
                optimizer.zero_grad()
                p_t, p_next = predict_pairs(model, xt, xn)
                total, mse, mono = loss_fn(p_t, p_next, yt, yn)
                total.backward()
                optimizer.step()
                mse_sum += mse.item()
                mono_sum += mono.item()
                n_batches += 1

            train_mse, train_mono = mse_sum / n_batches, mono_sum / n_batches
            val_rmse, val_viol_rate, val_viol_degr, val_viol_mean = evaluate_pairs(model, Xt_va_t, Xn_va_t, yt_va)

            print(
                f"Epoch {epoch:2d} | train_mse={train_mse:7.2f} | train_mono={train_mono:6.3f} | "
                f"val_rmse={val_rmse:5.2f} | val_viol={val_viol_rate:5.1%} | degr_viol={val_viol_degr:5.1%}"
            )
            mlflow.log_metrics({
                "train_mse": train_mse, "train_mono_penalty": train_mono,
                "val_rmse": val_rmse, "val_violation_rate": val_viol_rate,
                "val_violation_mean": val_viol_mean,
                "val_violation_rate_degr": val_viol_degr,
            }, step=epoch)

            if val_rmse < best_val_rmse:
                best_val_rmse, best_epoch, bad_epochs = val_rmse, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad_epochs += 1
                if bad_epochs >= PATIENCE:
                    print(f"Early stopping at epoch {epoch} (best: epoch {best_epoch})")
                    break

        # 5. Final evaluation with best model
        model.load_state_dict(best_state)
        _, val_viol_rate, val_viol_degr, val_viol_mean = evaluate_pairs(model, Xt_va_t, Xn_va_t, yt_va)
        model.eval()
        with torch.no_grad():
            test_preds = model(X_test_t).cpu().numpy()

        test_rmse = float(np.sqrt(mean_squared_error(y_test_clipped, test_preds)))
        test_mae = float(mean_absolute_error(y_test_clipped, test_preds))
        test_nasa = nasa_score(y_test_clipped, test_preds)

        mlflow.log_metrics({
            "best_epoch": best_epoch, "best_val_rmse": best_val_rmse,
            "best_val_violation_rate": val_viol_rate, "best_val_violation_mean": val_viol_mean,
            "best_val_violation_rate_degr": val_viol_degr,
            "test_rmse": test_rmse, "test_mae": test_mae, "test_nasa_score": test_nasa,
        })

        os.makedirs("models", exist_ok=True)
        model_path = f"models/lstm_physics_lambda{lambda_mono}_seed{seed}.pt"
        torch.save(best_state, model_path)
        mlflow.log_artifact(model_path)
        
        print(
            f"\nBest epoch {best_epoch} | test_rmse={test_rmse:.2f} | test_mae={test_mae:.2f} | "
            f"nasa={test_nasa:.0f} | val_violations={val_viol_rate:.1%} | "
            f"degr_violations={val_viol_degr:.1%}"
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lambda-mono", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.lambda_mono, args.seed)