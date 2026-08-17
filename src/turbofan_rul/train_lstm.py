"""Train the LSTM baseline for RUL prediction with early stopping, log to MLflow."""

import os
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, mean_squared_error
from dotenv import load_dotenv
import mlflow

from turbofan_rul.data import load_train, load_test
from turbofan_rul.sequences import fit_scaler, make_train_sequences, make_test_sequences
from turbofan_rul.model import RULLSTM


# --- Config -------------------------------------------------------------------
SEQ_LEN = 30
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
EPOCHS = 60                # upper limit — early stopping will stop us sooner
PATIENCE = 5               # stop if val_rmse hasn't improved for this many epochs
VAL_FRACTION = 0.2         # fraction of TRAINING engines held out for validation
RUL_CLIP = 125
DATASET = "FD001"
SEED = 42

# --- MLflow setup -------------------------------------------------------------
load_dotenv()
mlflow.set_tracking_uri("https://dagshub.com/SahanDurak/turbofan-rul-prediction.mlflow")
mlflow.set_experiment("lstm")


def split_engines(train_df, val_fraction: float, seed: int):
    """Split training data by engine_id (not by row) to avoid leaking sequences.

    Sequences from the same engine share information — putting some in train
    and others from the same engine in validation would leak. So we split
    engines as whole groups.
    """
    rng = np.random.default_rng(seed)
    all_engines = train_df["engine_id"].unique()
    rng.shuffle(all_engines)
    n_val = int(len(all_engines) * val_fraction)
    val_engines = set(all_engines[:n_val])

    val_mask = train_df["engine_id"].isin(val_engines)
    return train_df[~val_mask].copy(), train_df[val_mask].copy()


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # 1. Load data
    full_train_df = load_train(DATASET)
    test_df, y_test = load_test(DATASET)

    exclude = {"engine_id", "cycle", "rul"}
    feature_cols = [c for c in full_train_df.columns if c not in exclude]

    # 2. Train/val split by engine, then build sequences
    train_df, val_df = split_engines(full_train_df, VAL_FRACTION, SEED)
    print(f"Engines — train: {train_df['engine_id'].nunique()}, "
          f"val: {val_df['engine_id'].nunique()}")

    scaler = fit_scaler(train_df, feature_cols)  # fit ONLY on train subset
    X_train, y_train = make_train_sequences(
        train_df, feature_cols, scaler, seq_len=SEQ_LEN, rul_clip=RUL_CLIP
    )
    X_val, y_val = make_train_sequences(
        val_df, feature_cols, scaler, seq_len=SEQ_LEN, rul_clip=RUL_CLIP
    )
    X_test = make_test_sequences(test_df, feature_cols, scaler, seq_len=SEQ_LEN)
    y_test_clipped = np.minimum(np.asarray(y_test), RUL_CLIP).astype(np.float32)

    print(f"Sequences — train: {X_train.shape}, val: {X_val.shape}, test: {X_test.shape}")

    # 3. Torch tensors
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_np = y_val
    X_test_t = torch.from_numpy(X_test).to(device)

    # 4. Model, loss, optimizer
    model = RULLSTM(
        n_features=len(feature_cols),
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 5. Training loop with early stopping
    with mlflow.start_run(run_name="lstm_early_stopping"):
        mlflow.log_params({
            "seq_len": SEQ_LEN,
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "max_epochs": EPOCHS,
            "patience": PATIENCE,
            "val_fraction": VAL_FRACTION,
            "rul_clip": RUL_CLIP,
            "dataset": DATASET,
            "seed": SEED,
            "n_features": len(feature_cols),
        })

        best_val_rmse = float("inf")
        best_epoch = 0
        best_state = None
        epochs_without_improvement = 0

        for epoch in range(1, EPOCHS + 1):
            # Training
            model.train()
            losses = []
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            train_loss = float(np.mean(losses))

            # Validation
            model.eval()
            with torch.no_grad():
                val_preds = model(X_val_t).cpu().numpy()
            val_rmse = float(np.sqrt(mean_squared_error(y_val_np, val_preds)))

            print(
                f"Epoch {epoch:2d}/{EPOCHS} | train_loss={train_loss:7.2f} | "
                f"val_rmse={val_rmse:.2f}"
            )
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("val_rmse", val_rmse, step=epoch)

            # Early stopping bookkeeping
            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= PATIENCE:
                    print(
                        f"Early stopping at epoch {epoch} — "
                        f"no improvement for {PATIENCE} epochs "
                        f"(best was epoch {best_epoch}, val_rmse={best_val_rmse:.2f})"
                    )
                    break

        # 6. Restore best model and evaluate ONCE on test
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            test_preds = model(X_test_t).cpu().numpy()

        test_rmse = float(np.sqrt(mean_squared_error(y_test_clipped, test_preds)))
        test_mae = float(mean_absolute_error(y_test_clipped, test_preds))

        mlflow.log_metric("best_val_rmse", best_val_rmse)
        mlflow.log_metric("best_epoch", best_epoch)
        mlflow.log_metric("test_rmse", test_rmse)
        mlflow.log_metric("test_mae", test_mae)

        # Save best model
        os.makedirs("models", exist_ok=True)
        model_path = "models/lstm_early_stopping.pt"
        torch.save(best_state, model_path)
        mlflow.log_artifact(model_path)

        print(
            f"\nBest epoch: {best_epoch} | val_rmse={best_val_rmse:.2f} | "
            f"test_rmse={test_rmse:.2f} | test_mae={test_mae:.2f}"
        )
        print("Comparison — Random Forest baseline: 17.17 | LSTM (30 epochs): 14.25")


if __name__ == "__main__":
    main()
    