
"""Train the LSTM baseline for RUL prediction, log to MLflow."""

import os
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
EPOCHS = 30
RUL_CLIP = 125
DATASET = "FD001"

# --- MLflow setup -------------------------------------------------------------
load_dotenv()
mlflow.set_tracking_uri("https://dagshub.com/SahanDurak/turbofan-rul-prediction.mlflow")
mlflow.set_experiment("lstm")


def main():
    # 1. Load data
    train_df = load_train(DATASET)
    test_df, y_test = load_test(DATASET)

    exclude = {"engine_id", "cycle", "rul"}
    feature_cols = [c for c in train_df.columns if c not in exclude]

    # 2. Build sequences
    scaler = fit_scaler(train_df, feature_cols)
    X_train, y_train = make_train_sequences(
        train_df, feature_cols, scaler, seq_len=SEQ_LEN, rul_clip=RUL_CLIP
    )
    X_test = make_test_sequences(test_df, feature_cols, scaler, seq_len=SEQ_LEN)
    # Also clip test labels so training and evaluation live on the same scale
    y_test_clipped = np.minimum(np.asarray(y_test), RUL_CLIP).astype(np.float32)

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    # 3. Torch tensors and dataloader
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train),
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    X_test_t = torch.from_numpy(X_test).to(device)
    y_test_t = torch.from_numpy(y_test_clipped).to(device)

    # 4. Model, loss, optimizer
    model = RULLSTM(
        n_features=len(feature_cols),
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 5. Training loop with MLflow
    with mlflow.start_run(run_name="lstm_baseline"):
        # Log hyperparameters
        mlflow.log_params({
            "seq_len": SEQ_LEN,
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "epochs": EPOCHS,
            "rul_clip": RUL_CLIP,
            "dataset": DATASET,
            "n_features": len(feature_cols),
        })

        for epoch in range(1, EPOCHS + 1):
            # Training
            model.train()
            epoch_losses = []
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                preds = model(xb)
                loss = loss_fn(preds, yb)
                loss.backward()
                optimizer.step()
                epoch_losses.append(loss.item())

            train_loss = float(np.mean(epoch_losses))

            # Evaluation
            model.eval()
            with torch.no_grad():
                test_preds = model(X_test_t).cpu().numpy()

            test_rmse = float(np.sqrt(mean_squared_error(y_test_clipped, test_preds)))
            test_mae = float(mean_absolute_error(y_test_clipped, test_preds))

            print(
                f"Epoch {epoch:2d}/{EPOCHS} | "
                f"train_loss={train_loss:.2f} | "
                f"test_rmse={test_rmse:.2f} | test_mae={test_mae:.2f}"
            )

            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("test_rmse", test_rmse, step=epoch)
            mlflow.log_metric("test_mae", test_mae, step=epoch)

        # Save model as artifact
        os.makedirs("models", exist_ok=True)
        model_path = "models/lstm_baseline.pt"
        torch.save(model.state_dict(), model_path)
        mlflow.log_artifact(model_path)

        print(f"\nFinal test RMSE: {test_rmse:.2f} (Baseline Random Forest was 17.17)")


if __name__ == "__main__":
    main()
    