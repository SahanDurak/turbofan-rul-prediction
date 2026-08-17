"""Baseline RUL prediction model: RandomForest on FD001."""
from dotenv import load_dotenv
import mlflow
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

from turbofan_rul.data import load_train, load_test, SENSOR_COLS, OP_SETTING_COLS

load_dotenv()

# --- Config ---
FD = "FD001"
RUL_CLIP = 125  # Standard trick: RUL values > 125 are hard to predict
FEATURE_COLS = OP_SETTING_COLS + SENSOR_COLS
RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 10,
    "random_state": 42,
    "n_jobs": -1,
}


def prepare_train(df):
    """Extract features, target, and apply RUL clipping."""
    X = df[FEATURE_COLS].values
    y = np.minimum(df["rul"].values, RUL_CLIP)
    return X, y


def prepare_test(test_df, true_rul):
    """For test set, keep only the LAST cycle per engine and match with true RUL."""
    last_cycles = test_df.groupby("engine_id").tail(1).sort_values("engine_id")
    X = last_cycles[FEATURE_COLS].values
    y = np.minimum(true_rul.values, RUL_CLIP)
    return X, y


def main():
    print("Loading data...")
    train_df = load_train(FD)
    test_df, true_rul = load_test(FD)

    X_train, y_train = prepare_train(train_df)
    X_test, y_test = prepare_test(test_df, true_rul)

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    mlflow.set_experiment("baseline-rf")
    with mlflow.start_run(run_name=f"rf_{FD}") as run:
        # Log params
        mlflow.log_params(RF_PARAMS)
        mlflow.log_param("dataset", FD)
        mlflow.log_param("rul_clip", RUL_CLIP)
        mlflow.log_param("n_features", len(FEATURE_COLS))

        # Train
        print("Training RandomForest...")
        model = RandomForestRegressor(**RF_PARAMS)
        model.fit(X_train, y_train)

        # Evaluate on train (sanity check) and test
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
        test_mae = mean_absolute_error(y_test, test_pred)

        mlflow.log_metric("train_rmse", train_rmse)
        mlflow.log_metric("test_rmse", test_rmse)
        mlflow.log_metric("test_mae", test_mae)

        print(f"Train RMSE: {train_rmse:.2f}")
        print(f"Test RMSE:  {test_rmse:.2f}")
        print(f"Test MAE:   {test_mae:.2f}")
        print(f"Run ID: {run.info.run_id}")


if __name__ == "__main__":
    main()
