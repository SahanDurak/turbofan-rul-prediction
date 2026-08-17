"""Feature-engineered RUL prediction: RandomForest with rolling stats on FD001."""
from dotenv import load_dotenv
import mlflow
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

from turbofan_rul.data import load_train, load_test, SENSOR_COLS, OP_SETTING_COLS
from turbofan_rul.features import add_rolling_features, get_feature_cols

load_dotenv()

# --- Config ---
FD = "FD001"
RUL_CLIP = 125
WINDOWS = (5, 10, 20)
BASE_COLS = OP_SETTING_COLS + SENSOR_COLS
FEATURE_COLS = BASE_COLS + get_feature_cols(windows=WINDOWS)
RF_PARAMS = {
    "n_estimators": 100,
    "min_samples_leaf": 20,
    "max_depth": 6,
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

    print("Adding rolling features...")
    train_df = add_rolling_features(train_df, windows=WINDOWS)
    test_df = add_rolling_features(test_df, windows=WINDOWS)

    X_train, y_train = prepare_train(train_df)
    X_test, y_test = prepare_test(test_df, true_rul)

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    mlflow.set_experiment("feature-engineering-rf")
    with mlflow.start_run(run_name=f"rf_rolling_regularized_{FD}") as run:
        mlflow.log_params(RF_PARAMS)
        mlflow.log_param("dataset", FD)
        mlflow.log_param("rul_clip", RUL_CLIP)
        mlflow.log_param("n_features", len(FEATURE_COLS))
        mlflow.log_param("rolling_windows", str(WINDOWS))

        print("Training RandomForest...")
        model = RandomForestRegressor(**RF_PARAMS)
        model.fit(X_train, y_train)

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
