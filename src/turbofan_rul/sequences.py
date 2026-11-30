"""Sequence building and feature scaling for LSTM training."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def fit_scaler(train_df: pd.DataFrame, feature_cols: list[str]) -> StandardScaler:
    """Fit a StandardScaler on training features only.

    Fitting only on train data prevents test information from leaking
    into the normalization statistics.
    """
    scaler = StandardScaler()
    scaler.fit(train_df[feature_cols].values)
    return scaler


def make_train_sequences(
    df: pd.DataFrame,
    feature_cols: list[str],
    scaler: StandardScaler,
    seq_len: int = 30,
    rul_clip: int = 125,
) -> tuple[np.ndarray, np.ndarray]:
    """Build overlapping sliding-window sequences from training data.

    For each engine, slide a window of `seq_len` cycles across its lifetime.
    The label is the RUL at the last cycle of the window.

    RUL is clipped at `rul_clip` because very high RUL values are not
    physically meaningful to predict precisely (standard C-MAPSS trick).

    Returns:
        X: shape (n_sequences, seq_len, n_features)
        y: shape (n_sequences,)
    """
    X_list, y_list = [], []

    for engine_id, group in df.groupby("engine_id"):
        group = group.sort_values("cycle")
        features = scaler.transform(group[feature_cols].values)
        rul = np.minimum(group["rul"].values, rul_clip)

        if len(group) < seq_len:
            # Engine too short for a full window — skip
            continue

        for start in range(len(group) - seq_len + 1):
            end = start + seq_len
            X_list.append(features[start:end])
            y_list.append(rul[end - 1])

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)


def make_test_sequences(
    df: pd.DataFrame,
    feature_cols: list[str],
    scaler: StandardScaler,
    seq_len: int = 30,
) -> np.ndarray:
    """Build one sequence per test engine using its LAST `seq_len` cycles.

    Test engines are truncated before failure, so we predict a single RUL
    value per engine (the RUL at the cut-off point).

    If an engine has fewer than `seq_len` cycles, we pad the beginning
    with zeros (which equals the training mean after standardization).

    Returns:
        X: shape (n_engines, seq_len, n_features)
    """
    X_list = []

    for engine_id, group in df.groupby("engine_id"):
        group = group.sort_values("cycle")
        features = scaler.transform(group[feature_cols].values)

        if len(features) >= seq_len:
            X_list.append(features[-seq_len:])
        else:
            pad_rows = seq_len - len(features)
            padding = np.zeros((pad_rows, features.shape[1]), dtype=features.dtype)
            X_list.append(np.vstack([padding, features]))

    return np.array(X_list, dtype=np.float32)


def make_train_pairs(
    df: pd.DataFrame,
    feature_cols: list[str],
    scaler: StandardScaler,
    seq_len: int = 30,
    rul_clip: int = 125,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build pairs of consecutive windows (t, t+1) from the same engine.

    Used by the physics-aware loss: the predicted RUL for window t+1
    must not be higher than for window t (an engine cannot heal itself).

    Returns:
        X_t:    windows ending at cycle t,   shape (n, seq_len, n_features)
        X_next: windows ending at cycle t+1, shape (n, seq_len, n_features)
        y_t:    RUL at cycle t,   shape (n,)
        y_next: RUL at cycle t+1, shape (n,)
    """
    X_t, X_next, y_t, y_next = [], [], [], []

    for engine_id, group in df.groupby("engine_id"):
        group = group.sort_values("cycle")
        features = scaler.transform(group[feature_cols].values)
        rul = np.minimum(group["rul"].values, rul_clip)

        # Need seq_len + 1 cycles to form at least one pair
        if len(group) < seq_len + 1:
            continue

        for start in range(len(group) - seq_len):
            end = start + seq_len
            X_t.append(features[start:end])
            X_next.append(features[start + 1:end + 1])
            y_t.append(rul[end - 1])
            y_next.append(rul[end])

    return (
        np.array(X_t, dtype=np.float32),
        np.array(X_next, dtype=np.float32),
        np.array(y_t, dtype=np.float32),
        np.array(y_next, dtype=np.float32),
    )