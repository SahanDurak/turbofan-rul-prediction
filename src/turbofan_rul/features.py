"""Feature engineering: rolling window statistics per engine."""
import pandas as pd

from turbofan_rul.data import SENSOR_COLS

# Sensors that are constant or near-constant in FD001 (identified during EDA).
# Adding rolling features on these is wasted compute.
CONSTANT_SENSORS_FD001 = [
    "sensor_1", "sensor_5", "sensor_6", "sensor_10",
    "sensor_16", "sensor_18", "sensor_19",
]

# Sensors that actually carry signal (the useful ones)
INFORMATIVE_SENSORS = [s for s in SENSOR_COLS if s not in CONSTANT_SENSORS_FD001]


def add_rolling_features(
    df: pd.DataFrame,
    windows: tuple[int, ...] = (5, 10, 20),
    sensors: list[str] | None = None,
) -> pd.DataFrame:
    """Add rolling mean and std features per engine.

    For each sensor and each window size, two new columns are added:
      {sensor}_rmean_{w}: rolling mean over the last w cycles
      {sensor}_rstd_{w}:  rolling std over the last w cycles

    Rolling is computed per engine_id so no information leaks across engines.
    NaN values at the start of each engine's series (before the window is full)
    are back-filled with the first valid value.
    """
    sensors = sensors or INFORMATIVE_SENSORS
    df = df.copy()
    grouped = df.groupby("engine_id")[sensors]

    new_features = {}
    for w in windows:
        rolled = grouped.rolling(window=w, min_periods=1)
        rmean = rolled.mean().reset_index(level=0, drop=True)
        rstd = rolled.std().reset_index(level=0, drop=True).fillna(0)

        for s in sensors:
            new_features[f"{s}_rmean_{w}"] = rmean[s]
            new_features[f"{s}_rstd_{w}"] = rstd[s]

    df = pd.concat([df, pd.DataFrame(new_features, index=df.index)], axis=1)
    return df


def get_feature_cols(
    windows: tuple[int, ...] = (5, 10, 20),
    sensors: list[str] | None = None,
) -> list[str]:
    """Return the list of feature column names produced by add_rolling_features."""
    sensors = sensors or INFORMATIVE_SENSORS
    cols = []
    for w in windows:
        for s in sensors:
            cols.extend([f"{s}_rmean_{w}", f"{s}_rstd_{w}"])
    return cols
