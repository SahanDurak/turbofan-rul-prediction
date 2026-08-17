"""Data loading utilities for NASA C-MAPSS Turbofan dataset."""
from pathlib import Path
import pandas as pd

# Default location of raw CMAPSS files (relative to project root)
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "CMaps"

# Column names based on the CMAPSS dataset description
INDEX_COLS = ["engine_id", "cycle"]
OP_SETTING_COLS = [f"op_setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + OP_SETTING_COLS + SENSOR_COLS


def _read_cmapss_file(path: Path) -> pd.DataFrame:
    """Read a raw CMAPSS text file into a DataFrame with proper column names."""
    # Files are space-separated with trailing whitespace on each line
    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=ALL_COLS,
        engine="python",
    )
    return df


def load_train(fd: str = "FD001", data_dir: Path | None = None) -> pd.DataFrame:
    """Load a CMAPSS training set and add a computed RUL column.

    In training data, each engine runs until failure, so RUL at any given
    cycle equals (max_cycle_for_that_engine - current_cycle).
    """
    data_dir = data_dir or DEFAULT_DATA_DIR
    df = _read_cmapss_file(data_dir / f"train_{fd}.txt")
    df = _add_rul(df)
    return df


def load_test(fd: str = "FD001", data_dir: Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Load a CMAPSS test set together with its ground-truth RUL values.

    Test engines are cut off before failure. The true remaining RUL at the
    last observed cycle for each engine is provided in a separate file.

    Returns:
        test_df: full test time series (no RUL column).
        true_rul: one RUL value per engine, indexed by engine_id (1..N).
    """
    data_dir = data_dir or DEFAULT_DATA_DIR
    test_df = _read_cmapss_file(data_dir / f"test_{fd}.txt")
    true_rul = pd.read_csv(
        data_dir / f"RUL_{fd}.txt",
        sep=r"\s+",
        header=None,
        names=["rul"],
        engine="python",
    )["rul"]
    # Index runs from 1 so it matches engine_id
    true_rul.index = range(1, len(true_rul) + 1)
    true_rul.index.name = "engine_id"
    return test_df, true_rul


def _add_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Add a Remaining Useful Life column to a training-style DataFrame."""
    max_cycles = df.groupby("engine_id")["cycle"].transform("max")
    df = df.copy()
    df["rul"] = max_cycles - df["cycle"]
    return df
