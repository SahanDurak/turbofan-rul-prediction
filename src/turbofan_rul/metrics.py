"""Evaluation metrics for RUL prediction."""

import numpy as np


def nasa_score(y_true, y_pred) -> float:
    """Asymmetric scoring function from the PHM08 challenge (lower = better).

    Late predictions (predicted RUL > true RUL) are punished harder than
    early ones, because a late prediction means the engine fails before
    maintenance happens.
    """
    d = np.asarray(y_pred) - np.asarray(y_true)
    scores = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
    return float(scores.sum())