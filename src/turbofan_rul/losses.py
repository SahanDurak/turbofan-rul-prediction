"""Physics-aware loss for RUL prediction."""

import torch
import torch.nn as nn


class PhysicsAwareLoss(nn.Module):
    """MSE + penalty for physically impossible predictions.

    An engine cannot heal itself, so the predicted RUL for cycle t+1
    must not be higher than for cycle t. Any increase is penalized.

        loss = MSE(t) + MSE(t+1) + lambda * mean(relu(pred_next - pred_t)^2)

    The penalty is squared so it has the same unit (cycles^2) as the MSE.
    """

    def __init__(self, lambda_mono: float = 1.0):
        super().__init__()
        self.lambda_mono = lambda_mono
        self.mse = nn.MSELoss()

    def forward(self, pred_t, pred_next, y_t, y_next):
        mse = (self.mse(pred_t, y_t) + self.mse(pred_next, y_next)) / 2
        violation = torch.relu(pred_next - pred_t)  # > 0 only if RUL goes UP
        mono_penalty = (violation ** 2).mean()
        total = mse + self.lambda_mono * mono_penalty
        return total, mse, mono_penalty


    