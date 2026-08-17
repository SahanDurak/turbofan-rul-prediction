"""LSTM model for RUL prediction."""

import torch
import torch.nn as nn


class RULLSTM(nn.Module):
    """LSTM regressor that maps a sequence of sensor readings to a single RUL value.

    Architecture:
        Input  (batch, seq_len, n_features)
        LSTM   (num_layers stacked, hidden_size units each) + dropout between layers
        Take hidden state of the LAST time step
        Linear (hidden_size -> 1)
    """

    def __init__(
        self,
        n_features: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,  # expect (batch, seq, features) instead of (seq, batch, features)
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        lstm_out, _ = self.lstm(x)          # (batch, seq_len, hidden_size)
        last_step = lstm_out[:, -1, :]      # (batch, hidden_size) — take final time step
        return self.head(last_step).squeeze(-1)  # (batch,)
    