import numpy as np
import torch
from torch.utils.data import Dataset


class TimeSeriesDataset(Dataset):
    """
    Input:
        X: list or array of shape (N, C, L)
        y: list or array of shape (N,)
    Output per item:
        x_i: torch.float32 tensor of shape (C, L)
        y_i: torch.long tensor
    """

    def __init__(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)

        if X.ndim != 3:
            raise ValueError(
                f"Expected X to have shape (N, C, L), but got {X.shape}. "
                "Check .ts parsing and sequence lengths."
            )

        mean = X.mean(axis=2, keepdims=True)
        std = X.std(axis=2, keepdims=True)
        X = (X - mean) / (std + 1e-8)
        X = np.nan_to_num(X)

        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
