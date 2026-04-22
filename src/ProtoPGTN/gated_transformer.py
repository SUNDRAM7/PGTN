import csv
import math
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn import Module, ModuleList
from torch.utils.data import DataLoader

from src.utils.helpers import load_ts_file
from src.ProtoPGTN.modules.encoder import Encoder
from src.utils.settings import (
    args,
    dataset_name,
    experiment_run,
    num_classes,
    num_dimensions,
    data_length,
    train_file,
    test_file,
)
from src.utils.TimeSeriesDataset import TimeSeriesDataset


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Gated_Transformer(Module):
    def __init__(
        self,
        d_model: int,
        d_input: int,
        d_channel: int,
        d_output: int,
        d_hidden: int,
        q: int,
        v: int,
        h: int,
        N: int,
        device: str,
        dropout: float = 0.1,
        pe: bool = False,
        mask: bool = False,
        num_prototypes: int = 10,
    ):
        super(Gated_Transformer, self).__init__()

        self.encoder_list_1 = ModuleList(
            [
                Encoder(
                    d_model=d_model,
                    d_hidden=d_hidden,
                    q=q,
                    v=v,
                    h=h,
                    mask=mask,
                    dropout=dropout,
                    device=device,
                )
                for _ in range(N)
            ]
        )

        self.encoder_list_2 = ModuleList(
            [
                Encoder(
                    d_model=d_model,
                    d_hidden=d_hidden,
                    q=q,
                    v=v,
                    h=h,
                    dropout=dropout,
                    device=device,
                )
                for _ in range(N)
            ]
        )

        self.embedding_channel = torch.nn.Linear(d_channel, d_model)
        self.embedding_input = torch.nn.Linear(d_input, d_model)
        self.embed_dropout = torch.nn.Dropout(p=dropout)

        self.gate = torch.nn.Linear(d_model * d_input + d_model * d_channel, 2)
        self.pe = pe
        self._d_input = d_input
        self._d_model = d_model

    def _positional_encoding(self, length, d_model, device):
        pe = torch.zeros(length, d_model, device=device)
        position = torch.arange(0, length, device=device).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2, device=device).float()
            * (-(math.log(10000.0) / d_model))
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(self, x, stage):
        # step-wise
        # score matrix is input, default add mask and pe
        encoding_1 = self.embedding_channel(x)

        if self.pe:
            pe = self._positional_encoding(
                length=self._d_input, d_model=self._d_model, device=x.device
            )
            encoding_1 = encoding_1 + pe.unsqueeze(0)

        encoding_1 = self.embed_dropout(encoding_1)

        for encoder in self.encoder_list_1:
            encoding_1, _ = encoder(encoding_1, stage)

        # channel-wise
        # score matrix is channel-wise, default no mask and pe
        encoding_2 = self.embedding_input(x.transpose(-1, -2))
        encoding_2 = self.embed_dropout(encoding_2)
        for encoder in self.encoder_list_2:
            encoding_2, _ = encoder(encoding_2, stage)
        # 3D to 2D
        encoding_1 = encoding_1.reshape(encoding_1.shape[0], -1)
        encoding_2 = encoding_2.reshape(encoding_2.shape[0], -1)

        # gate
        gate = F.softmax(self.gate(torch.cat([encoding_1, encoding_2], dim=-1)), dim=-1)
        encoding = torch.cat(
            [encoding_1 * gate[:, 0:1], encoding_2 * gate[:, 1:2]], dim=-1
        )

        return encoding
