from torch.nn import Module
import torch
import math
import torch.nn.functional as F


class MultiHeadAttention(Module):
    def __init__(
        self,
        d_model: int,
        q: int,
        v: int,
        h: int,
        device: str,
        mask: bool = False,
        dropout: float = 0.1,
    ):
        super(MultiHeadAttention, self).__init__()

        self.W_q = torch.nn.Linear(d_model, q * h)
        self.W_k = torch.nn.Linear(d_model, q * h)
        self.W_v = torch.nn.Linear(d_model, v * h)
        self.W_o = torch.nn.Linear(v * h, d_model)

        self.device = device
        self._h = h
        self._q = q
        self.mask = mask
        self.dropout = torch.nn.Dropout(p=dropout)
        self.score = None

    def forward(self, x, stage):
        """
        x: (B, T, d_model)
        """
        Q = torch.cat(self.W_q(x).chunk(self._h, dim=-1), dim=0)
        K = torch.cat(self.W_k(x).chunk(self._h, dim=-1), dim=0)
        V = torch.cat(self.W_v(x).chunk(self._h, dim=-1), dim=0)

        score = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self._q)
        self.score = score

        if self.mask and stage == "train":
            mask = torch.ones_like(score[0])
            mask = torch.tril(mask, diagonal=0)
            neg_inf = torch.full_like(score, -1e9)
            score = torch.where(mask.unsqueeze(0) > 0, score, neg_inf)

        score = F.softmax(score, dim=-1)
        score = self.dropout(score)

        attention = torch.matmul(score, V)
        attention_heads = torch.cat(attention.chunk(self._h, dim=0), dim=-1)
        self_attention = self.W_o(attention_heads)

        return self_attention, self.score