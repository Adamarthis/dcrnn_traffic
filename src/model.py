"""DCRNN (Li et al., 2018): дифузійна згортка + GRU у схемі encoder–decoder.

Формат тензорів: вхід x (B, T, N, C); вихід (B, H, N) — нормалізована швидкість.
Опорні матриці P_f = D_O^{-1} W, P_b = D_I^{-1} W^T подаються як щільні (N x N) для невеликих N;
для великих мереж замініть torch.matmul на torch.sparse.mm.
"""
from __future__ import annotations
import math
import random
import torch
import torch.nn as nn


class DiffusionConv(nn.Module):
    """sum_k (theta_k1 P_f^k + theta_k2 P_b^k) X, реалізовано конкатенацією степенів і лінійним шаром."""

    def __init__(self, in_dim, out_dim, supports, K, bias_init=0.0):
        super().__init__()
        for i, s in enumerate(supports):
            self.register_buffer(f"support_{i}", torch.as_tensor(s, dtype=torch.float32))
        self.n_support = len(supports)
        self.K = K
        n_mat = self.n_support * K + 1                      # x, P_f^1..K x, P_b^1..K x
        self.weight = nn.Parameter(torch.empty(in_dim * n_mat, out_dim))
        self.bias = nn.Parameter(torch.full((out_dim,), float(bias_init)))
        nn.init.xavier_normal_(self.weight)

    def forward(self, x):                                   # x: (B, N, C)
        outs = [x]
        for i in range(self.n_support):
            P = getattr(self, f"support_{i}")
            xk = x
            for _ in range(self.K):
                xk = torch.matmul(P, xk)                    # (N,N) x (B,N,C) -> (B,N,C)
                outs.append(xk)
        return torch.cat(outs, dim=-1) @ self.weight + self.bias


class DCGRUCell(nn.Module):
    def __init__(self, in_dim, hidden, supports, K):
        super().__init__()
        self.gates = DiffusionConv(in_dim + hidden, 2 * hidden, supports, K, bias_init=1.0)
        self.cand = DiffusionConv(in_dim + hidden, hidden, supports, K, bias_init=0.0)

    def forward(self, x, h):
        r, u = torch.sigmoid(self.gates(torch.cat([x, h], -1))).chunk(2, dim=-1)
        c = torch.tanh(self.cand(torch.cat([x, r * h], -1)))
        return u * h + (1.0 - u) * c


class DCRNN(nn.Module):
    def __init__(self, supports, in_dim, hidden=64, layers=2, K=2, horizon=3):
        super().__init__()
        self.hidden, self.layers, self.horizon = hidden, layers, horizon
        self.enc = nn.ModuleList([DCGRUCell(in_dim if l == 0 else hidden, hidden, supports, K) for l in range(layers)])
        self.dec = nn.ModuleList([DCGRUCell(1 if l == 0 else hidden, hidden, supports, K) for l in range(layers)])
        self.proj = nn.Linear(hidden, 1)

    def forward(self, x, y=None, ymask=None, tf_ratio=0.0):
        B, T, N, _ = x.shape
        h = [x.new_zeros(B, N, self.hidden) for _ in range(self.layers)]
        for t in range(T):                                  # кодувальник
            inp = x[:, t]
            for l, cell in enumerate(self.enc):
                h[l] = cell(inp, h[l])
                inp = h[l]
        inp = x.new_zeros(B, N, 1)                          # GO-символ
        outs = []
        for t in range(self.horizon):                       # декодувальник
            z = inp
            for l, cell in enumerate(self.dec):
                h[l] = cell(z, h[l])
                z = h[l]
            pred = self.proj(z)                             # (B, N, 1)
            outs.append(pred.squeeze(-1))
            if self.training and y is not None and random.random() < tf_ratio:
                truth = y[:, t].unsqueeze(-1)
                use = ymask[:, t].unsqueeze(-1)
                inp = torch.where(use, truth, pred.detach())   # teacher forcing лише там, де факт відомий
            else:
                inp = pred
        return torch.stack(outs, dim=1)                     # (B, H, N)


def scheduled_sampling_ratio(step: int, k: float) -> float:
    """Інверсна сигмоїдна схема: k / (k + exp(step / k)) (Bengio та ін., 2015)."""
    return k / (k + math.exp(min(step / k, 50.0)))


def masked_mae(pred, target, mask):
    m = mask.float()
    return (torch.abs(pred - target) * m).sum() / m.sum().clamp(min=1.0)
