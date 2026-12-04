import torch
import torch.nn as nn
import math


class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.std = math.sqrt(2 / (out_features + in_features))

        self.weights = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weights, mean=0, std=self.std, a=-3 * self.std, b=3 * self.std)

    def forward(self, x: torch.Tensor):
        # y = x @ W^T
        y = x @ self.weights.T

        return y
