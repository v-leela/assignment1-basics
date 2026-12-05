import torch
import torch.nn as nn
from cs336_basics.linear import Linear


class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()

        self.vocab_size = num_embeddings
        self.d_model = embedding_dim

        self.embd = nn.Parameter(torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype))
        nn.init.trunc_normal_(self.embd, mean=0, std=1, a=-3, b=3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embd[token_ids]


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps

        self.gain = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        og_dtype = x.dtype
        x = x.to(torch.float32)
        rms = torch.sqrt((torch.sum(x**2, dim=2, keepdim=True)) / self.d_model + self.eps)
        x = (x / rms) * self.gain.to(torch.float32)

        return x.to(og_dtype)


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.W1 = Linear(d_model, d_ff)
        self.W3 = Linear(d_model, d_ff)
        self.W2 = Linear(d_ff, d_model)

    def forward(self, x) -> torch.Tensor:
        return self.W2((self.W1(x) * torch.sigmoid(self.W1(x))) * self.W3(x))


class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()

        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        cos, sin = self.generate_cos_sin()
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @staticmethod
    def convert_to_angle(x, theta, d_k):
        i = x // (d_k // 2)
        k = x % (d_k // 2) + 1
        return i / (theta ** ((2 * k - 2) / d_k))

    def generate_cos_sin(self):
        arnum = torch.arange(0, self.max_seq_len * self.d_k // 2)
        converter = torch.vmap(self.convert_to_angle, in_dims=(0, None, None))
        angles = converter(arnum, self.theta, self.d_k)

        return torch.cos(angles).reshape(self.max_seq_len, self.d_k // 2), torch.sin(angles).reshape(
            self.max_seq_len, self.d_k // 2
        )

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        x_odd = x[..., 0::2]
        x_even = x[..., 1::2]

        cos = self.cos[token_positions]
        sin = self.sin[token_positions]

        while cos.ndim < x_odd.ndim:
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)

        x_new_odd = cos * x_odd + sin * x_even
        x_new_even = -sin * x_odd + cos * x_even

        x_out = torch.empty_like(x)

        x_out[..., 0::2] = x_new_odd
        x_out[..., 1::2] = x_new_even

        return x_out
