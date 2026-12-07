import torch
import torch.nn as nn
from cs336_basics.linear import Linear
import math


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

        x_new_odd = cos * x_odd - sin * x_even
        x_new_even = sin * x_odd + cos * x_even

        x_out = torch.empty_like(x)

        x_out[..., 0::2] = x_new_odd
        x_out[..., 1::2] = x_new_even

        return x_out


def softmax(in_features, dim: int):
    x = in_features - torch.max(in_features, dim=dim, keepdim=True).values
    return torch.exp(x) / torch.sum(torch.exp(x), dim=dim, keepdim=True)


def sca_dot_pro_att(q, k, v, mask):
    d_k = k.shape[-1]

    score = q @ k.transpose(-2, -1) / math.sqrt(d_k)

    if mask is not None:
        score = torch.where(mask, score, torch.tensor(-1e9))

    return softmax(score, -1) @ v


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, theta=None, max_seq_len=None, use_rope=True):
        super().__init__()

        self.d_model = d_model
        self.h = num_heads
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads
        self.theta = theta
        self.max_seq_len = max_seq_len

        self.rope = RoPE(theta, self.d_k, max_seq_len) if use_rope else None
        self.Wq = Linear(d_model, d_model)
        self.Wk = Linear(d_model, d_model)
        self.Wv = Linear(d_model, d_model)
        self.Wo = Linear(d_model, d_model)

    def attention(self, Qi, Ki, Vi):
        score = Qi @ Ki.transpose(-2, -1) / math.sqrt(self.d_k)
        seq_len = score.shape[-1]
        ones = torch.ones(seq_len, seq_len)
        mask = torch.triu(ones, diagonal=1)
        score = score.masked_fill(mask == 1, -1e9)
        return softmax(score, -1) @ Vi

    def multihead(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, token_positions=None):

        Q = Q.reshape(*Q.shape[:-1], self.h, self.d_k)
        K = K.reshape(*K.shape[:-1], self.h, self.d_k)
        V = V.reshape(*V.shape[:-1], self.h, self.d_v)

        Q = Q.transpose(-3, -2)
        K = K.transpose(-3, -2)
        V = V.transpose(-3, -2)

        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(Q.shape[-2])
            token_positions = token_positions.unsqueeze(-2)
            Q = self.rope(Q, token_positions)
            K = self.rope(K, token_positions)

        attn_prob = self.attention(Q, K, V)
        attn_prob = attn_prob.transpose(-3, -2)

        return attn_prob.reshape(*attn_prob.shape[:-2], self.d_model)

    def forward(self, x, token_positions=None):
        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        return self.Wo(self.multihead(Q, K, V, token_positions))


def tranformer_block(
    d_model: int,
    num_heads: int,
    d_ff: int,
    max_seq_len: int,
    theta: float,
    weights: dict[str, torch.Tensor],
    in_features,
):
    x = in_features
    rmsnorm1 = RMSNorm(d_model)
    rmsnorm1.load_state_dict({"gain": weights["ln1.weight"]})
    rmsnorm2 = RMSNorm(d_model)
    rmsnorm2.load_state_dict({"gain": weights["ln2.weight"]})
    MHSA = MultiHeadSelfAttention(d_model, num_heads, theta, max_seq_len)
    MHSA.load_state_dict(
        {
            "Wq.weight": weights["attn.q_proj.weight"],
            "Wk.weight": weights["attn.k_proj.weight"],
            "Wv.weight": weights["attn.v_proj.weight"],
            "Wo.weight": weights["attn.output_proj.weight"],
        }
    )
    ffn = SwiGLU(d_model, d_ff)
    ffn.load_state_dict(
        {
            "W1.weight": weights["ffn.w1.weight"],
            "W2.weight": weights["ffn.w2.weight"],
            "W3.weight": weights["ffn.w3.weight"],
        }
    )

    x = x + MHSA(rmsnorm1(x))
    x = x + ffn(rmsnorm2(x))

    return x
