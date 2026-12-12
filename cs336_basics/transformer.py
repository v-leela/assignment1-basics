import torch
import torch.nn as nn
from cs336_basics.linear import Linear
import math
import numpy as np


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
        score = score.masked_fill(mask.to(score.device) == 1, -1e9)
        return softmax(score, -1) @ Vi

    def multihead(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, token_positions=None):
        # slow way(without rope)
        """heads = []
        for i in range(self.h):
            Qi = Q[..., i * self.d_k : (i + 1) * self.d_k]
            Ki = K[..., i * self.d_k : (i + 1) * self.d_k]
            Vi = V[..., i * self.d_v : (i + 1) * self.d_v]
            head_i = self.attention(Qi, Ki, Vi)
            heads.append(head_i)

        return torch.concat(heads, dim=-1)"""

        # fast way
        Q = Q.reshape(*Q.shape[:-1], self.h, self.d_k)
        K = K.reshape(*K.shape[:-1], self.h, self.d_k)
        V = V.reshape(*V.shape[:-1], self.h, self.d_v)

        Q = Q.transpose(-3, -2)
        K = K.transpose(-3, -2)
        V = V.transpose(-3, -2)

        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(Q.shape[-2])  # for the num_heads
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


"""def tranformer_block(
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

    return x"""


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, max_seq_len: int, theta: float):
        super().__init__()

        self.rmsnorm1 = RMSNorm(d_model)
        self.rmsnorm2 = RMSNorm(d_model)
        self.MHSA = MultiHeadSelfAttention(d_model, num_heads, theta, max_seq_len)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x, token_positions=None):
        x = x + self.MHSA(self.rmsnorm1(x), token_positions)
        x = x + self.ffn(self.rmsnorm2(x))
        return x


class TranformerLM(nn.Module):
    def __init__(self, vocab_size, context_length, num_layers, d_model, num_heads, d_ff, rope_theta):
        super().__init__()

        self.vocab_size = vocab_size
        self.context_length = context_length
        self.num_layers = num_layers
        self.token_embd = Embedding(num_embeddings=vocab_size, embedding_dim=d_model)
        self.transformer_layers = nn.ModuleList(
            [
                TransformerBlock(d_model, num_heads, d_ff, max_seq_len=context_length, theta=rope_theta)
                for _ in range(num_layers)
            ]
        )
        self.rmsnorm_final = RMSNorm(d_model)
        self.linear_lm = Linear(d_model, vocab_size)

    def forward(self, in_indices, token_positions=None):
        embdings = self.token_embd(in_indices)  # embeddings for those token ids
        x = embdings

        for block in self.transformer_layers:
            x = block(x, token_positions)

        x = self.rmsnorm_final(x)
        x = self.linear_lm(x)  # logits

        return x


""" def cross_entropy_loss(pred_logits, targets):
    # pred_logits : (B, T,vocab_size)
    # targets : (B,T)
    batch = torch.arange(targets.shape[0])
    max_o = torch.max(pred_logits, dim=-1, keepdim=True).values  # (B,T,1)
    target_logit = pred_logits[batch, targets]  # (B,T)
    loss_vector_each_batch = (
        max_o.squeeze(-1) - target_logit + torch.log(torch.sum(torch.exp(pred_logits - max_o), dim=-1))
    )  # (B,T)

    return loss_vector_each_batch.mean() """


def cross_entropy_loss(pred_logits, targets):
    # pred_logits : (B, T, vocab_size)
    # targets : (B, T)

    max_o = torch.max(pred_logits, dim=-1, keepdim=True).values  # (B, T, 1)

    target_logit = pred_logits.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)  # (B, T)

    loss_vector_each_batch = (
        max_o.squeeze(-1) - target_logit + torch.log(torch.sum(torch.exp(pred_logits - max_o), dim=-1))
    )  # (B, T)

    return loss_vector_each_batch.mean()


# from the assignment
class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]  # Get the learning rate.
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]  # Get state associated with p.
                t = state.get("t", 0)  # Get iteration number from the state, or 0.
                grad = p.grad.data  # Get the gradient of loss with respect to p.
                p.data -= lr / math.sqrt(t + 1) * grad  # Update weight tensor in-place.
                state["t"] = t + 1  # Increment iteration number.
        return loss


class AdamOptimizer(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            alpha = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            decay_rate = group["weight_decay"]
            for p in group["params"]:
                if p.grad is not None:
                    state = self.state[p]
                    if len(state) == 0:  # initialization
                        state["m"] = torch.zeros_like(p)  # first moment estimate
                        state["v"] = torch.zeros_like(p)  # second moment estimate
                        state["t"] = 0  # step number
                    state["t"] += 1
                    t = state["t"]
                    m = state["m"]
                    v = state["v"]
                    g = p.grad.data
                    alpha_t = alpha * (math.sqrt(1 - beta2**t) / (1 - beta1**t))

                    # applying weight decay
                    p.data.mul_(1 - alpha * decay_rate)

                    # updating the moments
                    m = beta1 * m + (1 - beta1) * g
                    v = beta2 * v + (1 - beta2) * g**2
                    state["m"], state["v"] = m, v
                    # or update in place
                    # m.mul_(beta1).add_(g, alpha=1 - beta1)
                    # v.mul_(beta2).addcmul_(g, g, value=1 - beta2)

                    # moment-adjusted weight updates
                    p.data -= alpha_t * m / (v**0.5 + eps)

        return loss


def lr_scheduling(it, max_learning_rate, min_learning_rate, warmup_iters, cosine_cycle_iters):
    if it < warmup_iters:
        return max_learning_rate * it / warmup_iters
    if warmup_iters <= it <= cosine_cycle_iters:
        return min_learning_rate + 0.5 * (
            1 + math.cos(math.pi * (it - warmup_iters) / (cosine_cycle_iters - warmup_iters))
        ) * (max_learning_rate - min_learning_rate)
    return min_learning_rate


def gradient_clipping(parameters, max_l2_norm, eps=1e-6):
    grads = list(p.grad for p in parameters if p.grad is not None)
    grads_norm = torch.sqrt(sum(torch.sum(g**2) for g in grads))
    if grads_norm >= max_l2_norm:
        with torch.no_grad():
            for g in grads:
                g.mul_(max_l2_norm / (grads_norm + eps))


def data_loading(dataset, batch_size, context_length, device):
    valid_init = np.random.randint(0, len(dataset) - context_length, size=batch_size)

    x = np.stack([dataset[i : i + context_length] for i in valid_init])
    y = np.stack([dataset[i + 1 : i + context_length + 1] for i in valid_init])

    return (torch.tensor(x, dtype=torch.long, device=device), torch.tensor(y, dtype=torch.long, device=device))


def save_checkpoint(model, optimizer, iteration, out):
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "iteration": iteration}
    return torch.save(state, out)


def load_checkpoint(src, model, optimizer):
    state = torch.load(src)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    return state["iteration"]


def SiLU(x):
    return x / (1 + torch.exp(-x))
