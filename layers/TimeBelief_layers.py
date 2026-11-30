"""Horizon-conditioned QKV attention and token normalization."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class DemandCode(nn.Module):
    """Embed the requested forecast horizon."""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, width), nn.GELU(), nn.Linear(width, width))

    @staticmethod
    def descriptor(horizon, seq_len, device, dtype):
        ratio = horizon / seq_len
        log_ratio = math.log1p(ratio)
        return torch.tensor(
            [
                log_ratio,
                ratio / (1.0 + ratio),
                math.log1p(horizon) / math.log(721.0),
                1.0 / (1.0 + ratio),
                math.sin(log_ratio),
                math.cos(log_ratio),
                math.sin(2.0 * log_ratio),
                math.cos(2.0 * log_ratio),
            ],
            device=device,
            dtype=dtype,
        )

    def forward(self, horizon, seq_len, device, dtype, descriptor=None):
        if descriptor is None:
            descriptor = self.descriptor(horizon, seq_len, device, dtype)
        return self.net(descriptor)


class TokenNorm(nn.Module):
    def __init__(self, width, batch_norm=False):
        super().__init__()
        self.batch_norm = batch_norm
        self.norm = nn.BatchNorm1d(width) if batch_norm else nn.LayerNorm(width)

    def forward(self, x):
        if self.batch_norm:
            return self.norm(x.transpose(1, 2)).transpose(1, 2)
        return self.norm(x)


class DemandMemory(nn.Module):
    """Apply conditioned attention over historical patches."""

    def __init__(
        self, width, heads, inner, tokens, dropout, ridge, query_scale, batch_norm=False,
    ):
        super().__init__()
        if width % heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.width, self.heads, self.head_width = width, heads, width // heads
        self.ridge, self.query_scale = ridge, query_scale
        self.norm = TokenNorm(width, batch_norm)
        self.qkv = nn.Linear(width, 3 * width)
        # Each of Q, K, and V receives a condition-dependent gain and offset.
        self.qkv_condition = nn.Linear(width, 6 * width)
        self.alignment = nn.Linear(width, heads)
        self.position_bias = nn.Parameter(torch.zeros(heads, tokens, tokens))
        self.output = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)
        self.attention_dropout = dropout
        self.ff_norm = TokenNorm(width, batch_norm)
        self.ff = nn.Sequential(
            nn.Linear(width, inner),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(inner, width),
        )
        nn.init.normal_(self.qkv_condition.weight, std=0.01)
        nn.init.zeros_(self.qkv_condition.bias)
        nn.init.zeros_(self.alignment.weight)
        nn.init.constant_(self.alignment.bias, -1.0)

    def forward(self, tokens, condition):
        groups, count, width = tokens.shape
        normalized = self.norm(tokens)
        qkv = self.qkv(normalized).reshape(groups, count, 3, self.heads, self.head_width)
        modulation = self.qkv_condition(condition).reshape(
            groups, 2, 3, self.heads, self.head_width
        )
        gain, offset = modulation[:, 0].tanh(), modulation[:, 1]
        qkv = qkv * (1.0 + gain[:, None]) + offset[:, None]
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        alignment = self.alignment(condition).sigmoid() * self.query_scale
        aligned_key = key + alignment[:, :, None, None] * query
        second_moment = aligned_key.float().square().mean(dim=-2, keepdim=True)
        scaled_key = aligned_key * (second_moment + self.ridge).rsqrt().to(aligned_key.dtype)
        memory = F.scaled_dot_product_attention(
            query,
            scaled_key,
            value,
            attn_mask=self.position_bias[None].to(query.dtype),
            dropout_p=self.attention_dropout if self.training else 0.0,
        )
        memory = memory.transpose(1, 2).reshape(groups, count, width)
        tokens = tokens + self.dropout(self.output(memory))
        return tokens + self.dropout(self.ff(self.ff_norm(tokens)))
