"""Pure-ViT and EEG-ConvViT architectures at 10K/100K/1M/10M parameter targets.

Every network accepts [batch, 1, 22, T] raw EEG, outputs four logits.
Pure-ViT: linear projection of 22-channel nonoverlapping temporal EEG patches.
EEG-ConvViT: learned temporal/spatial EEG filtering + temporal tokens.
Both use pre-norm self-attention and feed-forward blocks, classifier token, learned
positional embeddings, and a 4-class head. Architectures trained from scratch.

Actual parameter totals are printed by vit_runner.py and checked against a
specified tolerance. This is a controlled matched-parameter comparison rather
than an assertion that matched parameters imply matched compute or latency.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F

EEG_CHANNELS = 22
NUM_CLASSES = 4

# Each tuple: token embedding dimension, attention heads, encoder depth, temporal
# channels in the ConvViT EEG stem. The 10K models are necessarily very narrow;
# the four models at each tier should be compared on parameter count, MACs,
# training dynamics and accuracy, not just accuracy.
CONFIGS = {
    "purevit": {
        "10k":  dict(dim=14, heads=2, depth=1, patch_samples=25),
        "100k": dict(dim=48, heads=4, depth=3, patch_samples=25),
        "1m":   dict(dim=128, heads=4, depth=5, patch_samples=25),
        "10m":  dict(dim=368, heads=8, depth=6, patch_samples=25),
    },
    "convvit": {
        "10k":  dict(dim=26, heads=2, depth=1, filters=8, n_tokens=20),
        "100k": dict(dim=64, heads=4, depth=2, filters=12, n_tokens=20),
        "1m":   dict(dim=128, heads=4, depth=5, filters=16, n_tokens=20),
        "10m":  dict(dim=368, heads=8, depth=6, filters=24, n_tokens=20),
    },
}
BUDGETS = {"10k": 10_000, "100k": 100_000, "1m": 1_000_000, "10m": 10_000_000}


class SelfAttention(nn.Module):
    """Multi-head attention with PyTorch scaled_dot_product_attention kernels."""
    def __init__(self, dim: int, heads: int, dropout: float = 0.10):
        super().__init__()
        assert dim % heads == 0
        self.dim, self.heads, self.dropout = dim, heads, dropout
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.projection = nn.Linear(dim, dim, bias=True)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(x).view(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        z = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0,
        )
        z = z.transpose(1, 2).reshape(b, n, d)
        return self.proj_drop(self.projection(z))


class EncoderBlock(nn.Module):
    """Pre-normalization ViT encoder (attention + 4x-width GELU MLP)."""
    def __init__(self, dim: int, heads: int, dropout: float = 0.10):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = SelfAttention(dim, heads, dropout)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(4 * dim, dim), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class TransformerReadout(nn.Module):
    """One learned CLS token, positional embeddings, encoder, and classifier."""
    def __init__(self, dim: int, heads: int, depth: int, tokens: int,
                 dropout: float = 0.10):
        super().__init__()
        self.dim, self.n_tokens, self.depth = dim, tokens, depth
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_emb = nn.Parameter(torch.zeros(1, tokens + 1, dim))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[
            EncoderBlock(dim, heads, dropout) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, NUM_CLASSES)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b, n, _ = tokens.shape
        if n != self.n_tokens:
            raise ValueError(f'Expected {self.n_tokens} temporal tokens, got {n}')
        cls = self.cls_token.expand(b, -1, -1)
        tokens = self.drop(torch.cat((cls, tokens), dim=1) + self.pos_emb)
        return self.head(self.norm(self.blocks(tokens)[:, 0]))

    def attention_macs(self) -> int:
        # Only Q @ K^T and attention @ V, not the linear layers; THOP handles
        # Conv2d and nn.Linear parameter operations separately.
        n = self.n_tokens + 1
        return int(self.depth * 2 * n * n * self.dim)


class PureEEGViT(nn.Module):
    """No convolution: each token linearly projects all electrodes over a time patch."""
    def __init__(self, n_times: int, dim: int, heads: int, depth: int,
                 patch_samples: int = 25):
        super().__init__()
        if n_times <= 0:
            raise ValueError('Input length must be positive')
        self.n_times = n_times
        self.patch_samples = patch_samples
        self.n_tokens = math.ceil(n_times / patch_samples)
        self.embed = nn.Linear(EEG_CHANNELS * patch_samples, dim)
        self.readout = TransformerReadout(dim, heads, depth, self.n_tokens)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 1 or x.shape[2] != EEG_CHANNELS:
            raise ValueError('PureEEGViT expects [batch, 1, 22, time]')
        b, _, _, t = x.shape
        if t != self.n_times:
            raise ValueError(f'Expected {self.n_times} samples; received {t}')
        x = x.squeeze(1)
        padding = self.n_tokens * self.patch_samples - t
        if padding:
            x = F.pad(x, (0, padding))
        # [B,22,token,patch] -> [B,token,22*patch]
        x = x.reshape(b, EEG_CHANNELS, self.n_tokens, self.patch_samples)
        x = x.permute(0, 2, 1, 3).contiguous().flatten(2)
        return self.readout(self.embed(x))

    def attention_macs(self) -> int:
        return self.readout.attention_macs()


class ConvEEGViT(nn.Module):
    """EEG-specific convolutional tokenization followed by matched ViT blocks.

    Temporal conv operates within each electrode; depthwise full-electrode
    convolution learns spatial patterns. Subsequent inexpensive separable
    convolution mixes temporal features. Adaptive temporal pooling generates
    the same 20-token sequence length as 25-sample patches on 500-sample EEG.
    """
    def __init__(self, n_times: int, dim: int, heads: int, depth: int,
                 filters: int, n_tokens: int = 20):
        super().__init__()
        self.n_times, self.n_tokens = n_times, n_tokens
        self.stem = nn.Sequential(
            nn.Conv2d(1, filters, kernel_size=(1, 25), padding=(0, 12), bias=False),
            nn.BatchNorm2d(filters), nn.ELU(inplace=True),
            nn.Conv2d(filters, filters * 2, kernel_size=(EEG_CHANNELS, 1),
                      groups=filters, bias=False),
            nn.BatchNorm2d(filters * 2), nn.ELU(inplace=True),
            nn.Conv2d(filters * 2, filters * 2, kernel_size=(1, 9),
                      groups=filters * 2, padding=(0, 4), bias=False),
            nn.Conv2d(filters * 2, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim), nn.ELU(inplace=True),
            nn.AdaptiveAvgPool2d((1, n_tokens)),
        )
        self.readout = TransformerReadout(dim, heads, depth, n_tokens)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 1 or x.shape[2] != EEG_CHANNELS:
            raise ValueError('ConvEEGViT expects [batch, 1, 22, time]')
        if x.shape[-1] != self.n_times:
            raise ValueError(f'Expected {self.n_times} samples; got {x.shape[-1]}')
        x = self.stem(x).squeeze(2).transpose(1, 2)
        return self.readout(x)

    def attention_macs(self) -> int:
        return self.readout.attention_macs()


def make_model(family: str, size: str, n_times: int) -> nn.Module:
    """Construct model for one of the eight configurations."""
    if family not in CONFIGS or size not in CONFIGS[family]:
        raise ValueError(f'Unknown family/size: {family}/{size}')
    spec = CONFIGS[family][size]
    if family == 'purevit':
        return PureEEGViT(n_times, **spec)
    return ConvEEGViT(n_times, **spec)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
