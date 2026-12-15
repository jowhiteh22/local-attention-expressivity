"""
Global, k-local, and hybrid attention for a tiny transformer *recognizer*.

This follows Section 3 of Li & Cotterell (2026), "Characterizing the Expressivity
of Local Attention in Transformers":

  * strict causal masks (a position never attends to itself; the residual
    connection carries its own token forward),
  * global mask  M*[n, m] = 1  iff  m < n                      (paper Eq. 10)
  * k-local mask M<=k[n, m] = 1  iff  max(1, n-k) <= m < n     (paper Eq. 11)
  * multi-head attention where *different heads may use different masks*
    -> hybrid global/local attention                            (paper Eq. 12)
  * post-LayerNorm blocks and a classifier on the final (EOS) position.

No positional encoding is used (the paper's "NoPE" setting), which is the setting
where its theory matches the experiments exactly.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# 1. Masks
# --------------------------------------------------------------------------- #
def global_mask(n: int) -> torch.Tensor:
    """M*[i, j] = 1 iff j < i  (strictly earlier positions)."""
    i = torch.arange(n).unsqueeze(1)
    j = torch.arange(n).unsqueeze(0)
    return (j < i)


def local_mask(n: int, k: int) -> torch.Tensor:
    """M<=k[i, j] = 1 iff max(0, i-k) <= j < i  (the k previous positions)."""
    i = torch.arange(n).unsqueeze(1)
    j = torch.arange(n).unsqueeze(0)
    return (j < i) & (j >= i - k)


def head_masks(n: int, head_types: list) -> torch.Tensor:
    """Stack one mask per head. head_types entries: 'global' or an int k."""
    ms = [global_mask(n) if t == "global" else local_mask(n, t) for t in head_types]
    return torch.stack(ms)  # (heads, n, n) bool


# --------------------------------------------------------------------------- #
# 2. Masked multi-head attention  (the "core step" -- see pseudocode in README)
# --------------------------------------------------------------------------- #
class MaskedMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, head_types: list):
        super().__init__()
        self.h = len(head_types)
        assert d_model % self.h == 0
        self.dk = d_model // self.h
        self.head_types = head_types
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, return_weights=False):
        B, N, D = x.shape
        split = lambda t: t.view(B, N, self.h, self.dk).transpose(1, 2)  # B,h,N,dk
        Q, K, V = split(self.q(x)), split(self.k(x)), split(self.v(x))
        scores = Q @ K.transpose(-1, -2) / math.sqrt(self.dk)             # B,h,N,N
        M = head_masks(N, self.head_types).to(x.device)                   # h,N,N
        scores = scores.masked_fill(~M, -1e9)
        alpha = F.softmax(scores, dim=-1) * M                             # rows with no visible key -> all 0
        out = (alpha @ V).transpose(1, 2).reshape(B, N, D)
        out = self.o(out)
        return (out, alpha) if return_weights else out


# --------------------------------------------------------------------------- #
# 3. Tiny transformer recognizer (post-LN, as in the paper's Eq. 14)
# --------------------------------------------------------------------------- #
class Block(nn.Module):
    def __init__(self, d_model, head_types, d_ff):
        super().__init__()
        self.attn = MaskedMultiHeadAttention(d_model, head_types)
        self.ln1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x):
        g = self.ln1(x + self.attn(x))
        return self.ln2(g + self.ff(g))


class Recognizer(nn.Module):
    """Reads  w_1 ... w_N EOS  and outputs P(w in L) from the EOS position."""

    def __init__(self, vocab_size, head_types, d_model=64, layers=2, d_ff=128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)      # no positional encoding (NoPE)
        self.blocks = nn.ModuleList([Block(d_model, head_types, d_ff) for _ in range(layers)])
        self.cls = nn.Linear(d_model, 2)

    def forward(self, tokens):                            # tokens: (B, N+1), last = EOS
        x = self.emb(tokens)
        for b in self.blocks:
            x = b(x)
        return self.cls(x[:, -1])


def make_head_types(kind: str, k: int = 1, n_heads: int = 4):
    """'global' | 'local' | 'hybrid' (half the heads local, half global, as in the paper)."""
    if kind == "global":
        return ["global"] * n_heads
    if kind == "local":
        return [k] * n_heads
    if kind == "hybrid":
        return [k] * (n_heads // 2) + ["global"] * (n_heads - n_heads // 2)
    raise ValueError(kind)


if __name__ == "__main__":
    print("global mask (N=5):\n", global_mask(5).int())
    print("1-local mask (N=5):\n", local_mask(5, 1).int())
    print("2-local mask (N=5):\n", local_mask(5, 2).int())
