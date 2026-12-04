"""A tiny GPT, written to be read top to bottom.

final_week_03_large_language_models.ipynb builds a transformer one piece at a time. This file
holds the same pieces, in the same order, so the whole model can be read in one place:

    ResidualBlock        Section 1   a skip connection: h + f(h)
    MultiHeadAttention   Section 5   positions read from earlier positions
    MLP                  Section 7   computation inside each position
    Block                Section 8   attention + MLP, each with LayerNorm and a skip connection
    TinyGPT              Section 8   embeddings, position table, blocks, output layer
    generate             Section 8   sample one token at a time

Conventions (the same as the notebook):
- No batch dimension. A passage of T tokens is a tensor of T integers, and the residual stream
  is a (T, d) tensor: one row per position. Real code adds a batch dimension in front.
- Variable names follow the notebook's math: h, q, k, v, scores, alpha.
"""
import torch
from torch import nn


class ResidualBlock(nn.Module):
    """Section 1: one layer with a skip connection. The layer computes f(h); the block returns
    h + f(h). The + is the skip connection."""

    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, d), nn.Sigmoid())

    def forward(self, h):
        # h: the previous layer's output, one row per data point (in the transformer, one row
        # per position), d columns
        return h + self.f(h)


class MultiHeadAttention(nn.Module):
    """Section 5: each position i adds to its vector a weighted average of values computed from
    positions j <= i. n_heads heads run side by side, each with its own query, key and value
    maps of size d_k = d / n_heads; their outputs are joined and mapped back to size d by W_O."""

    def __init__(self, d, n_heads):
        super().__init__()
        assert d % n_heads == 0, 'd must be a multiple of n_heads'
        self.n_heads, self.d_k = n_heads, d // n_heads
        self.W_Q = nn.Linear(d, d)    # all heads' query maps, side by side
        self.W_K = nn.Linear(d, d)
        self.W_V = nn.Linear(d, d)
        self.W_O = nn.Linear(d, d)

    def forward(self, h):
        T = h.shape[0]

        def split(x):                 # (T, d) -> (n_heads, T, d_k): one slice per head
            return x.view(T, self.n_heads, self.d_k).transpose(0, 1)

        q, k, v = split(self.W_Q(h)), split(self.W_K(h)), split(self.W_V(h))
        scores = q @ k.transpose(1, 2) / self.d_k ** 0.5        # (n_heads, T, T): s_ij
        later = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)   # j > i
        scores = scores.masked_fill(later, float('-inf'))        # the causal mask
        alpha = scores.softmax(dim=-1)                           # each row sums to 1
        out = alpha @ v                                          # (n_heads, T, d_k)
        out = out.transpose(0, 1).reshape(T, -1)                 # join the heads: (T, d)
        return self.W_O(out)


class MLP(nn.Module):
    """Section 7: widen to 4d, apply a nonlinearity, narrow back to d. Applied to every
    position separately, with the same weights."""

    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, h):
        return self.net(h)


class Block(nn.Module):
    """One transformer layer: attention, then the MLP. Each reads a normalized copy of the
    residual stream and adds its output back (Section 2)."""

    def __init__(self, d, n_heads):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(d), MultiHeadAttention(d, n_heads)
        self.norm2, self.mlp = nn.LayerNorm(d), MLP(d)

    def forward(self, h):
        h = h + self.attn(self.norm1(h))    # read from earlier positions, add back
        h = h + self.mlp(self.norm2(h))     # compute within each position, add back
        return h


class TinyGPT(nn.Module):
    """Section 8: the whole model.

    V: vocabulary size. d: width of the residual stream. n_layers: number of Blocks.
    n_heads: attention heads per Block. T_max: the longest passage (the position table's size).
    tie_weights: use the token embedding table as the output vectors too, as GPT-2 does.
    (Monday's word2vec kept the two tables separate.)"""

    def __init__(self, V, d, n_layers, n_heads, T_max, tie_weights=True):
        super().__init__()
        self.T_max = T_max
        self.tok_emb = nn.Embedding(V, d)        # Monday's W_in: one row per token
        self.pos_emb = nn.Embedding(T_max, d)    # Section 6: one row per position
        self.blocks = nn.ModuleList([Block(d, n_heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)
        self.unembed = nn.Linear(d, V, bias=False)   # Monday's output vectors: one row per token
        if tie_weights:
            self.unembed.weight = self.tok_emb.weight

    def forward(self, x):
        """x: T token IDs. Returns (T, V) scores: row i scores every candidate for token i + 1."""
        T = x.shape[0]
        h = self.tok_emb(x) + self.pos_emb(torch.arange(T))   # bottom of every column
        for block in self.blocks:
            h = block(h)
        return self.unembed(self.norm(h))


@torch.no_grad()
def generate(model, x, n_new, temperature=1.0):
    """Section 8: append n_new tokens to the token IDs x, one at a time. Each step runs the
    model, keeps the last position's scores, divides them by the temperature, applies the
    softmax, and samples one token."""
    for _ in range(n_new):
        scores = model(x[-model.T_max:])[-1]            # the last column's scores
        p = (scores / temperature).softmax(dim=-1)      # probabilities for the next token
        next_token = torch.multinomial(p, 1)            # sample one
        x = torch.cat([x, next_token])
    return x
