"""
local_attention.py  --  global, local, and hybrid attention in ~100 lines of PyTorch
=====================================================================================

WHO THIS IS FOR
    You know what a transformer is (embeddings -> attention -> feed-forward -> layer norm,
    repeated), but you have not read the attention code line by line. Every step below says
    what the line does, what the tensor shapes are, and why it matters for the paper.

THE ONE BIG IDEA (Li & Cotterell, ACL 2026)
    "Global", "local", and "hybrid" attention are the SAME computation. The ONLY difference is
    a yes/no table called the MASK that says which earlier tokens each token is allowed to read:

        global head : a token may read EVERY earlier token
        k-local head: a token may read ONLY the k tokens right before it
        hybrid layer: some heads are global, the others are k-local

    Everything else (queries, keys, values, softmax, residuals, layer norm) is standard.

HOW THE FILE IS ORGANIZED (read top to bottom)
    1. Masks                    -> who may look at whom
    2. MaskedMultiHeadAttention -> the attention step, with the mask applied (the core of the paper)
    3. Block                    -> attention + feed-forward + layer norms = one transformer layer
    4. Recognizer               -> embeddings + layers + a yes/no answer read from the last token
    5. make_head_types          -> a helper to say "all global", "all local", or "half and half"

NOTATION USED IN COMMENTS
    B = batch size (how many strings at once)      N = number of positions (tokens + the EOS token)
    D = model width (size of each token's vector)  h = number of attention heads
    dk = D / h = the size of one head's vectors
    Positions are numbered 0..N-1 in the code (the paper numbers them from 1).

    This file mirrors Section 3 of the paper: strict causal masks (Eqs. 10-11), multi-head
    attention where different heads may use different masks (Eq. 12), post-LayerNorm blocks
    (Eq. 14), and a classifier that reads the final EOS position. There is NO positional
    encoding (the paper's "NoPE" setting): the model is told only WHICH tokens exist,
    never WHERE they are, except through what the masks let each head see.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================================
# 1. MASKS  --  a mask is an N x N table of True/False.
#               mask[i, j] == True  means  "the token at position i is ALLOWED to read position j".
#               Row i = the token doing the looking (the "query").  Column j = the token being read (the "key").
# =============================================================================================
def global_mask(n: int) -> torch.Tensor:
    """Global attention: position i may read every position strictly BEFORE it (j < i).

    Example, n = 4 (rows = who looks, columns = who is read):
        [[0 0 0 0],      position 0 reads nothing (nothing is before it)
         [1 0 0 0],      position 1 reads position 0
         [1 1 0 0],      position 2 reads positions 0 and 1
         [1 1 1 0]]      position 3 reads positions 0, 1, 2
    "Strictly before" means a token never reads ITSELF here. That is fine: the residual
    connection (x + attention(x), see Block) already carries each token's own information forward.
    """
    i = torch.arange(n).unsqueeze(1)      # column vector 0,1,2,... : the row index (the looking token)
    j = torch.arange(n).unsqueeze(0)      # row vector    0,1,2,... : the column index (the token read)
    return j < i                          # broadcasting compares every (i, j) pair at once


def local_mask(n: int, k: int) -> torch.Tensor:
    """k-local attention: position i may read only the k positions right before it (i-k <= j < i).

    Example, n = 4, k = 1 ("1-local": only the immediate predecessor):
        [[0 0 0 0],
         [1 0 0 0],      position 1 reads position 0
         [0 1 0 0],      position 2 reads position 1 (NOT position 0)
         [0 0 1 0]]      position 3 reads position 2
    This is a "sliding window": the window moves along with the token.
    """
    i = torch.arange(n).unsqueeze(1)
    j = torch.arange(n).unsqueeze(0)
    return (j < i) & (j >= i - k)         # before i, AND no more than k steps back


def head_masks(n: int, head_types: list) -> torch.Tensor:
    """Stack one mask per head into a (h, N, N) tensor.

    head_types is a list with one entry per head: the string "global", or an integer k
    meaning "k-local". Example: ["global", "global", 1, 1] = two global heads + two 1-local heads.
    """
    masks = [global_mask(n) if t == "global" else local_mask(n, t) for t in head_types]
    return torch.stack(masks)             # shape (h, N, N)


# =============================================================================================
# 2. MASKED MULTI-HEAD ATTENTION  --  the core step of the paper.
#    Plain-English recipe for ONE head, for ONE token (the "query token"):
#       a. Turn every token into a query vector Q, a key vector K, and a value vector V
#          (three different linear projections of the same token vector).
#       b. SCORE: compare the query token's Q with the K of every token (dot product).
#          A high score means "this token looks relevant to me".
#       c. MASK: throw away (set to -infinity) the scores of tokens it is NOT allowed to read.
#       d. SOFTMAX: turn the surviving scores into weights that add up to 1.
#       e. MIX: output = weighted average of the allowed tokens' V vectors.
#    A global head averages over everything before it. A 1-local head has ONE allowed token,
#    so its weight is exactly 1 and it copies that single neighbor's value, no blur at all.
#    That sharp "copy the previous token" ability is what the paper proves global heads lack.
# =============================================================================================
class MaskedMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, head_types: list):
        super().__init__()
        self.h = len(head_types)                  # number of heads
        assert d_model % self.h == 0, "model width must split evenly across heads"
        self.dk = d_model // self.h               # each head works with vectors of this size
        self.head_types = head_types              # e.g. ["global", "global", 1, 1]
        # Four learned projections. bias=False keeps the math identical to the paper's Eqs. 5a-5c.
        self.q = nn.Linear(d_model, d_model, bias=False)   # makes queries
        self.k = nn.Linear(d_model, d_model, bias=False)   # makes keys
        self.v = nn.Linear(d_model, d_model, bias=False)   # makes values
        self.o = nn.Linear(d_model, d_model, bias=False)   # mixes the heads' outputs back together (Eq. 12)

    def forward(self, x, return_weights=False):
        # x: (B, N, D) = for each string in the batch, one D-sized vector per position.
        B, N, D = x.shape

        # --- a. Queries / keys / values, then split the D numbers into h heads of dk numbers each ---
        # view(...).transpose(1, 2) reshapes (B, N, D) -> (B, h, N, dk) so each head has its own slice.
        split = lambda t: t.view(B, N, self.h, self.dk).transpose(1, 2)
        Q, K, V = split(self.q(x)), split(self.k(x)), split(self.v(x))      # each (B, h, N, dk)

        # --- b. Scores: scores[b, head, i, j] = how much position i "wants" position j ---
        # (Q @ K^T) is every query dotted with every key; dividing by sqrt(dk) keeps numbers well-scaled.
        scores = Q @ K.transpose(-1, -2) / math.sqrt(self.dk)              # (B, h, N, N)

        # --- c. Mask: forbidden pairs get a hugely negative score, so softmax gives them ~0 weight ---
        M = head_masks(N, self.head_types).to(x.device)                    # (h, N, N); each head has its own mask
        scores = scores.masked_fill(~M, -1e9)                              # ~M = "not allowed"

        # --- d. Softmax over the keys (last dimension) -> attention weights that sum to 1 per row ---
        # The "* M" afterwards zeroes out rows where NOTHING was allowed (e.g. position 0), where
        # softmax would otherwise spread weight uniformly over forbidden tokens. The paper defines
        # those weights as 0, so that head's output there is the zero vector.
        alpha = F.softmax(scores, dim=-1) * M                              # (B, h, N, N)

        # --- e. Mix: each position's output = attention-weighted average of the allowed tokens' values ---
        out = alpha @ V                                                    # (B, h, N, dk)
        out = out.transpose(1, 2).reshape(B, N, D)                         # glue the heads back together: (B, N, D)
        out = self.o(out)                                                  # final learned mix across heads
        return (out, alpha) if return_weights else out


# =============================================================================================
# 3. ONE TRANSFORMER LAYER  =  attention sub-layer + feed-forward sub-layer.
#    Each sub-layer is wrapped as  LayerNorm( input + sublayer(input) ). The "input +" part is the
#    residual connection (a shortcut that keeps the token's own vector); LayerNorm rescales.
#    LayerNorm AFTER the sum is called "post-LN" and is what the paper analyzes (its Eq. 14).
# =============================================================================================
class Block(nn.Module):
    def __init__(self, d_model, head_types, d_ff):
        super().__init__()
        self.attn = MaskedMultiHeadAttention(d_model, head_types)
        self.ln1 = nn.LayerNorm(d_model)
        # Feed-forward network: processes each token's vector independently (no mixing across tokens).
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x, return_weights=False):
        a = self.attn(x, return_weights=return_weights)
        alpha = None
        if return_weights:
            a, alpha = a
        g = self.ln1(x + a)                   # attention sub-layer (+ residual shortcut, then LayerNorm)
        out = self.ln2(g + self.ff(g))        # feed-forward sub-layer (+ residual, LayerNorm)
        return (out, alpha) if return_weights else out


# =============================================================================================
# 4. THE RECOGNIZER  --  turns a string into a yes/no answer ("is this string in the language?").
#    Input  : tokens w_1 ... w_N followed by a special end-of-sequence token EOS.
#    Process: embed -> layers -> look ONLY at the EOS position's final vector -> classify.
#    Why EOS? It is the one position that has (via attention) been able to read the whole string,
#    so it is where the verdict is read out. This matches how the paper defines recognition.
# =============================================================================================
class Recognizer(nn.Module):
    def __init__(self, vocab_size, head_types, d_model=64, layers=2, d_ff=128):
        super().__init__()
        # Embedding: token id -> vector. NOTE: no positional encoding is added (the paper's "NoPE").
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([Block(d_model, head_types, d_ff) for _ in range(layers)])
        self.cls = nn.Linear(d_model, 2)      # two scores: [not in language, in language]

    def forward(self, tokens):                # tokens: (B, N+1) integer ids, the last column is EOS
        x = self.emb(tokens)                  # (B, N+1, D)
        for block in self.blocks:
            x = block(x)
        return self.cls(x[:, -1])             # (B, 2): the classifier looks at the last (EOS) position only

    @torch.no_grad()
    def attention_weights(self, tokens):
        """Return one (B, h, N, N) attention-weight tensor per layer, for plotting what each head reads."""
        x, per_layer = self.emb(tokens), []
        for block in self.blocks:
            x, alpha = block(x, return_weights=True)
            per_layer.append(alpha)
        return per_layer


# =============================================================================================
# 5. HELPER: choose the heads.
#    "global": all heads global.   "local": all heads k-local.
#    "hybrid": half the heads k-local, the other half global (what the paper's experiments use).
# =============================================================================================
def make_head_types(kind: str, k: int = 1, n_heads: int = 4):
    if kind == "global":
        return ["global"] * n_heads
    if kind == "local":
        return [k] * n_heads
    if kind == "hybrid":
        return [k] * (n_heads // 2) + ["global"] * (n_heads - n_heads // 2)
    raise ValueError(kind)


if __name__ == "__main__":
    # Run `python src/local_attention.py` to print the three masks for a 5-token sequence.
    print("global mask (N=5):\n", global_mask(5).int())
    print("1-local mask (N=5):\n", local_mask(5, 1).int())
    print("2-local mask (N=5):\n", local_mask(5, 2).int())
