# Pseudocode: masked attention with global, local, and hybrid heads

A step-by-step recipe you could implement in any language. The comments after `#` explain each line in plain words.

The only thing that changes between global, local, and hybrid attention is **the mask M of each head**: a table of yes/no that says which earlier tokens a token may read. Everything else is standard attention (paper section 3.2, Eqs. 5 to 12).

## Masks (paper Eqs. 10-11)

```
function BUILD_MASK(N, head_type):                # N = number of positions (tokens + EOS)
    M ← N × N matrix of zeros
    for n in 1..N:                                # n = query position
        if head_type = GLOBAL:
            for m in 1..n-1:        M[n, m] ← 1   # every earlier position
        else:                                     # head_type = k  (k-local)
            for m in max(1, n-k)..n-1:  M[n, m] ← 1   # only the k previous positions
    return M
```

`k = 1` means "the immediate predecessor and nothing else". The query position itself is **not** visible
(strict mask); the residual connection `H + Attn(H)` is what carries a token's own identity forward.

## One attention head (Eqs. 5-8)

```
function HEAD(H, M):                              # H ∈ R^{D×N}, columns are position vectors
    Q ← Θ_Q · H ;  K ← Θ_K · H ;  V ← Θ_V · H
    for n in 1..N:
        for m in 1..N:
            S[n, m] ← (Q[:, n] · K[:, m]) / sqrt(D_K)
        α[n, :] ← softmax over { m : M[n, m] = 1 } of S[n, :]      # masked positions get weight 0
        # if no position is visible (n = 1) then α[n, :] = 0 and the output is the zero vector
        O[:, n] ← Σ_m α[n, m] · V[:, m]
    return O
```

## Hybrid multi-head attention (Eq. 12)

```
function HYBRID_ATTENTION(H, head_types):         # e.g. [1, 1, GLOBAL, GLOBAL]  → two 1-local + two global heads
    out ← 0
    for h, type in enumerate(head_types):
        M_h ← BUILD_MASK(N, type)
        out ← out + Θ_h · HEAD_h(H, M_h)
    return out
```

## Recognizing a string (Defs. 3.2, Eq. 14)

```
function RECOGNIZE(w_1 … w_N):
    H ← embed(w_1, …, w_N, EOS)                   # no positional encoding (NoPE)
    for layer ℓ in 1..L:
        G ← LayerNorm(H + HYBRID_ATTENTION(H))
        H ← LayerNorm(G + FFN(G))
    return classify(H[:, N+1])                    # read the verdict at the EOS position
```

## Why the mask matters (the intuition behind the theorems)

| head type | what a position can compute | logic operator it adds |
|---|---|---|
| global | "does ψ hold at *some earlier* position?" (a softmax average over all earlier tokens) | **P** (past) |
| 1-local | "does ψ hold at the *immediately previous* position?" (the softmax has exactly one key, so its weight is 1) | **Y** (yesterday) |
| hybrid | both | **P and Y** → strictly more languages |

A softmax over *all* earlier positions averages the signal of "the last token was a" together with every other
token, and the average shrinks as the string gets longer; a 1-local head always sees exactly one token, so the
signal never dilutes. This is the core reason `Σ*a` ("ends in a") is easy for 1-local heads and out of reach for
global-only attention (Prop. 2.4).
