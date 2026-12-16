# Read this first: the code, explained for someone who knows the transformer basics

You already know the pieces of a transformer: tokens become embeddings, **attention** lets tokens read each other,
a **feed-forward** network processes each token, and **residual connections + layer norm** keep things stable.
This paper changes *one thing*: **which tokens each attention head is allowed to read.**

## Concept → code map

| Concept you know | Where it lives in `local_attention.py` | What to notice |
|---|---|---|
| Token embedding | `Recognizer.__init__` → `self.emb` | No positional encoding is added (the paper's "NoPE" setting). |
| Q, K, V projections | `MaskedMultiHeadAttention.__init__` → `self.q/k/v` | Three linear layers, exactly as in *Attention Is All You Need*. |
| Scaled dot-product scores | `scores = Q @ K.T / sqrt(dk)` | Every token scored against every token. |
| **Causal mask** (can't see the future) | `global_mask` | Position *i* reads positions *j < i*. |
| **Local mask** (the paper's focus) | `local_mask` | Position *i* reads only the *k* positions just before it. |
| Softmax → weights | `F.softmax(scores)` then `* M` | Forbidden pairs get weight 0. |
| Multi-head attention | `split(...)` into `h` heads, then `self.o` | **Each head gets its own mask.** Mix global and local heads → "hybrid". |
| Residual + LayerNorm | `Block.forward` | `LayerNorm(x + sublayer(x))` ("post-LN", as in the paper's Eq. 14). |
| Classification | `Recognizer.forward` → `self.cls(x[:, -1])` | Only the last (EOS) position is classified. |

## The three attention types in one picture

For a 5-token string, a row shows which earlier tokens that position may read (1 = allowed):

```
global                1-local               hybrid layer = some heads of each
0 0 0 0 0             0 0 0 0 0
1 0 0 0 0             1 0 0 0 0
1 1 0 0 0             0 1 0 0 0
1 1 1 0 0             0 0 1 0 0
1 1 1 1 0             0 0 0 1 0
```

* **Global** = blurry view of the whole past (a weighted average of everything).
* **1-local** = sharp view of exactly one neighbor (weight is exactly 1, so it *copies* the previous token).
* **Hybrid** = both views at once. The paper proves this can recognize strictly more patterns than either alone.

## Try it in 30 seconds

```bash
pip install -r requirements.txt
python src/local_attention.py            # prints the three masks
python - <<'PY'
import torch, sys; sys.path.insert(0, "src")
from local_attention import Recognizer, make_head_types
model = Recognizer(vocab_size=4, head_types=make_head_types("hybrid", k=1))
tokens = torch.tensor([[0, 1, 0, 3]])         # a b a EOS   (ids: a=0, b=1, c=2, EOS=3)
print(model(tokens))                           # two raw scores: [not in language, in language]
weights = model.attention_weights(tokens)[0]   # layer 1 attention, shape (batch, heads, N, N)
print(weights[0, 0])                           # head 0 is 1-local: each row copies one neighbor
print(weights[0, 3])                           # head 3 is global: each row is spread over the past
PY
```

## Common confusions

* **"Why doesn't a token read itself?"** The paper uses a *strict* mask. Each token still keeps its own information through the residual connection (`x + attention(x)`).
* **"Why does position 0 get a zero vector?"** It has no earlier token to read, so all its weights are 0.
* **"Where is the 'answer'?"** At the EOS token, the one position that has read (directly or through earlier layers) the whole string.
* **"Why no positional encoding?"** The theory matches the experiments most cleanly without it. The paper also tests sinusoidal and rotary encodings; see the README critique.
