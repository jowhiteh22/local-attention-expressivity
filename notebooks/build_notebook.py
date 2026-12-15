"""Builds local_attention_guided.ipynb (embeds src/local_attention.py so the notebook is self-contained)."""
import os, re, nbformat as nbf
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "..", "src", "local_attention.py"), encoding="utf-8").read()
src = re.sub(r'^""".*?"""\n', "", src, count=1, flags=re.S)           # drop module docstring
src = src.split('if __name__ == "__main__":')[0].rstrip() + "\n"

nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Guided activity: Why does local attention add expressivity?
*Companion to Li & Cotterell (ACL 2026), "Characterizing the Expressivity of Local Attention in Transformers."*

**Learning outcomes.** By the end you will be able to
1. build global, k-local, and hybrid attention masks and say what each head can "see",
2. explain, with numbers, why a global head struggles to find *the last token* while a 1-local head does not,
3. **predict**, then verify by training small transformers, which formal languages each attention type can recognize.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jowhiteh22/local-attention-expressivity/blob/main/notebooks/local_attention_guided.ipynb) *(the repository must be public for Colab to open it)*

**How to use it.** Run cells top to bottom (runtime: a few minutes on CPU, no GPU needed). Cells marked 🧠 ask you to *predict first*. Cells marked ✏️ are exercises, with solutions folded underneath.
""")
code("""
import math, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
torch.manual_seed(0); random.seed(0)
""")
md("""
## Part 1 · Masks: the only thing that changes
Every head computes `softmax(QKᵀ/√d + mask)·V`. A **global** head lets position *n* read every earlier position (*m < n*). A **k-local** head reads only the *k* previous ones (*n−k ≤ m < n*). Positions are 0-indexed here, and a position never reads itself (the residual connection keeps its own token).

✏️ **Exercise 1.** Implement `local_mask(n, k)` returning an `n×n` boolean matrix where `M[i, j]` is `True` iff query `i` may read key `j`.
""")
code("""
def global_mask(n):
    i = torch.arange(n).unsqueeze(1); j = torch.arange(n).unsqueeze(0)
    return j < i

def local_mask(n, k):
    # TODO: allow only the k previous positions  (i-k <= j < i)
    raise NotImplementedError

# --- check your answer ---
try:
    assert local_mask(5, 1).int().tolist() == [[0,0,0,0,0],[1,0,0,0,0],[0,1,0,0,0],[0,0,1,0,0],[0,0,0,1,0]]
    assert local_mask(5, 2).int().tolist() == [[0,0,0,0,0],[1,0,0,0,0],[1,1,0,0,0],[0,1,1,0,0],[0,0,1,1,0]]
    print("✅ local_mask is correct")
except NotImplementedError:
    print("⬜ fill in local_mask above")
""")
md("""
<details><summary>Show solution</summary>

```python
def local_mask(n, k):
    i = torch.arange(n).unsqueeze(1); j = torch.arange(n).unsqueeze(0)
    return (j < i) & (j >= i - k)
```
</details>
""")
code("""
# Restore a working version so the rest of the notebook runs even if you skipped the exercise
def local_mask(n, k):
    i = torch.arange(n).unsqueeze(1); j = torch.arange(n).unsqueeze(0)
    return (j < i) & (j >= i - k)

fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, (title, M) in zip(axs, [("global", global_mask(10)), ("1-local", local_mask(10, 1)), ("3-local", local_mask(10, 3))]):
    ax.imshow(M, cmap="Greens"); ax.set_title(title); ax.set_xlabel("key position"); ax.set_ylabel("query position")
plt.tight_layout(); plt.show()
print("Visible pairs for N=1000:  global =", 1000*999//2, "  1-local =", 999)
""")
md("""
## Part 2 · Why can't a global head "find the last token"?
Let each token's value be `1` if it is an `a`, else `0`. At the EOS position a head outputs the weighted average of the values it can see. We want to decide **"does the string end in a?"** (the language Σ\\*a).

🧠 **Predict.** Compare the EOS output for a string ending in `a` versus the *same* string ending in `b`. With uniform scores, how does the gap between them change as the string gets longer? Does the answer differ for a 1-local head?
""")
code("""
def head_output_at_eos(values, mask_row, scores=None):
    # values: 1-D tensor of per-token values; mask_row: bool tensor of keys EOS may read
    s = torch.zeros_like(values) if scores is None else scores
    s = s.masked_fill(~mask_row, -1e9)
    alpha = F.softmax(s, -1) * mask_row
    return (alpha * values).sum().item()

print(f"{'N':>5} | {'global: ends a':>14} {'ends b':>8} {'gap':>8} | {'1-local: ends a':>15} {'ends b':>7}")
for N in [5, 20, 100, 500]:
    pre = (torch.rand(N-1) < 0.5).float()                     # random prefix of a(1)/b(0)
    va, vb = torch.cat([pre, torch.tensor([1.])]), torch.cat([pre, torch.tensor([0.])])
    vals_a = torch.cat([va, torch.zeros(1)]); vals_b = torch.cat([vb, torch.zeros(1)])   # + EOS token value 0
    g = global_mask(N+1)[-1]; l = local_mask(N+1, 1)[-1]
    ga, gb = head_output_at_eos(vals_a, g), head_output_at_eos(vals_b, g)
    la, lb = head_output_at_eos(vals_a, l), head_output_at_eos(vals_b, l)
    print(f"{N:5d} | {ga:14.4f} {gb:8.4f} {ga-gb:8.4f} | {la:15.4f} {lb:7.4f}")
""")
md("""
✏️ **Exercise 2.** The gap for the global head shrinks like ~1/N. Fixed-precision hardware stores numbers with finite resolution (say 8 bits → step ≈ 0.004). For which N does the gap fall below that step? *(Write your answer, then check with the table.)*

<details><summary>Show answer</summary>The gap is ≈ 1/N, so it drops below 1/255 ≈ 0.004 at roughly N ≈ 250. At 500 tokens it is ≈ 0.002: below one 8-bit step, so the two strings produce the same stored value.</details>

**Takeaway.** The 1-local head sees one key, so its softmax weight is exactly 1 at any length. The global head is *averaging* over everything; the last token is a vanishing slice of that average. This is the intuition behind the paper's result that global-only transformers cannot define Σ\\*a (they correspond to LTL[P]) while 1-local heads can (they add the *Y* operator). The theorem is exact; this demo is the simplest picture of it.
""")
md("## Part 3 · The model: a tiny transformer recognizer with per-head masks\nThe next cell is the repository's `src/local_attention.py` (also in the repo, with comments). Read the `MaskedMultiHeadAttention.forward` function: it is the whole idea.")
code(src)
md("""
## Part 4 · Train three models and test length generalization
We train on strings of length ≤ 40 and test on lengths up to 300. No positional encodings (the paper's NoPE setting).

🧠 **Predict before running.** For the language **Σ\\*a ("ends in a")**, which of these reach ~100% accuracy at length 300?  `global`, `1-local`, `hybrid (half 1-local, half global)`.
""")
code("""
A, B, Cc, EOS = 0, 1, 2, 3     # tokens a, b, c and end-of-sequence
def rand_str(n): return [random.randrange(3) for _ in range(n)]

def sample(lang, n, y):
    w = rand_str(n)
    if lang == "ends_with_a":   w[-1] = A if y else random.choice([B, Cc])
    elif lang == "starts_with_a": w[0] = A if y else random.choice([B, Cc])
    elif lang == "contains_ab":
        if y:
            if n < 2: return None
            i = random.randrange(n-1); w[i], w[i+1] = A, B
        else:
            for i in range(n-1):
                if w[i] == A and w[i+1] == B: w[i+1] = Cc
    else: raise ValueError(lang)
    return w

def make_batch(lang, lengths, size):
    n = random.choice(lengths); xs, ys = [], []
    while len(xs) < size:
        y = random.randrange(2); w = sample(lang, n, y)
        if w is not None: xs.append(w + [EOS]); ys.append(y)
    return torch.tensor(xs), torch.tensor(ys)

@torch.no_grad()
def accuracy(model, lang, n, size=300):
    model.eval(); x, y = make_batch(lang, [n], size); return (model(x).argmax(-1) == y).float().mean().item()

def train_and_test(lang, kind, k=1, steps=500, test_lens=(20, 100, 300)):
    torch.manual_seed(0); random.seed(0)
    model = Recognizer(4, make_head_types(kind, k))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    for _ in range(steps):
        x, y = make_batch(lang, list(range(1, 41)), 64)
        loss = F.cross_entropy(model(x), y); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return {n: accuracy(model, lang, n) for n in test_lens}

def compare(lang, steps=500, k=1):
    print(f"Language: {lang}   (train length ≤ 40)")
    for name, kind in [("global", "global"), (f"{k}-local", "local"), (f"hybrid k={k}", "hybrid")]:
        r = train_and_test(lang, kind, k, steps)
        print(f"  {name:10s}", "  ".join(f"len {n}: {a:5.1%}" for n, a in r.items()))

compare("ends_with_a")
""")
md("""
**Did your prediction hold?** Global should hover near chance while the 1-local and hybrid models are essentially perfect, even at 7× the training length.

## Part 5 · Your turn
🧠 Now predict for **`starts_with_a`** (LTL[P]) and **`contains_ab`** (LTL[P, Y]) *before* running the cells. Write your prediction in the cell; then run it.
- Which model type should fail on `starts_with_a`? Why can't a 1-local head reach position 1 from the end?
- Which is the **only** model that should solve `contains_ab`? Why does it need both operators?

*Reading the output:* on `contains_ab` the global model may look decent at long lengths, because long random strings usually contain `ab` and a majority-style shortcut works. Compare it with the hybrid at **short** lengths and look for *perfect* accuracy at every length, which is the paper's criterion (the 'longest perfect length').
""")
code("""
my_prediction = \"\"\"
starts_with_a: ...
contains_ab: ...
\"\"\"
compare("starts_with_a")
compare("contains_ab")
""")
md("""
## Part 6 · Stretch experiments
1. **Window size.** Call `compare("ends_with_a", k=4)`. The paper finds k = 1 is the strongest window. Does that hold here? (Hint: with `k=4` a 4-local head averages four tokens, so it dilutes "the previous token" by 4×. Why does depth matter?)
2. **Positional encodings.** Add sinusoidal or rotary positions to `Recognizer` and re-run. The paper reports they *don't* help global-only models match hybrids but can narrow the gap between k-values.
3. **Count it.** Plot attended pairs vs. N for global and hybrid heads (Part 1 numbers). What would a 12-layer GPT-2-small with half its heads local save?

## Reflection questions (answer in 2–3 sentences each)
1. In your own words: what does the *Y* operator add that global attention (*P*) cannot express?
2. Why are global and local attention *complementary* rather than ordered? Give one language for each direction.
3. The paper's WikiText-2 experiment uses a small GPT-2-style model. What would you want to see before concluding that hybrid attention helps at scale?

*Answers and the full write-up: see the repository README.*
""")
nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
nbf.write(nb, os.path.join(here, "local_attention_guided.ipynb"))
print("wrote notebook", len(C), "cells")
