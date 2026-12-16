"""Builds local_attention_guided.ipynb (embeds src/local_attention.py so the notebook is self-contained)."""
import os, re, nbformat as nbf
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "..", "src", "local_attention.py"), encoding="utf-8").read()
src = re.sub(r'^""".*?"""\n', "", src, count=1, flags=re.S)           # drop module docstring (explained in markdown instead)
src = src.split('if __name__ == "__main__":')[0].rstrip() + "\n"
# in the notebook, masks are written by the student in Part 1, so keep the reference versions out of this cell
src = src.replace("import math\nimport torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n", "")

nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Guided activity: why does *local* attention make a transformer more powerful?
*Companion to Li & Cotterell (ACL 2026), "Characterizing the Expressivity of Local Attention in Transformers."*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jowhiteh22/local-attention-expressivity/blob/main/notebooks/local_attention_guided.ipynb) *(the repository must be public for Colab to open it)*

## The paper in plain English
In a standard (decoder) transformer every token can look back at **every earlier token**. That is called **global attention**. Some models instead let a token look back at only a **small window of recent tokens**. That is **local attention**. People use it because it is cheaper. This paper proves something surprising: **local attention is not just cheaper, it lets the model compute things global attention cannot.** The best mix is **hybrid**: some heads global, some local, and the strongest local head is the simplest one: *look only at the previous token* (window k = 1).

## What you will do
| Part | You will… | Time |
|---|---|---|
| 1 | Build the attention masks yourself and *see* who reads whom | 5 min |
| 2 | See with numbers why a global head can't pinpoint "the last token" | 5 min |
| 3 | Read the model code (it is short and heavily commented) and look at attention weights | 10 min |
| 4 | Train three tiny transformers and watch which one learns a rule | 5 min |
| 5 | **Predict**, then test, two more rules | 5 min |
| 6 | Stretch ideas and reflection questions | optional |

**How to use this notebook.** Run cells top to bottom (`Shift+Enter`). 🧠 = *predict first, then run*. ✏️ = *exercise; solution is folded underneath*. 📊 = *a picture to study*. No GPU needed.

## Words you will see (read once, come back anytime)
* **Token**: one input symbol. Here: the letters `a`, `b`, `c`, plus a special **EOS** ("end of sequence") token at the end. The model gives its answer from the EOS position because by then it has had the chance to read the whole string.
* **Attention head**: one "reader" in a layer. For each token it picks which earlier tokens to read and how much, and returns a weighted average of what it read.
* **Query / key / value**: the token doing the reading is the *query*; the tokens it may read are *keys*; what it actually gets back from them is their *values*.
* **Mask**: a grid of True/False saying which tokens each token may read. **This is the only thing that differs between global, local and hybrid attention.**
* **Global / local (k-local) / hybrid**: read *all* earlier tokens / read only the *k* tokens right before / a layer with some heads of each kind.
* **Formal language, recognizer**: a *language* is just a rule that accepts some strings and rejects others (example: "ends in a"). A *recognizer* is a model that says yes/no. Rules are a clean way to test what a model can truly compute.
* **P and Y (temporal logic)**: **P** = "at *some* earlier position…" (what global attention can express); **Y** = "at the position *right before*…" (what 1-local attention adds). Paper's result: global = P, 1-local = Y, hybrid = P **and** Y, and that is strictly more rules.
* **Length generalization**: train on short strings, test on long ones. Only a model that learned the real rule passes.
""")
code("""
import math, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
torch.manual_seed(0); random.seed(0)
GLOBAL_COLOR, LOCAL_COLOR, HYBRID_COLOR = "#d95f02", "#1b9e77", "#7570b3"   # same colors as the web explorer
""")
md("""
## Part 1 · Masks: the only thing that changes
A **mask** is an *N × N* table. **Row *i*** is the token that is reading (the *query*). **Column *j*** is a token that might be read (a *key*). `mask[i, j] = True` means "token *i* is allowed to read token *j*".

```
Tokens:        a  b  c  a  b  EOS          Reading from the last token (EOS):
position:      0  1  2  3  4   5           global  → reads a b c a b   (everything before it)
                                           1-local → reads        b   (only the previous token)
                                           3-local → reads    c a b   (the previous 3 tokens)
```
Two rules for both kinds: a token never reads itself (it keeps its own information through the *residual connection*), and it never reads the future.

✏️ **Exercise 1.** `global_mask` is done for you (token *i* reads every *j < i*). Write `local_mask(n, k)`: token *i* may read only the *k* positions just before it, i.e. `i - k <= j < i`.
""")
code("""
def global_mask(n):
    i = torch.arange(n).unsqueeze(1)    # a column 0,1,2,... = the reading token (row index)
    j = torch.arange(n).unsqueeze(0)    # a row    0,1,2,... = the token that might be read (column index)
    return j < i                        # True where j is strictly before i

def local_mask(n, k):
    i = torch.arange(n).unsqueeze(1)
    j = torch.arange(n).unsqueeze(0)
    # TODO: replace the line below. Hint: it must be before i (j < i) AND not more than k steps back (j >= i - k)
    raise NotImplementedError

# --- self-check ---
try:
    assert local_mask(5, 1).int().tolist() == [[0,0,0,0,0],[1,0,0,0,0],[0,1,0,0,0],[0,0,1,0,0],[0,0,0,1,0]]
    assert local_mask(5, 2).int().tolist() == [[0,0,0,0,0],[1,0,0,0,0],[1,1,0,0,0],[0,1,1,0,0],[0,0,1,1,0]]
    print("✅ local_mask is correct")
except NotImplementedError:
    print("⬜ fill in local_mask above, then re-run this cell")
""")
md("""
<details><summary>Solution explained</summary>

```python
def local_mask(n, k):
    i = torch.arange(n).unsqueeze(1)
    j = torch.arange(n).unsqueeze(0)
    return (j < i) & (j >= i - k)
```
`(j < i)` = "before me", `(j >= i - k)` = "no more than k steps back". Both must hold.
</details>
""")
code("""
# Restore a working version so the rest of the notebook runs even if you skipped the exercise
def local_mask(n, k):
    i = torch.arange(n).unsqueeze(1); j = torch.arange(n).unsqueeze(0)
    return (j < i) & (j >= i - k)
""")
md("📊 **Look at the masks.** Colored cell = “allowed to read”. Each row is one reading token; find the EOS row (the bottom row) and see how many tokens it can read in each panel.")
code("""
toks = list("abcab") + ["EOS"]
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, (title, M, col) in zip(axs, [("GLOBAL: read everything before", global_mask(6), GLOBAL_COLOR),
                                     ("1-LOCAL: read only the previous token", local_mask(6, 1), LOCAL_COLOR),
                                     ("3-LOCAL: read the previous 3 tokens", local_mask(6, 3), LOCAL_COLOR)]):
    ax.imshow(M.numpy(), cmap=ListedColormap(["#eceff5", col]))
    ax.set_xticks(range(6)); ax.set_xticklabels(toks); ax.set_yticks(range(6)); ax.set_yticklabels(toks)
    ax.set_xlabel("token that might be READ (key)"); ax.set_ylabel("token that is READING (query)"); ax.set_title(title, fontsize=10)
    ax.get_yticklabels()[-1].set_fontweight("bold")
plt.tight_layout(); plt.show()
print("Number of (reader, token-read) pairs for a 1000-token input:  global =", 1000*999//2, "   1-local =", 999)
""")
md("""
**Check yourself:** in the 1-local panel, what does the **EOS** row (bottom) read? Only the token right before it: `b`. In the global panel it reads `a b c a b`. That difference is the whole paper.

**Why people use local attention in the first place:** the last line above. Global attention's cost grows like *N²*; local attention's like *N·k*.
""")
md("""
## Part 2 · Why can't a global head "find the last token"?
**The task.** Decide if a string **ends in `a`**. Give each token a number: **1 if it is an `a`, else 0**. A head's output at EOS is a *weighted average* of the numbers it reads. If EOS can read only the last token, the output is exactly 1 (ends in a) or 0 (doesn't). 

A **global** head averages over the whole string. The last token is just one slice of that average, and slices get thinner as the string grows.

🧠 **Predict.** Take a random string and make two copies, one ending in `a`, one ending in `b`. How will the *difference* between the two global-head outputs change as the string gets longer? What about for a 1-local head?
""")
code("""
def head_output_at_eos(values, mask_row):
    # Every visible token gets the same score here (0); softmax then gives equal weights to visible tokens.
    scores = torch.zeros_like(values).masked_fill(~mask_row, -1e9)
    weights = F.softmax(scores, dim=-1) * mask_row
    return (weights * values).sum().item()

Ns = list(range(2, 501))
gaps_global, gaps_local = [], []
pre_all = (torch.rand(500) < 0.5).float()
for N in Ns:
    pre = pre_all[:N-1]
    A = torch.cat([pre, torch.tensor([1.]), torch.zeros(1)])   # prefix + 'a' + EOS slot
    B = torch.cat([pre, torch.tensor([0.]), torch.zeros(1)])   # prefix + 'b' + EOS slot
    g, l = global_mask(N+1)[-1], local_mask(N+1, 1)[-1]        # EOS row of each mask
    gaps_global.append(head_output_at_eos(A, g) - head_output_at_eos(B, g))
    gaps_local.append(head_output_at_eos(A, l) - head_output_at_eos(B, l))

for N in [5, 20, 100, 500]:
    print(f"N={N:3d}   global-head gap = {gaps_global[N-2]:.4f}     1-local-head gap = {gaps_local[N-2]:.4f}")
""")
md("""
📊 **Now the picture.** The orange line is how different the two strings look to a *global* head. The dashed line is the **smallest difference a computer with 8-bit numbers can store** (about 1/255). Once the orange line is below the dashed line, the two strings look *identical* to the head.
""")
code("""
step = 1 / (2**8 - 1)
plt.figure(figsize=(8, 4))
plt.semilogy(Ns, gaps_global, color=GLOBAL_COLOR, lw=2.5, label="global head: gap between 'ends in a' and 'ends in b'")
plt.semilogy(Ns, [max(g, 1e-6) for g in gaps_local], color=LOCAL_COLOR, lw=2.5, label="1-local head: gap (always 1)")
plt.axhline(step, color="k", ls="--", label="smallest difference 8-bit numbers can store")
plt.xlabel("string length N"); plt.ylabel("gap (log scale)"); plt.legend(fontsize=8); plt.grid(alpha=.3); plt.show()
crossing = next(N for N, g in zip(Ns, gaps_global) if g < step)
print(f"The global head's gap first falls below the 8-bit step at about N = {crossing}.")
""")
md("""
✏️ **Exercise 2 (answer in your head or on paper).** At what length does the global head's gap fall below one 8-bit step? Does the 1-local head ever have this problem? *Why?*

<details><summary>Answer explained</summary>
The gap is roughly 1/N, so it drops below 1/255 around N ≈ 250 (your exact crossing depends on the random prefix). The 1-local head reads exactly one token, so its softmax weight is exactly 1 at any length: it simply **copies** the previous token. There is nothing to dilute.
</details>

**Takeaway.** This is the *intuition* behind the paper's theorem: global-only transformers can't define "ends in a" (they correspond to the logic LTL[P], which has no "right before" operator), while 1-local heads can (they add **Y**, "right before"). The theorem is exact and stronger than this picture; the picture is the simplest way to *feel* why.
""")
md("""
## Part 3 · The model code
Below is `src/local_attention.py` from the repository, with comments. You do **not** need to memorize it; skim it with this map:

| Cell section | In one sentence |
|---|---|
| `MaskedMultiHeadAttention` | Turns each token into query/key/value, **scores** every pair, **applies the mask**, softmaxes, and mixes values. **Each head gets its own mask.** |
| `Block` | One transformer layer: attention, then a feed-forward net, each wrapped in `LayerNorm(x + …)` (the residual shortcut). |
| `Recognizer` | Embeds the tokens, runs the layers, and reads the yes/no answer from the **EOS** position. No positional encoding is used. |
| `make_head_types` | A helper: "all global", "all local", or "hybrid = half local, half global". |

The one line that matters most: `scores = scores.masked_fill(~M, -1e9)`. It forbids every pair the mask says "no" to. Global vs local vs hybrid is nothing but *which M* each head gets.
""")
# notebook version of masks: reuse student's; the module code uses global_mask/local_mask already defined above
code(src)
md("""
📊 **See the attention for yourself.** Even an *untrained* model shows how masks shape what each head can read. Below, a hybrid layer (heads 1-2 are 1-local, heads 3-4 are global) processes `a b c a b EOS`. Each small grid is one head: row = reading token, column = token read, brightness = attention weight.
""")
code("""
vocab = {"a": 0, "b": 1, "c": 2, "EOS": 3}
sentence = ["a", "b", "c", "a", "b", "EOS"]
tokens = torch.tensor([[vocab[t] for t in sentence]])
demo = Recognizer(vocab_size=4, head_types=make_head_types("hybrid", k=1))
weights = demo.attention_weights(tokens)[0][0]          # layer 1, first (only) string -> (heads, N, N)
fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
for h, ax in enumerate(axs):
    kind = demo.blocks[0].attn.head_types[h]
    ax.imshow(weights[h].numpy(), cmap="Blues", vmin=0, vmax=1)
    ax.set_title(f"Head {h+1}: {'global' if kind == 'global' else f'{kind}-local'}", color=GLOBAL_COLOR if kind == "global" else LOCAL_COLOR, fontsize=11)
    ax.set_xticks(range(6)); ax.set_xticklabels(sentence, fontsize=8); ax.set_yticks(range(6)); ax.set_yticklabels(sentence, fontsize=8)
plt.suptitle("Attention weights (untrained model): 1-local heads put weight 1 on the previous token; global heads spread it out", fontsize=10); plt.tight_layout(); plt.show()
""")
md("""
**What to notice:** the 1-local heads (first two panels) are a clean diagonal of full-strength cells: each token **copies** its predecessor. The global heads (last two) spread weight across the whole past, and the weights in each row are smaller the more tokens there are to share them. The very first row is empty in every head: the first token has nothing before it to read.
""")
md("""
## Part 4 · Train three tiny transformers and test them on *long* strings
**Setup.** The rule is **"ends in a"** (Σ\\*a). We train on strings of length 1–40 and test up to length 300. A model that learned the real rule gets long strings right; a model that merely *can't* represent the rule stays near 50% (a coin flip).

Three models, identical except for the heads' masks: **global-only** (4 global heads), **1-local-only** (4 local heads), **hybrid** (2 local + 2 global).

🧠 **Predict before running.** Which of the three reach ~100% accuracy at length 300 on "ends in a"? Write your guess here: ______
""")
code("""
A, B, Cc, EOS = 0, 1, 2, 3     # token ids: a, b, c, end-of-sequence
def rand_str(n): return [random.randrange(3) for _ in range(n)]

def sample(lang, n, y):
    \"\"\"Make a random length-n string that IS (y=1) or is NOT (y=0) in the language.\"\"\"
    w = rand_str(n)
    if lang == "ends_with_a":
        w[-1] = A if y else random.choice([B, Cc])
    elif lang == "starts_with_a":
        w[0] = A if y else random.choice([B, Cc])
    elif lang == "contains_ab":                       # the substring 'ab' appears somewhere
        if y:
            if n < 2: return None
            i = random.randrange(n - 1); w[i], w[i + 1] = A, B
        else:                                          # break every 'ab' by turning the b into a c
            for i in range(n - 1):
                if w[i] == A and w[i + 1] == B: w[i + 1] = Cc
    else:
        raise ValueError(lang)
    return w

def make_batch(lang, lengths, size):
    n = random.choice(lengths); xs, ys = [], []
    while len(xs) < size:
        y = random.randrange(2); w = sample(lang, n, y)
        if w is not None: xs.append(w + [EOS]); ys.append(y)       # EOS is appended: the answer is read there
    return torch.tensor(xs), torch.tensor(ys)

@torch.no_grad()
def accuracy(model, lang, n, size=300):
    model.eval(); x, y = make_batch(lang, [n], size); return (model(x).argmax(-1) == y).float().mean().item()

TEST_LENS = [20, 50, 100, 200, 300]
def train_model(lang, kind, k=1, steps=500):
    torch.manual_seed(0); random.seed(0)
    model = Recognizer(4, make_head_types(kind, k))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    for _ in range(steps):
        x, y = make_batch(lang, list(range(1, 41)), 64)             # TRAIN only on short strings (1-40)
        loss = F.cross_entropy(model(x), y); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return model

def compare(lang, steps=500, k=1):
    \"\"\"Train global / local / hybrid on `lang` and plot accuracy vs. test length.\"\"\"
    plt.figure(figsize=(6.5, 3.8)); models = {}
    styles = {"global": dict(fmt="o-", ms=7), "local": dict(fmt="s--", ms=13, mfc="none", mew=2), "hybrid": dict(fmt="o-", ms=5)}   # different markers so overlapping lines stay visible
    for name, kind, col in [("global-only", "global", GLOBAL_COLOR), (f"{k}-local-only", "local", LOCAL_COLOR), (f"hybrid (k={k})", "hybrid", HYBRID_COLOR)]:
        m = train_model(lang, kind, k, steps); models[kind] = m
        accs = [accuracy(m, lang, n) for n in TEST_LENS]
        st = dict(styles[kind]); fmt = st.pop("fmt")
        plt.plot(TEST_LENS, accs, fmt, color=col, lw=2.5, label=name, **st)
        print(f"{name:14s}", "  ".join(f"len {n}: {a:5.1%}" for n, a in zip(TEST_LENS, accs)))
    plt.axvspan(0, 40, color="#eee", label="lengths seen in training"); plt.axhline(.5, color="k", ls=":", lw=1)
    plt.ylim(.4, 1.03); plt.xlabel("test string length"); plt.ylabel("accuracy"); plt.title(f"Rule: {lang}   (50% = coin flip)"); plt.legend(fontsize=8, loc="center right"); plt.grid(alpha=.3); plt.show()
    return models

models_ends = compare("ends_with_a")
""")
md("""
**Did your prediction hold?** (If two lines overlap exactly, the hollow square marks the 1-local model sitting right on top of the hybrid line.) The global model should hover well below the others (it cannot pin down the last token), while the 1-local and hybrid models sit at ~100% even at 7× the training length. That matches the theory: **"ends in a" needs Y, and only 1-local heads provide it.**

📊 **Peek inside the trained hybrid model.** Which tokens does each head read at the EOS position for a long string ending in `a`? If the theory is right, the 1-local heads should put all their weight on the last token.
""")
code("""
test = [random.randrange(3) for _ in range(11)] + [A]          # a 12-token string ending in 'a'
tokens = torch.tensor([test + [EOS]]); labels = ["abc"[t] for t in test] + ["EOS"]
w = models_ends["hybrid"].attention_weights(tokens)[0][0]      # layer 1, heads x N x N
fig, axs = plt.subplots(1, 4, figsize=(15, 3.2), sharey=True)
for h, ax in enumerate(axs):
    kind = models_ends["hybrid"].blocks[0].attn.head_types[h]
    ax.bar(range(len(labels) - 1), w[h, -1, :-1].numpy(), color=GLOBAL_COLOR if kind == "global" else LOCAL_COLOR)
    ax.set_xticks(range(len(labels) - 1)); ax.set_xticklabels(labels[:-1], fontsize=8)
    ax.set_title(f"Head {h+1} ({'global' if kind == 'global' else str(kind) + '-local'})", fontsize=10)
axs[0].set_ylabel("attention weight\\nfrom EOS")
plt.suptitle("Where EOS looks, in the trained hybrid model (last bar = the final token)", fontsize=10); plt.tight_layout(); plt.show()
""")
md("""
**What to notice:** the 1-local heads (1–2) put weight 1 on the final token (the one that decides the rule), while the global heads (3–4) spread weight over many tokens. The model learned to **use the heads the way the theory says they can be used**: local for "what was the last token?", global for "what happened somewhere earlier?".
""")
md("""
## Part 5 · Your turn: predict, then test two more rules
Two new rules. For each, decide **before running** which of the three models should succeed.

| Rule | In words | Logic needed | Your prediction: global? 1-local? hybrid? |
|---|---|---|---|
| `starts_with_a` | first letter is `a` | **P** ("at some earlier position there is an `a` with nothing before it") | ______ |
| `contains_ab` | the substring `ab` appears somewhere | **P and Y** ("somewhere earlier there is a `b` whose previous token is `a`") | ______ |

Hints: Can a 1-local head ever reach the *first* token from the *end* of a long string? Does `contains_ab` need to find "somewhere" *and* check "right before"?
""")
code("""
_ = compare("starts_with_a")
""")
code("""
_ = compare("contains_ab")
""")
md("""
**Reading the results.**
* `starts_with_a`: global ✅ and hybrid ✅, **1-local ❌** (stuck at 50%): a window of 1 can never see position 1 from far away.
* `contains_ab`: the **hybrid** should be perfect at *every* length. Global and 1-local-only each lack one of the two ingredients.
* ⚠️ The global model may look decent on `contains_ab` at very long lengths: long random strings almost always contain `ab`, so guessing "yes" is right most of the time. The paper's criterion is stricter: **perfect accuracy at every length**. Compare all three at length 20 to see the real difference.

<details><summary>Summary table to check your predictions</summary>

| Rule | global-only | 1-local-only | hybrid |
|---|---|---|---|
| ends in a (Y) | ❌ | ✅ | ✅ |
| starts with a (P) | ✅ | ❌ | ✅ |
| contains ab (P and Y) | ❌ | ❌ | ✅ |
</details>
""")
md("""
## Part 6 · Stretch ideas and reflection
**Stretch experiments (optional).**
1. **Window size.** Run `compare("ends_with_a", k=4)`. The paper finds k = 1 is the strongest window. Does it hold here? (Hint: a 4-local head *averages* four tokens, so "the previous token" is blurred by a factor of 4. The paper also notes that stacking more layers can make up for a bigger window.)
2. **More steps.** Re-run with `steps=1500`. Do the failing models start to succeed? The theory says no for rules they cannot express; short training can also hide success for rules they *can* express.
3. **Count it.** Using Part 1's numbers, how many attended pairs does a hybrid layer (half local) save versus global at N = 4096?

**Reflection questions (2–3 sentences each).**
1. In your own words, what does the **Y** operator ("right before") let a transformer do that **P** ("somewhere earlier") cannot?
2. Why are global and local attention **complementary** rather than one being strictly better? Give one rule for each direction.
3. The paper's real-text experiment uses a small GPT-2-style model on WikiText-2. What would you want to see before concluding hybrid attention helps at scale?

*Check your thinking against the interactive explorer (`docs/index.html`) and the full write-up in the repository README.*
""")
nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
nbf.write(nb, os.path.join(here, "local_attention_guided.ipynb"))
print("wrote notebook", len(C), "cells")
