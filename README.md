# Why Looking at the Previous Token Makes Transformers Stronger

A learning resource for **"Characterizing the Expressivity of Local Attention in Transformers"** by Jiaoda Li and Ryan Cotterell (ACL 2026).

DS 6340-02 Gen AI Models in Theory & Practice (Fall 2026), Vanderbilt University.
Presenters: Jordan Whitehouse and Jacqueline Huang.

| | |
|---|---|
| **Interactive explorer** | [`docs/index.html`](docs/index.html). Live at **https://jowhiteh22.github.io/local-attention-expressivity/** once GitHub Pages is on. You can also open the file in any browser. |
| **Guided notebook** | [`notebooks/local_attention_guided.ipynb`](notebooks/local_attention_guided.ipynb) ([open in Colab](https://colab.research.google.com/github/jowhiteh22/local-attention-expressivity/blob/main/notebooks/local_attention_guided.ipynb)) |
| **Deeper walkthrough** | [`paper/walkthrough.md`](paper/walkthrough.md): the paper's argument step by step, with worked examples |
| **Video presentation** | [15-minute talk on YouTube](https://youtu.be/fBoI_iolSus) |
| **The paper** | [ACL Anthology](https://aclanthology.org/2026.acl-long.1739/) · [arXiv:2605.00768](https://arxiv.org/abs/2605.00768) |

**How to read this page.** Go in order. Each section uses only what came before it. A short glossary is at the end if a word is new. Anything that is *our* work or *our* opinion, and not the paper's, is labeled **(ours)**.

1. [The idea in plain words](#1-the-idea-in-plain-words)
2. [The problem and what the paper adds](#2-the-problem-and-what-the-paper-adds)
3. [Background: what "expressivity" means here](#3-background-what-expressivity-means-here)
4. [The paper's argument, step by step](#4-the-papers-argument-step-by-step)
5. [How global, local, and hybrid attention work](#5-how-global-local-and-hybrid-attention-work)
6. [Pseudocode and code](#6-pseudocode-and-code)
7. [Try it yourself](#7-try-it-yourself)
8. [How the paper ran its experiments, and what it found](#8-how-the-paper-ran-its-experiments-and-what-it-found)
9. [Our reproduction (ours)](#9-our-reproduction-ours)
10. [Critique, tradeoffs, and open questions](#10-critique-tradeoffs-and-open-questions)
11. [Where this stands in 2026](#11-where-this-stands-in-2026)
12. [Discussion question](#12-discussion-question)
13. [Repository layout and how to run things](#13-repository-layout-and-how-to-run-things)
14. [References](#14-references)
15. [Glossary](#15-glossary)
16. [AI-assistance disclosure](#16-ai-assistance-disclosure)

---

## 1. The idea in plain words

Picture a transformer reading a sentence one word at a time, from left to right. At each word, an **attention head** decides which earlier words to look at.

* **Global attention** (the usual kind): the head may look at *every* earlier word. It then blends what it saw into one average.
* **Local attention**: the head may look at only a *small window* of the most recent words. The smallest window is **k = 1**: just the word right before.
* **Hybrid attention**: some heads are global and some are local.

People mostly use local attention to save time. Global attention gets slower very quickly as texts get longer (the work grows with the *square* of the length), while local attention grows only in a straight line. So the common view is "local attention is a cheaper, slightly worse version of global attention."

But there is a puzzle. Models with local attention are often **better**, not just faster, and nobody had a clear explanation why.

**What this paper shows.** Local attention is not a weaker copy of global attention. It can do something global attention *cannot*: it can read **exactly the previous token**, cleanly, no matter how long the text is. Global attention can do something local attention cannot too: it can notice that **something happened somewhere earlier**. The two abilities are different, so a transformer with **both** can recognize more patterns than a transformer with either one alone.

The authors prove this with math (a branch of logic that describes patterns in strings), and then check it with experiments on small, controlled tasks and one small language-modeling task.

## 2. The problem and what the paper adds

### What was known before
* Local and sparse attention patterns were introduced and used mostly for **efficiency**: Luong et al. (2015) for translation, then Sparse Transformers, Longformer, and BigBird (2019–2020) for long inputs.
* Those papers observed that these patterns can also improve quality, even when the compute budget is held equal. No one had a formal reason.
* The same authors had just shown (Li & Cotterell, 2025) exactly what **global-only** transformers can recognize: a specific family of patterns, called **LTL[P]** in logic notation (explained in section 3). That paper did not cover local attention.

### What this paper adds
| Contribution | Plain meaning |
|---|---|
| Local attention brings a **second ability** ("Y": look at the position right before). | It is a new capability, not just a speed trick. |
| Global-only = **LTL[P]**. k-local-only = **LTL[Y≤k]**. Hybrid = **LTL[P, Y≤k]**. | Each attention type matches a precise family of patterns. |
| **P and Y are incomparable**: neither one can do everything the other does. | Global and local attention are *complementary*, not ordered. |
| The hybrid is **strictly more expressive** than global-only or local-only. | There are patterns only the hybrid can recognize. |
| Among window sizes, **k = 1 is the most expressive**. | A window of one token beats bigger windows, in theory, if you can stack enough layers. |
| Experiments on formal languages and WikiText-2 agree with the theory. | The result shows up in trained models, at least at small scale. |

**What changed, in one sentence.** Before: "local attention is a speed trick." After: "local attention gives a transformer an exact previous-token ability that global attention provably lacks, so mixing both is principled, not only economical."

## 3. Background: what "expressivity" means here

### 3.1 A transformer as a yes/no machine
To study exactly what a model *can* compute, the paper uses a simple setup:

1. Feed the model a string of tokens, for example `cabca`, followed by a special **EOS** ("end of sequence") token.
2. The model reads its final answer, **yes or no**, from the EOS position. (EOS is the one position that comes after everything, so it has had the chance to read the whole string.)
3. The set of strings the model answers "yes" to is called a **language**. A "language" here is just a rule that accepts some strings and rejects others, such as "strings that end in `a`."

Such a yes/no model is called a **recognizer**. The question becomes: *which rules can a transformer of a given type implement?* That is what "expressivity" means. It is about what is *possible*, not about what training happens to find.

### 3.2 The paper's modeling choices (and why)
The theory only works if the model is defined precisely. The paper uses:

| Choice | In plain words | Why |
|---|---|---|
| **Strict causal masking** | A token never reads itself or the future. | Keeps the logic simple. The token's own identity still reaches the next layer through the residual connection. |
| **Soft attention** | The usual softmax weighting (not "pick exactly one"). | This is what real transformers use. |
| **Fixed precision** | All numbers live in a finite set, like real computer floating-point numbers. | Makes the model equal to a finite machine, which is what lets the logic connection work. |
| **No positional encoding** (NoPE) in the main theory | The model is never told "you are at position 17." | Position information would change the answer; the paper treats it separately. |
| **Post-LayerNorm layers** | `LayerNorm(x + sublayer(x))`. | Follows the original transformer. |

### 3.3 Temporal logic: a tiny language for describing patterns
To describe patterns in a string, the paper uses **linear temporal logic (LTL)**. Think of reading the string left to right, like time passing. A formula is checked at the **end** of the string (the EOS position). It is built from these pieces:

| Piece | Reads as | Example |
|---|---|---|
| `π_a` | "the token here is `a`" | |
| **Y ψ** ("yesterday") | "ψ was true at the position **immediately before**" | `Y π_a` = "the previous token is `a`" |
| **P ψ** ("past") | "ψ was true at **some earlier** position" | `P π_a` = "an `a` appeared somewhere before" |
| **Y≤k ψ** | "ψ was true at one of the previous **k** positions" | `Y≤3 π_a` = "an `a` in the last 3 tokens" |
| ¬, ∧, ∨ | not, and, or | |

(The paper writes `LTL[P]` for "logic that only uses P", `LTL[Y]` for "only Y", and `LTL[P, Y]` for "both".)

**Worked example.** Take the string `cabca` followed by EOS. Positions: 1=`c`, 2=`a`, 3=`b`, 4=`c`, 5=`a`, 6=EOS.

* "Ends in `a`" is the formula `Y π_a`: at EOS (position 6), was the previous position (5) an `a`? Yes → **accept**.
* "Contains the substring `ab`" is `P(π_b ∧ Y π_a)`: is there an earlier position that is `b` *and* whose previous position was `a`? Position 3 is `b` and position 2 is `a` → **accept**.
* "Starts with `a`" is `P(π_a ∧ ¬P⊤)`: is there an earlier position that is `a` and has *nothing before it* (so it is position 1)? Position 1 is `c` → **reject**.

### 3.4 The key results about these formulas
All of the following are theorems in the paper (the number is the theorem or proposition):

* `LTL[Y]` defines exactly the **definite languages**: rules decided entirely by the last few tokens, like "ends in `ab`" (Thm 2.2).
* `LTL[P]` and `LTL[Y]` are **incomparable**. "Starts with `a`" needs P but not Y. "Ends with `a`" needs Y but not P. So neither logic can do everything the other does (Props 2.3, 2.4).
* `LTL[P, Y]` is strictly stronger than either one (Cor. 2.6). It can define every **locally testable language**, meaning any rule built from "which short substrings appear," "how the string starts," and "how it ends." These are closely related to *n*-gram models (Thm 2.8). "Contains `ab`" is an example.
* It still has limits. For example it cannot define the **bounded Dyck language of depth 2**, well-balanced brackets nested at most two deep (section 2.4.2 of the paper).
* Bounded windows: `Y≤k` is just `Y` when k = 1, and for k > 1 it is **strictly weaker** than full `Y` (Props 2.11, 2.12). That is the formal reason a window of 1 is the strongest.

```mermaid
graph TD
    S["Star-free languages, LTL[S]<br/>(e.g. Dyck depth 2)"]
    PY["LTL[P,Y]: global + 1-local<br/>(e.g. contains 'ab', (ab)*)"]
    P["LTL[P]: global only<br/>(e.g. starts with a)"]
    Y["LTL[Y]: 1-local only<br/>(e.g. ends with a)"]
    P --> PY
    Y --> PY
    PY --> S
```
*An arrow means "strictly contained in." There is no arrow between P and Y: neither contains the other.*

## 4. The paper's argument, step by step

1. **Set up the logic fragments.** Pick which operators are allowed: only P, only Y, only Y≤k, or combinations. (Section 2.)
2. **Compare the fragments.** Show P and Y are incomparable, that having both is strictly better, and that window 1 is best. (Section 2, proofs in Appendix C.)
3. **Define the transformer precisely.** Fixed precision, strict masking, soft attention, layer norm, EOS recognition. Different heads may use different masks. (Section 3.)
4. **Connect transformers to logic.** The main theorems:
   * **Theorem 4.1** (from the earlier paper): a language is recognized by a transformer whose heads are **all global** if and only if it is definable in `LTL[P]`.
   * **Theorem 4.2** (new): the same for **all k-local** heads and `LTL[Y≤k]`.
   * **Theorem 4.3** (new): for a mix of global and k-local heads, `LTL[P, Y≤k]`.
5. **Read off the consequences.** Because the logic fragments are ordered the way step 2 says, hybrid transformers recognize strictly more languages than global-only or local-only ones. And with unbounded depth, 1-local heads are the best local choice.

**Why Theorem 4.2 is true (proof idea).** The paper gives a sketch in the main text and follows the earlier paper for the details. In plain words: a k-local head can only see k tokens, so every sum inside its softmax is a *bounded count*, and bounded counts can be written with a bounded nesting of Y. The other direction goes by building the logic formula up piece by piece: Boolean connectives (and, or, not) are done position by position, and "Y≤k ψ" is exactly what one k-local head computes when it gathers information from the last k positions that satisfy ψ.

**Two caveats the paper states.**
* **Depth overhead.** To use only 1-local heads in place of a k-local head, you may need up to k stacked layers (each Y operator takes a layer). So "1-local is strongest" is a statement about having enough layers. Real language models are deep, so the paper argues this matters less in practice.
* **Positional encodings.** The strict separation holds without positional encodings. If a model can use enough position information (specifically "modular" position signals), the advantage of window 1 over larger windows can disappear (Prop. 2.13). The paper adds that sinusoidal and rotary encodings relate to such signals only in a form that is not what practice uses.

A longer, example-driven version of this section is in [`paper/walkthrough.md`](paper/walkthrough.md).

## 5. How global, local, and hybrid attention work

Only **one thing** changes between these types: the **mask** on each attention head.

Ordinary attention (paper Eqs. 5–8) does this for each token:
1. Make a **query** vector for the token and a **key** and **value** vector for every token.
2. Score how well the query matches each key.
3. **Mask out** the tokens it is not allowed to read.
4. Turn the remaining scores into weights that add to 1 (softmax).
5. Output the weighted average of the values.

The mask is an N×N grid of yes/no (row = the token reading, column = the token it might read):

| Type | Rule (paper Eqs. 10–11) | A token reads… |
|---|---|---|
| **Global** | `M[n,m] = 1` if `m < n` | every earlier token |
| **k-local** | `M[n,m] = 1` if `max(1, n−k) ≤ m < n` | only the k tokens just before it |
| **Hybrid** | some heads use one mask, some the other (Eq. 12) | both views |

For five tokens (1 = allowed to read):

```
global              1-local             3-local
. . . . .           . . . . .           . . . . .
1 . . . .           1 . . . .           1 . . . .
1 1 . . .           . 1 . . .           1 1 . . .
1 1 1 . .           . . 1 . .           1 1 1 . .
1 1 1 1 .           . . . 1 .           . 1 1 1 .
```

### Why a 1-local head can do something a global head cannot
* A **global** head returns a **weighted average of everything before**. The token right before is just one slice of that average, and the slice gets thinner like 1/N as the text grows. With finite-precision numbers, the slice eventually rounds away. Also, without position information the head has no way to know *which* token is the last one.
* A **1-local** head has exactly **one** allowed token. Softmax over a single item gives weight 1, so the head simply **copies the previous token's value**. It does this exactly, at any length.

Try this yourself in tab 2 of the [explorer](docs/index.html) and Part 2 of the [notebook](notebooks/local_attention_guided.ipynb). **(Ours:)** that demo is the simplest *intuition* for the result. The paper's actual theorem is exact and stronger: a global-only fixed-precision transformer cannot recognize "ends in `a`" at all.

## 6. Pseudocode and code

**Pseudocode for the core step** (longer version with intuition: [`src/PSEUDOCODE.md`](src/PSEUDOCODE.md)):

```
function BUILD_MASK(N, head_type):            # N = number of positions (tokens + EOS)
    M ← N×N table of zeros
    for each position n in 1..N:
        if head_type = GLOBAL:  M[n, m] ← 1  for every m in 1..n-1
        else:                   M[n, m] ← 1  for every m in max(1, n-k)..n-1     # k-local

function HEAD(H, M):                          # H holds one vector per position
    Q, K, V ← Θ_Q·H, Θ_K·H, Θ_V·H            # learned projections
    for each position n:
        S[n, m] ← (Q[n] · K[m]) / sqrt(d_k)                 for every m
        α[n, :] ← softmax of S[n, :] over the m with M[n, m] = 1   # all-zero if nothing is visible
        O[n] ← Σ_m α[n, m] · V[m]
    return O

function HYBRID_ATTENTION(H, head_types):     # e.g. [1, 1, GLOBAL, GLOBAL]
    return Σ_h Θ_h · HEAD(H, BUILD_MASK(N, head_types[h]))
```

**Documented PyTorch:** [`src/local_attention.py`](src/local_attention.py). The key line is `scores = scores.masked_fill(~M, -1e9)`: "forbid every pair the mask says no to." Each head gets its own mask `M`. If you know the transformer basics, start with [`src/README.md`](src/README.md), which maps each part of a transformer to the line of code that implements it.

```python
from local_attention import Recognizer, make_head_types
model = Recognizer(vocab_size=4, head_types=make_head_types("hybrid", k=1))   # 2 heads 1-local, 2 heads global
```

## 7. Try it yourself

Open **[`docs/index.html`](docs/index.html)**. It has four short activities. Each one starts with a plain-English explanation and numbered steps that say what you should see.

| Tab | You can… | You learn… |
|---|---|---|
| **1 · Masks** | Choose global-only, local-only, or hybrid; drag the window k; click a token to see what it reads in each of the 4 heads; type a sequence length to see the cost | The mask is the only difference. How the cost grows. |
| **2 · Why local?** | Drag the length and the number precision, and watch when a global head can no longer tell "ends in a" from "ends in b" | Why global attention blurs the last token |
| **3 · Predict** | Predict which attention types can recognize six rules, then check | Global = P, local = Y, hybrid = both |
| **4 · Results** | Click through our reproduction results | The theory shows up in trained models |

Prefer code? Use the **[guided notebook](notebooks/local_attention_guided.ipynb)**: build masks, see the blur, read the model code, train three tiny transformers, and test your predictions. It runs on a CPU in a few minutes.

![Explorer: masks](figures/explorer_masks.png)

## 8. How the paper ran its experiments, and what it found

The paper has two experiments. The first checks the theory on small controlled tasks. The second is a quick look at real text.

### 8.1 Experiment 1: formal-language recognition

**The question.** The theory says global-only models can learn only the "P" patterns, local-only models only the "Y" patterns, and hybrids both. Do trained models behave that way?

**The tasks.** The authors picked two rules from each class of the theory, so each prediction can be tested:

| Class (what the theory says is needed) | Rule 1 | Rule 2 |
|---|---|---|
| **Y only** (`LTL[Y]`) | `Σ*a`: ends with `a` | `Σ*ab`: ends with `ab` |
| **P only** (`LTL[P]`) | `aΣ*`: starts with `a` | `Σ*aΣ*bΣ*`: some `a` appears before some `b` |
| **P and Y** (`LTL[P,Y]`) | `(ab)*`: repeated `ab` | `Σ*abΣ*`: contains the substring `ab` |
| **Beyond P and Y** (full star-free) | `(a(ab)*b)*`: nested brackets, depth ≤ 2 | `{a,b,d}*a{c,d}*`: a "right-deterministic polynomial" (strings of the form: any letters from {a, b, d}, then an `a`, then any letters from {c, d}) |

(`Σ*` means "any string of tokens.")

**The models.** Three attention settings, built with the masks from section 5:
* **Local-only:** every head uses a k-local mask.
* **Global-only:** every head uses the global mask.
* **Hybrid:** half the heads local, half global.

Window sizes tested: k ∈ {1, 2, 4}. Positional encodings tested: none (NoPE), **sinusoidal** (the original transformer's fixed wave pattern), and **rotary (RoPE)** (the encoding used in many modern LLMs).

**The training setup** (paper, Appendix D.2): a **5-layer** transformer, width 64, **8 heads**. Trained for **1,000,000 steps** with Adam, batch size 128. Each configuration is run with **5 random seeds × 3 learning rates** (1e-4, 3e-4, 5e-4). Each run took about an hour on one GPU. Test accuracy uses 512 strings per length.

**The key trick: length generalization.** Models are trained on strings of length **up to 40** and tested on strings of length **41 to 500**. Why? A model that has only memorized tricks for short strings will fail on long ones, while a model that learned the real rule keeps working. This makes success convincing.

**How success is measured.** Besides accuracy, the paper reports the **longest perfect length**: the largest test length up to which the model gets **100%** of strings right. A model that learned the rule has a perfect length of 500 (the maximum tested). A model that cannot learn it falls to around 50% (a coin flip) soon after the training lengths.

**What it found without positional encodings** (this is where the theory applies exactly). Numbers are from the paper's appendix Tables 1 and 4; "mean" is the average over the runs of each configuration.

| Rule (class) | Local-only, k=1 | Global-only | Hybrid, k=1 |
|---|---|---|---|
| Ends with `a` (Y) | perfect to 500 | stays near chance (58% accuracy; mean perfect length ~53) | perfect to 500 |
| Ends with `ab` (Y) | perfect to 500 | near chance (54% accuracy) | perfect to 500 |
| Starts with `a` (P) | chance (50% accuracy) | 99% accuracy; mean perfect length ~359 (500 in the best runs) | 100% accuracy; mean perfect length ~494 |
| Some `a` before some `b` (P) | 72% accuracy | 99%; mean perfect length ~459 | 100%; mean perfect length ~484 |
| Contains `ab` (P,Y) | 71% | 57% | 99.7%; mean perfect length ~452 |
| `(ab)*` (P,Y) | 52% | 75% | 99.8%; mean perfect length ~436 |
| Brackets depth ≤ 2 (beyond) | 75% | 67% | 90%, but not perfect |

In words:
* **Local-only models succeed only on the "ends with" rules** (the Y class). The paper says: "As predicted, local-only transformers succeed precisely on the LTL[Y]-definable languages."
* **Global-only models succeed on the P class and not on the Y class.**
* **Hybrid models, especially with k = 1, succeed on every rule inside `LTL[P,Y]`**, including the two that neither pure type can learn. They were perfect to length 500 in the best runs, and the average perfect length is long (some seeds and learning rates did worse, which is why the means are below 500).
* **Nobody generalizes perfectly on the "beyond" rules.** Hybrids come closest.
* **Window size.** k = 1 was the most reliable. With k = 2 or k = 4, the models reached near-100% accuracy on the "ends with" rules but did **not** reach perfect length generalization, so the paper counts them as failing. (For `Σ*a`, local-only models had a mean perfect length of only 42 for k = 2 and about 78 for k = 4, versus 500 for k = 1.)

**What positional encodings did.** The paper tested whether adding position information makes up for missing local attention.
* **Global-only models** did not catch up with either encoding. Position information did not give them the "previous token" ability.
* **RoPE** narrowed the gap between window sizes: local-only models with k = 2 and 4 could then handle the "ends with" rules, and a hybrid with k = 4 could handle `Σ*abΣ*`. But RoPE also made several other cases worse. For instance, hybrid k = 1 on `aΣ*` dropped from 100% accuracy without positions to about 70%.
* **Sinusoidal encodings** did not narrow the gap and generally lowered performance.
* The authors' summary: the results without positional encodings match the theory exactly, while the role of positional encodings "is less clear-cut and merits further investigation."

### 8.2 Experiment 2: a quick look at real text (WikiText-2)

**The question.** Does the same idea help on natural language?

**The setup.** A **GPT-2-small-style** model (12 layers, width 768, 12 heads, feed-forward size 3072), **trained from scratch** on **WikiText-2** (a small collection of Wikipedia articles). Only the attention pattern changes between runs; everything else is held fixed. Training used AdamW, learning rate 2.5e-4, weight decay 0.01, 2,000 warmup steps, cosine decay, batch size 2 per device with gradient accumulation of 32, and early stopping on validation loss. They compared global-only, local-only, and hybrid (half the heads replaced by local heads) with window sizes **1, 4, 16, 64, 256**, under three positional encodings: learned absolute, RoPE, and sinusoidal. The metric is **perplexity** (lower is better: the model is less surprised by held-out text).

**What it found:**
* **Hybrid with k = 1 beat global-only under every positional encoding**, cutting perplexity by **69.7 (learned), 15.2 (RoPE), and 11.5 (sinusoidal)** points.
* Within hybrids, **k = 1 was always the best window**. Bigger windows hurt, and with very large windows the hybrid could match or fall behind global-only.
* **Local-only models could also beat global-only.** That is surprising, but the theory allows it: local-only and global-only are *incomparable*, not ordered.
* With learned positions, smaller windows worked better for local-only models. With RoPE and sinusoidal encodings, local-only models preferred **larger** windows. The authors say this fits the theory: window 1 is strongest in the unbounded setting, but the advantage can vanish at fixed depth, especially when positional encodings narrow the gap.
* A possible explanation the authors offer for local-only doing well: WikiText-2 may rely mostly on short-range patterns.

**The authors' own caution (Limitations section):** this is a lightweight sanity check because of limited compute. The results "should be interpreted with caution," and the picture could change with larger models, longer training, or broader data.

## 9. Our reproduction (ours)

We re-ran the formal-language experiment on a laptop-class CPU to check that the pattern shows up when *we* train the models. Code and raw numbers are in [`experiments/`](experiments/).

**How ours differs from the paper's (be careful when comparing numbers):**

| | Paper | Ours |
|---|---|---|
| Model | 5 layers, width 64, 8 heads | **2 layers**, width 64, **4 heads** |
| Training | 1,000,000 steps, batch 128 | **1,500 steps**, batch 64 |
| Runs per setting | 5 seeds × 3 learning rates | **2 seeds**, one learning rate |
| Tokens | small alphabets (up to 4 letters) | {a, b, c} |
| Train / test lengths | ≤ 40 / 41–500 | 1–40 / 50, 75, 100, 150, 200, 300, 400, 500 |
| Positional encoding | none, sinusoidal, RoPE | **none only** |
| Rules | 8 | **5** (we left out `Σ*ab`, the right-deterministic polynomial, and Dyck depth 2) |
| Data | not described in detail in the main text | our own samplers: half the strings are in the language, half are not |

The hybrid is "2 local + 2 global heads" in ours (half and half, as in the paper).

![Heatmap of longest perfect length](figures/heatmap_longest_perfect_length.png)

*Reading the heatmap: each cell is the longest test length where the best of our 2 seeds stayed at or above 99.5% accuracy at every tested length (500 is the maximum). A dash means it failed already at length 50.*

**Mean accuracy at length 500 (average over our 2 seeds):**

| Rule (class) | global | 1-local | hybrid k=1 | local k=4 | hybrid k=4 |
|---|---|---|---|---|---|
| Ends in a, `Σ*a` (Y) | 57% | **100%** | **100%** | 88% | 76% |
| Starts with a, `aΣ*` (P) | **100%** | 50% | **100%** | 50% | **100%** |
| An `a` before a `b` (P) | **100%** | 77% | **100%** | 88% | **100%** |
| Contains `ab`, `Σ*abΣ*` (P,Y) | 94% | 61% | **100%** | 72% | 100%* |
| `(ab)*` (P,Y) | 51% | 49% | 86%† | 51% | 51% |

\* Hybrid k=4 reaches 100% at length 500 but not at every shorter length, so it is not "perfect" in the heatmap.
† One of the two seeds was perfect at every length; the other was not.

**How it compares to the paper (approximately).** The paper's no-position accuracies (its Table 1, averaged over test lengths 41–500) for the k = 1 and global columns, next to ours averaged over our 8 test lengths:

| Rule | Paper: global | Ours: global | Paper: 1-local | Ours: 1-local | Paper: hybrid k=1 | Ours: hybrid k=1 |
|---|---|---|---|---|---|---|
| Ends in a | 58% | 58% | 100% | 100% | 100% | 100% |
| Starts with a | 99% | 100% | 50% | 50% | 100% | 100% |
| An `a` before a `b` | 99% | 100% | 72% | 78% | 100% | 100% |
| Contains `ab` | 57% | 94% | 71% | 60% | 99.7% | 100% |
| `(ab)*` | 75% | 55% | 52% | 58% | 99.8% | 93% |

The agreement is close on most rows. The two clear differences are the global model on "contains `ab`" (paper 57%, ours 94%) and on `(ab)*` (paper 75%, ours 55%). We do not know exactly how the paper sampled its test strings, and our samplers may make the global model's job easier or harder on these rules. (For example, in long random strings "contains `ab`" is almost always true unless the string is built to avoid it.) So treat the comparison as a sanity check, not a precise replication.

**What this does and does not show (ours).** It reproduces the *direction* of the paper's result at small scale: global solves the P rules only, 1-local solves the Y rule only, and the hybrid solves them all. The k = 4 columns are mostly worse than k = 1, as the paper found. It does **not** prove anything on its own: with only 2 seeds and short training, a single ✗ means "did not reach perfect length generalization in our budget," not "impossible." The impossibility comes from the paper's theorems.

![Accuracy vs length](figures/accuracy_vs_length.png)

## 10. Critique, tradeoffs, and open questions

**What the paper does well.** Each claim is a theorem about a clearly stated model, and the experiments test those theorems directly with a clear yes/no outcome (perfect or not on long strings, with 15 runs per setting). It also explains a real puzzle: why restricting attention can help.

**Where to be careful, and what to do about it.** Points marked **(ours)** are our reading, not claims from the paper.

1. **"Can express" is not "will learn."** The theory is about what is *possible*. In the experiments, larger windows (k = 2, 4) usually failed to reach perfect generalization even on rules they can express, and our k = 4 runs agree. **Takeaway:** a rule being expressible does not mean training will find it.
2. **The "k = 1 is best" claim has conditions.** It holds with unlimited depth. At fixed depth, using window 1 instead of window k can cost up to k extra layers, and in the paper's own WikiText runs local-only models preferred *larger* windows under RoPE and sinusoidal encodings. **Takeaway:** if your model is shallow, don't assume window 1 is best.
3. **Positional encodings blur the story.** The clean separation is for models with no position information. Real language models use RoPE or learned positions. The paper's own tables show RoPE and sinusoidal encodings change the picture and sometimes hurt (for example, hybrid k = 1 on `aΣ*` dropped from 100% to about 70% accuracy with RoPE). **Open question:** how much of the real-world gain from hybrid attention is the Y ability, and how much is a training or bias effect?
4. **The real-text evidence is thin.** One small GPT-2-style model on WikiText-2, with high perplexities (roughly 160 to 300), one training recipe, and the authors' own warning. The gain under learned positions (69.7 points) is far bigger than under RoPE (15.2) or sinusoidal (11.5), which suggests the effect depends on how position is handled and is not one universal number. **Takeaway:** it needs a larger, longer-trained replication before it should drive architecture choices.
5. **The model is idealized.** Fixed precision, strict masking, and regular languages are easy to analyze but far from what large language models do. The results say nothing about tasks outside the star-free family, and our dilution demo in the explorer is the simplest case of the idea, not the proof.
6. **No comparison to other ways of mixing in the previous token. (ours)** As far as we can tell from the paper's experiments, it does not compare against, for example, a short causal convolution, which could also give a "previous token" signal. So it cannot separate "local attention" from "any local mixing."
7. **A connection worth testing. (ours, not the paper's)** Trained language models are known to develop *previous-token heads* as part of "induction" circuits (Olsson et al., 2022). That looks like the same ability the paper proves local heads give. The paper does not make this claim, and checking it would take new experiments.

**Practical takeaway (ours).** If you design a small or efficient sequence model, giving a few heads a one-token window is cheap and has a clear theoretical reason behind it, so it is worth an ablation. It is not proven to help at scale.

## 11. Where this stands in 2026

The paper appeared at ACL in July 2026 ([ACL Anthology](https://aclanthology.org/2026.acl-long.1739/)). The arXiv version was first posted May 1, 2026 and is now at its third version (June 26, 2026). So it is recent and current; it was **not** published before 2026, so there is no older result to update. It builds directly on the authors' earlier paper on global attention ([arXiv:2505.23623](https://arxiv.org/abs/2505.23623), first posted May 2025 and revised December 2025). The two are best read together: the earlier one gives global = `LTL[P]`, and this one adds local and hybrid. The patterns it studies (local windows mixed with global heads) are still a standard design family in long-context models; the paper itself points to Longformer and BigBird.

## 12. Discussion question

> A global-only transformer can read **every** earlier token. Yet it cannot reliably decide whether a string **ends in `a`**. Why not? What is the *smallest change* that fixes this, and does that change make the global heads unnecessary?

Think it through before opening the answer.

<details><summary>Answer explained</summary>

**Why not.** To answer, the model has to isolate the *last* token. A global head returns a weighted *average* over all earlier tokens, so the last token is only a ~1/N slice. That slice shrinks as the string grows, and with finite-precision numbers it eventually vanishes. Also, with no position information the head cannot even tell which token is last. In the paper's logic terms, global-only transformers match `LTL[P]`, which has no "right before" operator (Prop. 2.4).

**Smallest fix.** Make one head **1-local**. It can read only one token, so its softmax weight is exactly 1 and it copies the previous token. That adds the Y ability.

**Does it make global heads unnecessary? No.** A 1-local-only model can recognize "ends in `a`" but not "starts with `a`", because the first token is out of its window. Global heads can. P and Y are *incomparable*, so you want both. Together they recognize "contains `ab`", which needs "somewhere earlier" (P) *and* "the token before that was `a`" (Y), and neither pure model can.

**Follow-up to push further.** With RoPE, would you expect the 1-local head's advantage to grow or shrink? What does the paper's WikiText result suggest?
</details>

## 13. Repository layout and how to run things

| Path | What it holds |
|---|---|
| [`src/`](src/) | `local_attention.py` (commented PyTorch), `PSEUDOCODE.md`, `README.md` (concept-to-code map) |
| [`experiments/`](experiments/) | The reproduction: `run_experiment.py`, `languages.py`, `make_figures.py`, `results.json`, `run_log.txt`, and its own README |
| [`docs/`](docs/) | The interactive explorer (`index.html`, built from `index.template.html` by `build.py`) |
| [`notebooks/`](notebooks/) | The guided notebook (`build_notebook.py` regenerates it) |
| [`paper/`](paper/) | `walkthrough.md` (deeper explanation) and `CITATION.md` |
| [`figures/`](figures/) | Result plots and explorer screenshots |
| [`script/`](script/) | The 15-minute two-person presentation script |

```bash
pip install -r requirements.txt
python src/local_attention.py                                   # print the three masks
python experiments/run_experiment.py --seeds 2 --steps 1500     # re-run our reproduction (about 10 minutes with 5 parallel processes)
python experiments/make_figures.py                              # redraw the figures
python docs/build.py                                            # rebuild the explorer from new results
```
To publish the explorer: *Settings → Pages → Deploy from a branch → `main` / `/docs`*.

## 14. References

**The paper**
1. Jiaoda Li and Ryan Cotterell. 2026. **Characterizing the Expressivity of Local Attention in Transformers.** *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 37485–37507. [ACL Anthology](https://aclanthology.org/2026.acl-long.1739/) · [arXiv:2605.00768](https://arxiv.org/abs/2605.00768). *Why it helps:* it is the subject of this resource. Read section 2 for the logic and section 4 for the link to transformers.

**From the paper's own reference list** (each one checked to exist)
2. Jiaoda Li and Ryan Cotterell. 2025. **Characterizing the Expressivity of Fixed-Precision Transformer Language Models.** [arXiv:2505.23623](https://arxiv.org/abs/2505.23623). *Why it helps:* the earlier result (global-only transformers = `LTL[P]`) that this paper extends. You need it to know what global attention alone can do.
3. Ashish Vaswani et al. 2017. **Attention Is All You Need.** [arXiv:1706.03762](https://arxiv.org/abs/1706.03762). *Why it helps:* the original transformer. Our code follows its attention and layer-norm structure.
4. Minh-Thang Luong, Hieu Pham, Christopher D. Manning. 2015. **Effective Approaches to Attention-based Neural Machine Translation.** [arXiv:1508.04025](https://arxiv.org/abs/1508.04025). *Why it helps:* an early "local attention," and the first sign that it can help quality.
5. Rewon Child, Scott Gray, Alec Radford, Ilya Sutskever. 2019. **Generating Long Sequences with Sparse Transformers.** [arXiv:1904.10509](https://arxiv.org/abs/1904.10509). *Why it helps:* introduced structured sparse attention patterns (including local ones) to make long inputs affordable.
6. Iz Beltagy, Matthew E. Peters, Arman Cohan. 2020. **Longformer: The Long-Document Transformer.** [arXiv:2004.05150](https://arxiv.org/abs/2004.05150). *Why it helps:* a widely used sliding-window design, the practical face of local attention.
7. Manzil Zaheer et al. 2020. **Big Bird: Transformers for Longer Sequences.** [arXiv:2007.14062](https://arxiv.org/abs/2007.14062). *Why it helps:* mixes local, global, and random attention, a close cousin of the hybrid idea.

**To go deeper**
8. Catherine Olsson et al. 2022. **In-context Learning and Induction Heads.** [transformer-circuits.pub](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html). *Why it helps:* shows trained models building previous-token heads, a plausible real-world counterpart of the Y ability (our point 7 in section 10).
9. Jay Alammar. **The Illustrated Transformer.** [jalammar.github.io/illustrated-transformer](https://jalammar.github.io/illustrated-transformer/). *Why it helps:* the clearest picture-based walk-through of attention if the mask idea feels new.
10. Jay Alammar and Maarten Grootendorst. 2024. ***Hands-On Large Language Models.*** O'Reilly Media. [O'Reilly](https://www.oreilly.com/library/view/hands-on-large/9781098150952/). *Why it helps:* illustrated chapters on attention and the transformer block (chapters 1 and 3) and on tokenization (chapter 2). Good grounding before reading the paper.
11. Lewis Tunstall, Leandro von Werra, Thomas Wolf. 2022. ***Natural Language Processing with Transformers, Revised Edition.*** O'Reilly Media. [O'Reilly](https://www.oreilly.com/library/view/natural-language-processing-with-transformers/9781098136789/). *Why it helps:* a hands-on Hugging Face guide to transformer internals, like the course notebooks.

**Course materials this resource builds on** (DS 6340): the *Transformer Explainer* ([poloclub.github.io/transformer-explainer](https://poloclub.github.io/transformer-explainer/)) and the course's Hugging Face visualization Space, which inspired the explorer's click-through style; and the class notebooks on exploring transformers, attention on the transformer architecture, and tokenizers, which inspired the guided notebook.

## 15. Glossary

* **Token**: one input symbol (a word piece in real models, a letter like `a` here).
* **EOS**: a special last token; the model's answer is read from it.
* **Attention head**: one "reader" in a layer; it decides which earlier tokens to read and returns a weighted average of what it read.
* **Query, key, value**: the token doing the reading is the query; tokens it may read are keys; what it gets back is their values.
* **Mask**: a yes/no table that says which tokens each token may read. The only difference between global, local, and hybrid attention.
* **Global / local (k-local) / hybrid**: read all earlier tokens / read only the k tokens just before / a layer with both kinds of heads.
* **Language, recognizer**: a rule that accepts some strings and rejects others; a model that answers yes/no for it.
* **Expressivity**: the set of rules a model is *able* to compute (not what it happens to learn).
* **P / Y**: "at some earlier position" / "at the position right before." Global attention gives P; 1-local attention gives Y.
* **LTL (linear temporal logic)**: a small language for describing patterns in a string by talking about "earlier" and "right before."
* **Positional encoding / NoPE**: extra signals telling the model where each token is / using none. **RoPE** and **sinusoidal** are two popular kinds.
* **Fixed precision**: numbers are stored with limited resolution, like real computers.
* **Length generalization**: training on short strings and testing on much longer ones.
* **Longest perfect length**: the longest test length up to which a model is 100% accurate.
* **Perplexity**: how surprised a language model is by real text; lower is better.

## 16. AI-assistance disclosure

We used Claude (Anthropic) to help read the paper, write the code, build the explorer and notebook, and draft this write-up. We checked the technical content against the paper and can explain the parts: the masks, why a 1-local head copies the previous token, the P and Y logic, and how to read the experiments. Anything that is our own interpretation or our own run is labeled **(ours)**.
