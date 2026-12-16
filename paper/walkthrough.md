# A walkthrough of the paper, in plain language

This is the longer companion to the [README](../README.md). It follows the paper in order and explains each part with small examples. If you read only one other file, read the README first, then come here for detail.

Everything here is the paper's content unless it is marked **(ours)**. Section and theorem numbers refer to the paper: Li & Cotterell (2026), *Characterizing the Expressivity of Local Attention in Transformers*.

## Contents
1. [How the paper is organized](#1-how-the-paper-is-organized)
2. [The core question](#2-the-core-question)
3. [Linear temporal logic with three worked examples](#3-linear-temporal-logic-with-three-worked-examples)
4. [The theorems, one by one](#4-the-theorems-one-by-one)
5. [Why attention heads match logic operators](#5-why-attention-heads-match-logic-operators)
6. [The experiments in more detail](#6-the-experiments-in-more-detail)
7. [Common misreadings](#7-common-misreadings)
8. [If you only have 30 minutes with the paper](#8-if-you-only-have-30-minutes-with-the-paper)

---

## 1. How the paper is organized

| Paper section | What it does | Where we explain it |
|---|---|---|
| 1 Introduction | The puzzle (local attention helps), the claim, the preview of results | README §1–2 |
| 2 Linear Temporal Logic | Defines the logic pieces, proves how the fragments compare | README §3, this file §3–4 |
| 3 The Transformer | Defines the transformer exactly: masks, heads, layers, fixed precision | README §3.2, §5 |
| 4 Characterizing Transformers | The main theorems linking transformers to logic | README §4, this file §4–5 |
| 5 Empirically Verifying the Theory | Formal-language experiments | README §8.1, this file §6 |
| 6 An Experiment on Natural Language | WikiText-2 experiment | README §8.2 |
| Appendices A–D | Logic definitions, background, proofs, full result tables | this file §4, §6 |

## 2. The core question

Imagine you want to know whether a machine can recognize this rule: **"the string ends with `a`."**

A person does it by glancing at the last letter. For a transformer reading left to right, the last token must be *found and separated from everything before it*. The paper asks, precisely, which attention designs can do that and which cannot, and then asks the same for a family of similar rules. The reason to use rules like this (instead of real text) is that for each rule we know exactly what is required, so we can say "this design is *able* to do it" or "this design is *not able*."

## 3. Linear temporal logic with three worked examples

The paper describes rules with a tiny language called linear temporal logic. A formula is evaluated at the position just **after** the string (the EOS position; paper Appendix A.3). The pieces used:

* `π_a`: the token **at this position** is `a`.
* `Yψ`: ψ is true at the **previous** position.
* `Pψ`: ψ is true at **some** earlier position (strictly before this one).
* `⊤`: always true. So `P⊤` means "there is some earlier position," which is false at the very first position.
* `¬`, `∧`, `∨`: not, and, or.

Take the string **`cabca`** plus EOS:

| position | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| token | c | a | b | c | a | EOS |

**Example 1: "ends with `a`" = `Y π_a`.** Evaluate at position 6. `Y π_a` asks whether position 5 is an `a`. It is. **Accept.** (Only the previous position mattered. No "somewhere earlier" was needed.)

**Example 2: "starts with `a`" = `P(π_a ∧ ¬P⊤)`.** Look for an earlier position that is `a` *and* has nothing before it (`¬P⊤` is true only at position 1). Position 1 is `c`, so **reject.** On `abcca` the same formula finds `a` at position 1 and accepts. (Only "somewhere earlier" was needed. The "immediately before" operator was not used.)

**Example 3: "contains `ab`" = `P(π_b ∧ Y π_a)`.** Look for an earlier position that is `b` *and* whose previous position is `a`. Position 3 is `b` and position 2 is `a`. **Accept.** (Both abilities were needed: "somewhere earlier" to find the spot, and "immediately before" to check what came right before it.)

This is the whole point in miniature: some rules need only `P`, some only `Y`, and some need both together.

## 4. The theorems, one by one

For each result: what it says, why it matters, and a tiny example.

### Theorem 2.2: `LTL[Y]` = definite languages
* **Says:** rules that use only "immediately before" are exactly the rules decided by the **last few tokens** (a "definite" language is one decided by a bounded-length suffix).
* **Matters:** it tells us what 1-local attention alone can do: look at a fixed-size end of the string and nothing more.
* **Example:** "ends with `ab`" is `Y π_b ∧ Y(Y π_a)`-style: only the last two tokens matter.

### Propositions 2.3 and 2.4, Corollary 2.5: P and Y are incomparable
* **Says:** there is a rule P can express but Y cannot ("starts with `a`"), and a rule Y can express but P cannot ("ends with `a`").
* **Matters:** neither kind of attention is a stronger version of the other. Each has something the other lacks.
* **Why "ends with `a`" is out of P's reach:** the earlier paper proved `LTL[P]` defines only a specific family ("left-deterministic polynomials"), and "ends with `a`" is not in it.

### Theorem 2.7: a precise test for `LTL[P, Y]`
* **Says:** whether a rule is definable with P and Y can be checked on its minimal automaton (the smallest state machine that decides the rule): it must avoid a certain forbidden pattern of states (paper Fig. 1). The same fact is stated in algebra ("locally R-trivial").
* **Matters:** it gives a way to prove that some rules are *out of reach* for hybrids.
* **What the forbidden pattern looks like:** two states `q` and `q'` where you can move `q → q'` by reading some word `u` and `q' → q` by reading `v`, *and* some word `x` brings each of them back to itself. In our plain reading **(ours)**, this is the signature of needing to keep a running count that can go up and down.

### Theorem 2.8: locally testable languages are inside `LTL[P, Y]`
* **Says:** any rule built from three kinds of facts, "this short substring appears somewhere," "the string starts with this," "the string ends with this," plus and/or/not, can be written with P and Y.
* **Matters:** these are close to what *n*-gram models capture, so hybrids can express the rules of that whole family.
* **Example:** "contains `ab`" `P(π_b ∧ Yπ_a)`. In general, a longer substring `u₁u₂…u_m` is `P(π_{u_m} ∧ Y(π_{u_{m-1}} ∧ … ∧ Y π_{u₁}))` (this nesting is the paper's Appendix C.3 construction).

### Examples at the limits (section 2.4)
* `(ab)*` (the string is `ab` repeated): **inside** `LTL[P, Y]`. Its minimal automaton has 2 states and does not contain the forbidden pattern.
* `(a(ab)*b)*` (well-balanced brackets nested at most **2** deep, where `a` is "(" and `b` is ")"): **outside**. Its automaton has 3 states (nesting depth 0, 1, 2) and contains the forbidden pattern, with `q = q0`, `q' = q1`, `u = a`, `v = b`, `x = ab`. In our plain words **(ours)**: to know whether a closing bracket is allowed you must track the nesting depth, and P and Y together cannot count nesting levels.

### Theorem 2.9, Corollary 2.10: the combination is strictly stronger
* **Says:** `LTL[P]` and `LTL[Y≤k]` are still incomparable for every window size k, so `LTL[P, Y≤k]` is strictly stronger than each one alone.
* **Matters:** this is the formal statement "hybrid beats global-only and local-only."
* **Example of a rule only Y≤k can do:** "there is an `a` among the last k positions." It is not definable with P alone.

### Propositions 2.11 and 2.12: bigger windows are weaker
* **Says:** for k > 1, `LTL[Y≤k]` is strictly less expressive than `LTL[Y]`, and the same holds when P is added.
* **Matters:** this is why a window of **1** is the strongest local choice. (Y≤1 is just Y.)
* **Intuition:** with a window of 1 you can chain "the previous one, and the one before that" by stacking layers. A window of k blends k tokens into one average, which loses detail you cannot recover.

### Proposition 2.13: positional information can erase the gap
* **Says:** if the model can use modular position signals, "my position leaves remainder r when divided by m" for m at least k, then `Y≤k` becomes as strong as `Y`.
* **Matters:** it explains why the clean "window 1 is best" result belongs to the no-position setting, and why the experiments with RoPE and sinusoidal encodings are messier.

### Theorems 4.1, 4.2, 4.3: the link to transformers
| Theorem | If every head uses… | The recognized languages are exactly those definable in… |
|---|---|---|
| 4.1 (earlier paper) | the global mask | `LTL[P]` |
| 4.2 (new) | the k-local mask | `LTL[Y≤k]` |
| 4.3 (new) | some global and some k-local heads | `LTL[P, Y≤k]` |

Theorem 4.3 follows directly from 4.1 and 4.2. The headline consequences (paper §4.1 "Outlook"):
* Hybrid transformers are **strictly more expressive** than global-only or local-only ones.
* **1-local attention is the strongest choice** within local attention (from Props 2.11 and 2.12 together with Theorems 4.2 and 4.3).
* Two caveats the paper states right away: a **depth overhead** and **positional encodings** (below).

## 5. Why attention heads match logic operators

Here is the intuition behind Theorems 4.1 and 4.2, in our words **(ours, a plain-language reading; the proofs are in the paper and its predecessor)**.

* A head that may read **all earlier tokens** computes a weighted average over them. An average is good at "did something happen *somewhere*?" (`P`), because a signal that appears anywhere shows up in the average. It is bad at "what was *exactly* the previous token?" because that token is one slice of many.
* A head that may read **only the previous token** has a single item in its softmax, so the output is that token's value, exactly. That is `Y`.
* **Layers stack operators.** Each temporal operator needs at least one layer to compute (paper §4, "Depth Overhead"). Nesting like `P(π_b ∧ Y π_a)` therefore takes more than one layer: the first layer can compute "is my previous token an `a`?" at every position, and the second can ask "did any earlier position say it is a `b` with an `a` before it?"
* **Depth overhead.** Writing `Y≤k ψ` as a disjunction `Yψ ∨ YYψ ∨ … ∨ Y^kψ` can raise the nesting depth by up to `k − 1`. So replacing one k-local head by 1-local heads can cost up to k layers. With unlimited depth, no problem; with a fixed small depth, a bigger window can still help.

## 6. The experiments in more detail

### 6.1 Formal languages (paper §5 and Appendix D)

**The pipeline in plain steps**
1. Pick a rule (for example, "contains `ab`").
2. Generate lots of strings of length at most 40, each labeled in or out.
3. Train a transformer to output the right label from the EOS position.
4. Test on strings of length 41 to 500 that the model has never seen. For each length, 512 test strings.
5. Record accuracy per length, and the **longest perfect length**.
6. Repeat for each attention type (local k = 1, 2, 4; hybrid k = 1, 2, 4; global), each positional encoding (none, RoPE, sinusoidal), 5 seeds, 3 learning rates.

**Model and training:** 5 layers, width 64, 8 heads, 1,000,000 steps, Adam, batch 128, about an hour per run on one 24 GB GPU.

**Reading the paper's Figure 3 (the heatmap).** Rows are the eight rules grouped by logic class (`LTL[Y]` at the bottom, `LTL[S]` at the top). Columns are the attention type (L = local, H = hybrid, G = global), with the window size k labeled, repeated for each positional encoding. Each cell's color is the **longest perfect length, maximum over runs**, from 0 to 500. A bright cell means at least one run learned the rule completely.

**The full table for no positional encoding** (paper Appendix Table 4, mean longest perfect length over runs; 500 is perfect everywhere; "0" means never perfect; the last column is global-only):

| Rule (class) | Local k=1 | Local k=2 | Local k=4 | Hybrid k=1 | Hybrid k=2 | Hybrid k=4 | Global |
|---|---|---|---|---|---|---|---|
| Ends with `a` (Y) | **500** | 42 | 78 | **500** | 157 | 67 | 53 |
| Ends with `ab` (Y) | **500** | 42 | 68 | **500** | 152 | 62 | 51 |
| Starts with `a` (P) | 0 | 0 | 0 | 494 | 475 | 432 | 359 |
| `Σ*aΣ*bΣ*` (P) | 0 | 0 | 0 | 484 | 452 | 453 | 459 |
| Contains `ab` (P,Y) | 0 | 0 | 0 | 452 | 476 | 61 | 61 |
| `(ab)*` (P,Y) | 0 | 0 | 0 | 436 | 437 | 358 | 81 |
| `{a,b,d}*a{c,d}*` (beyond) | 0 | 0 | 0 | 73 | 203 | 72 | 65 |
| Depth-2 brackets (beyond) | 0 | 0 | 0 | 82 | 82 | 75 | 137 |

What to notice:
* Row by row, the **hybrid with k = 1** is the only column that is high on **every** rule in the P, Y, and P+Y classes.
* **Local-only** is high only in the two "ends with" rows, and only for k = 1.
* **Global-only** is high on the two P rows and low on the Y and P+Y rows. (The mean for "starts with `a`" is 359 because not every run succeeded; the best runs reached 500.)
* **Beyond rows:** nothing is close to 500, as the theory predicts.
* **Larger windows** (k = 2, 4) fall short even on the easiest rows, as discussed in the paper's section 5.3.1. One exception to note: hybrid k = 2 does well on "contains `ab`" (476), while hybrid k = 4 does not (61).

**Positional encodings (paper §5.3.2).** See README §8.1. The short version: they did not give global-only models the previous-token ability, RoPE narrowed the gap between window sizes but hurt elsewhere, and sinusoidal encodings generally lowered performance.

**An appendix detail worth noticing (ours).** In the paper's RoPE tables (Tables 2 and 5), local-only transformers with k = 4 reached 100% accuracy and a perfect length of 500 on the depth-2 bracket language, which is *outside* what the no-position theory allows. The main text does not single this out. A natural reading is that RoPE supplies position information the no-position theory does not cover, which is consistent with the paper's remark that positional encodings can change the picture. We have not tested this ourselves.

### 6.2 WikiText-2 (paper §6)
See README §8.2 for the full setup and numbers. In one sentence: replacing half the heads of a GPT-2-small-style model with 1-local heads lowered perplexity under all three positional encodings (by 69.7, 15.2, and 11.5 points), with the authors cautioning that it is a small-scale sanity check.

### 6.3 What our reproduction adds **(ours)**
We re-ran a smaller version of 6.1 (see README §9). It matches the direction of the paper's table on the rules we ran, with 2 seeds and a much smaller model and training budget, so we treat it as a sanity check.

## 7. Common misreadings

* **"The paper says local attention is better than global attention."** No. It says they are *incomparable*: each can do something the other cannot, and a hybrid can do both.
* **"A window of 1 is always the best choice."** No. It is the most *expressive* local window when depth is unlimited. At fixed depth, with positional encodings, the paper's own results show larger windows can do better.
* **"The theory proves hybrids will train better."** No. The theory is about what is possible, not what gradient descent finds. The experiments show agreement at small scale but also training failures where the theory says success is possible (larger windows).
* **"The WikiText result proves the theory."** No. The authors call it a lightweight sanity check, and the effect size varies a lot with the positional encoding.
* **"Fixed precision means the model is bad at long strings."** No. It means numbers are finite-resolution, as in real hardware. That assumption is what makes the exact logic connection possible.

## 8. If you only have 30 minutes with the paper

1. Read the **Introduction** (section 1) and **Conclusion** (section 7): 5 minutes.
2. Read **section 2.3 and 2.4.1 to 2.4.2** (P versus Y, locally testable languages, the Dyck example): 8 minutes.
3. Read **section 4 including the "Outlook"** (theorems and the two caveats): 7 minutes.
4. Skim **section 5.3** and **Figure 3** (the heatmap) and **section 6.2**: 7 minutes.
5. Skip the proofs (Appendix C) unless you need them.
