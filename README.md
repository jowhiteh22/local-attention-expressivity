# Local Attention Expressivity: why looking at the previous token makes transformers stronger

> A standalone learning resource for **"Characterizing the Expressivity of Local Attention in Transformers"**
> (Jiaoda Li & Ryan Cotterell, ACL 2026).
>
> DS 6340-02 Gen AI Models in Theory & Practice (Fall 2026), Vanderbilt University. Presenters: Jordan Whitehouse and Jacqueline Huang.

| | |
|---|---|
| **▶ Interactive explorer** | `docs/index.html`, live at **https://jowhiteh22.github.io/local-attention-expressivity/** once GitHub Pages is on. Or just open the file in a browser. |
| **▶ Guided notebook** | [`notebooks/local_attention_guided.ipynb`](notebooks/local_attention_guided.ipynb) ([open in Colab](https://colab.research.google.com/github/jowhiteh22/local-attention-expressivity/blob/main/notebooks/local_attention_guided.ipynb)) |
| **▶ Presentation video** | _link added after recording_ |
| **▶ Talk script** | [`script/`](script/) |
| **▶ The paper** | [ACL Anthology](https://aclanthology.org/2026.acl-long.1739/) · [arXiv:2605.00768](https://arxiv.org/abs/2605.00768) |

## How to read this repository

Read in order. Each section builds on the last, and none needs a presenter.

1. [The paper in one minute](#1-the-paper-in-one-minute)
2. [Problem and contribution](#2-problem-and-contribution)
3. [Background: two ideas you need](#3-background-two-ideas-you-need)
4. [How it works: global, local, and hybrid attention](#4-how-it-works-global-local-and-hybrid-attention)
5. [Pseudocode and code](#5-pseudocode-and-code)
6. [Try it yourself: the interactive explorer](#6-try-it-yourself-the-interactive-explorer)
7. [Results: the paper's evidence and our reproduction](#7-results-the-papers-evidence-and-our-reproduction)
8. [Critique, tradeoffs, and open questions](#8-critique-tradeoffs-and-open-questions)
9. [Where this stands in 2026](#9-where-this-stands-in-2026)
10. [Discussion question](#10-discussion-question)
11. [Repository layout and how to run things](#11-repository-layout-and-how-to-run-things)
12. [References](#12-references)
13. [AI-assistance disclosure](#13-ai-assistance-disclosure)

---

## 1. The paper in one minute

A standard (decoder) transformer lets every token read **every earlier token**: *global attention*. *Local attention* lets a token read only a **small window of recent tokens**. Everyone assumes local attention is a cheaper, weaker version of global attention, a trade of quality for speed. Yet models with local attention are often **better**, and nobody had a formal reason why.

Li & Cotterell give one. Using the logic of "what a model can recognize", they prove that:

* global attention can express "at **some earlier** position…" (operator **P**) and nothing like "at the position **right before**…";
* local attention adds exactly that second ability, operator **Y**;
* so global and local attention are **complementary**, and a **hybrid** with both is *strictly* more expressive than either alone;
* the strongest local head is the simplest one: a window of **1** (just the previous token).

## 2. Problem and contribution

**The limitation that motivated the work.** Local attention is usually justified by efficiency: global attention costs *O(N²)* in sequence length, local attention *O(N·k)*. That framing predicts local attention should be *worse*. But it has been observed to *help* quality, in machine translation (Luong et al., 2015) and language modeling (Child et al., 2019; Beltagy et al., 2020; Zaheer et al., 2020), even at equal compute. That is unexplained.

**What earlier approaches did.** Prior work *used* local or sparse attention patterns and reported empirical gains (Luong 2015; Sparse Transformers 2019; Longformer and BigBird 2020). The paper's own predecessor, Li & Cotterell (2025), characterized **global-only** fixed-precision transformers: they correspond exactly to linear temporal logic with a single "past" operator, **LTL[P]**. But it said nothing about local attention.

**What this paper adds.**

| Contribution | Where |
|---|---|
| Local attention adds a **second temporal operator Y** ("right before"), which enlarges the recognizable regular languages. | Thm 4.2 |
| Global-only = LTL[P]; k-local-only = LTL[Y≤k]; hybrid = LTL[P, Y≤k]. | Thms 4.1–4.3 |
| **P and Y are incomparable**: neither subsumes the other, so hybrid is strictly stronger than both. | Cor. 2.5, 2.6, 2.10 |
| The **locally testable languages** (closely related to n-gram models) are all definable with P and Y. | Thm 2.8 |
| Among local windows, **k = 1 is the most expressive** (k > 1 is strictly weaker, at unbounded depth). | Props 2.11, 2.12 |
| Experiments: formal-language length generalization and a small WikiText-2 language model both agree with the theory. | §5, §6 |

**What changed and why it matters.** Before: "local attention is a speed trick." After: "local attention gives a transformer a capability (precise 'previous-token' reading) that global attention provably cannot provide, so mixing the two is principled, not just economical."

## 3. Background: two ideas you need

### 3.1 Recognizers and formal languages
A *formal language* is a rule that accepts some strings and rejects others, for example "strings ending in `a`". A transformer used as a **recognizer** reads a string followed by an end-of-sequence token (EOS) and outputs yes/no from the EOS position. Formal languages are a clean ruler: they let us say exactly what a model **can** compute, not just what it happened to learn.

### 3.2 Linear temporal logic (LTL) and its operators
LTL describes rules about a string by talking about positions in time. The paper uses these operators (evaluated at the last position, EOS):

| Operator | Plain meaning | Example |
|---|---|---|
| **P ψ** | ψ was true at **some** earlier position | "somewhere before, there was an `a`" |
| **Y ψ** | ψ was true at the position **immediately before** | "the previous token was `a`" |
| **Y≤k ψ** | ψ was true at one of the previous **k** positions | "an `a` within the last 3 tokens" |

Note that Y* (look back any number of steps) is the same thing as P. Key facts proved in the paper:

* **LTL[Y]** defines exactly the **definite** languages: those decided by a bounded suffix (like "ends in `ab`"). (Thm 2.2)
* **LTL[P]** and **LTL[Y]** are **incomparable**: "starts with `a`" needs P but not Y; "ends with `a`" needs Y but not P. (Props 2.3, 2.4)
* **LTL[P, Y]** is strictly stronger than both and contains every locally testable language, e.g. "contains the substring `ab`". (Cor. 2.6, Thm 2.8)
* It still stops short of full star-free languages: **bounded Dyck depth 2** `(a(ab)*b)*` is beyond it. (§2.4.2)

```mermaid
graph TD
    S["LTL[S]: all star-free languages<br/>(e.g. Dyck depth 2)"]
    PY["LTL[P,Y]: hybrid global + 1-local<br/>(e.g. contains 'ab', (ab)*)"]
    P["LTL[P]: global only<br/>(e.g. starts with a)"]
    Y["LTL[Y]: 1-local only<br/>(e.g. ends with a)"]
    P --> PY
    Y --> PY
    PY --> S
```
*Arrows mean "strictly contained in". P and Y have no arrow between them: they are incomparable.*

## 4. How it works: global, local, and hybrid attention

The method **does not change the transformer**. It changes **one thing**: the **mask** on each attention head.

Standard attention (paper Eqs. 5–8): scores `S = QKᵀ/√d`, then
`α = softmax(S ⊙ M)`, then output `O = αV`. The mask `M` is an N×N table of 0/1.

| Attention type | Mask (paper Eqs. 10–11) | A token reads… |
|---|---|---|
| **Global** | `M[n,m] = 1 iff m < n` | every earlier token |
| **k-local** | `M[n,m] = 1 iff max(1, n−k) ≤ m < n` | only the k tokens right before it |
| **Hybrid** | some heads use one, some the other (Eq. 12) | both views at once |

For five tokens (1 = allowed to read):

```
global              1-local             3-local
. . . . .           . . . . .           . . . . .
1 . . . .           1 . . . .           1 . . . .
1 1 . . .           . 1 . . .           1 1 . . .
1 1 1 . .           . . 1 . .           1 1 1 . .
1 1 1 1 .           . . . 1 .           . 1 1 1 .
```

### Why does a 1-local head add something global attention cannot do?
* A **global** head outputs a *weighted average of everything before*. The previous token is one slice of that average, and the slice shrinks like 1/N as the string grows. With finite precision, the last token's contribution eventually rounds away. Without positional information the head also cannot tell *which* token is the last.
* A **1-local** head has exactly **one** allowed key, so its softmax weight is exactly 1: it **copies the previous token's value**, sharply, at any length.

You can watch this happen in tab 2 of the [explorer](docs/index.html) and in Part 2 of the [notebook](notebooks/local_attention_guided.ipynb). (That demo is the *intuition*; the paper's theorem is exact: global-only fixed-precision transformers cannot define "ends in `a`" at all.)

### Two things the paper is careful about
* **Depth overhead.** Replacing a k-local head by 1-local heads can require up to k stacked layers (each `Y` needs a layer). So "1-local is strongest" holds for unbounded depth; at fixed depth a larger window can still be useful.
* **Positional encodings.** The strict separation holds with **no** positional encodings (NoPE). Sufficiently rich position information (modular predicates) can erase the gap between window sizes (Prop. 2.13), though the paper notes sinusoidal/rotary encodings realize such predicates only in a rational variant not used in practice.

## 5. Pseudocode and code

**Pseudocode for the core step** (full version with intuition in [`src/PSEUDOCODE.md`](src/PSEUDOCODE.md)):

```
function BUILD_MASK(N, head_type):            # N = number of positions (tokens + EOS)
    M ← N×N zeros
    for n in 1..N:
        if head_type = GLOBAL:  M[n, m] ← 1  for m in 1..n-1
        else:                   M[n, m] ← 1  for m in max(1, n-k)..n-1     # k-local

function HEAD(H, M):                          # H: one vector per position
    Q, K, V ← Θ_Q·H, Θ_K·H, Θ_V·H
    for each position n:
        S[n, m] ← (Q[n] · K[m]) / sqrt(d_k)              for all m
        α[n, :] ← softmax of S[n, :] over {m : M[n, m] = 1}   # 0 weights if nothing visible
        O[n] ← Σ_m α[n, m] · V[m]
    return O

function HYBRID_ATTENTION(H, head_types):     # e.g. [1, 1, GLOBAL, GLOBAL]
    return Σ_h Θ_h · HEAD(H, BUILD_MASK(N, head_types[h]))
```

**Documented PyTorch** ([`src/local_attention.py`](src/local_attention.py)): the whole idea is one line, `scores = scores.masked_fill(~M, -1e9)`, where each head gets its own `M`. Start with [`src/README.md`](src/README.md), which maps every transformer concept you already know to a line of code.

```python
from local_attention import Recognizer, make_head_types
model = Recognizer(vocab_size=4, head_types=make_head_types("hybrid", k=1))   # 2 heads 1-local, 2 global
```

## 6. Try it yourself: the interactive explorer

Open **[`docs/index.html`](docs/index.html)** (or the live Pages link above). Four short activities, each with plain-English directions and a "you should see" for every step:

| Tab | You can… | You learn… |
|---|---|---|
| **1 · Masks** | Pick global-only / local-only / hybrid, drag the window k, click any token to see exactly what it reads in each of the 4 heads; type a sequence length to see the cost | The mask is the only difference; the cost story |
| **2 · Why local?** | Drag length and numeric precision and see when a global head can no longer tell "ends in a" from "ends in b" | Why global attention dilutes the last token |
| **3 · Predict** | Predict which attention types can recognize six rules, then check | Global = P, local = Y, hybrid = both |
| **4 · Results** | Click through our reproduction heatmap and per-seed curves | Theory shows up in trained models |

Prefer code? Use the **guided notebook** ([Colab](https://colab.research.google.com/github/jowhiteh22/local-attention-expressivity/blob/main/notebooks/local_attention_guided.ipynb)): build masks yourself, see the dilution, read the model, train three tiny transformers, and test your predictions. It runs on CPU in a few minutes.

![Explorer: masks](figures/explorer_masks.png)

## 7. Results: the paper's evidence and our reproduction

### 7.1 What the paper reports
**Formal languages (§5).** Transformers trained on strings of length ≤ 40 and tested on lengths 41–500, with global, local, and hybrid attention (window sizes 1, 2, 4), three positional-encoding settings, 5 seeds and 3 learning rates per cell. Metric: *longest perfect length* (the longest length at which accuracy is still 100%).

| Setting (no positional encoding) | Result |
|---|---|
| **Local-only** | Succeeds exactly on the LTL[Y] languages (e.g. "ends in a"). |
| **Global-only** | Succeeds only on LTL[P] languages (e.g. "starts with a"). |
| **Hybrid** | Succeeds on all LTL[P,Y] languages; strongest with **k = 1**. |
| **Beyond LTL[P,Y]** (Dyck depth 2, a right-deterministic polynomial) | Nobody generalizes perfectly; hybrid gets the best partial results. |
| **Larger windows (k = 2, 4)** | Fail even on some definite languages; k = 1 is consistently the strongest. |
| **RoPE / sinusoidal encodings** | Do **not** rescue global-only models; they narrow the k-gap somewhat but often hurt elsewhere. |

**Natural language (§6).** A GPT-2-small-style model (12 layers, 768 wide, 12 heads) trained from scratch on **WikiText-2**, same setup in every run, only the attention pattern varies. Hybrid attention with k = 1 beat global-only under every positional encoding, reducing perplexity by **69.7 (learned), 15.2 (RoPE), and 11.5 (sinusoidal)** points. Local-only models also beat global-only on this dataset, which the theory allows because the two are incomparable. The authors call it a lightweight sanity check.

### 7.2 Our reproduction (laptop scale)
We re-ran the formal-language protocol on a CPU: 2-layer, 64-wide, 4-head transformers with no positional encoding, trained on lengths 1–40, tested on lengths 50–500 over the alphabet {a, b, c}. Code and raw numbers: [`experiments/`](experiments/).

![Heatmap of longest perfect length](figures/heatmap_longest_perfect_length.png)

Mean accuracy at length 500 (average over 2 seeds; ✓ in the heatmap means the best seed was ≥ 99.5% at every tested length):

| Rule (fragment) | global | 1-local | hybrid k=1 | local k=4 | hybrid k=4 |
|---|---|---|---|---|---|
| ends in a, Σ\*a (Y) | 57% | **100%** | **100%** | 88% | 76% |
| starts with a, aΣ\* (P) | **100%** | 50% | **100%** | 50% | **100%** |
| a before some b, Σ\*aΣ\*bΣ\* (P) | **100%** | 77% | **100%** | 88% | **100%** |
| contains ab, Σ\*abΣ\* (P,Y) | 94% | 61% | **100%** | 72% | 100%\* |
| (ab)\* (P,Y) | 51% | 49% | 86%† | 51% | 51% |

\* hybrid k=4 reaches 100% at length 500 but not at every shorter length, so it is not "perfect" in the heatmap.
† one of two seeds was perfect at every length, the other was not.

**The pattern matches the theory:** global solves only the LTL[P] rows, 1-local only the LTL[Y] row, hybrid solves all five (one seed on the hardest). The k = 4 columns are mostly worse than k = 1, echoing the paper.

**What this does and does not show.** It reproduces the *direction* of the paper's results at small scale. It is only 2 seeds × 1,500 steps per cell (the paper uses 5 seeds × 3 learning rates), so single failures are not proofs: ✗ means "did not reach perfect length generalization in our budget". The theory supplies the impossibility; our runs supply evidence that it shows up in practice.

![Accuracy vs length](figures/accuracy_vs_length.png)

## 8. Critique, tradeoffs, and open questions

**What the paper establishes well.** The theory is clean, exact, and checkable: each claim is a theorem with a stated model (strict masking, fixed precision, soft attention), and the formal-language experiments test it directly with a clear success criterion. The framing resolves a real puzzle (why restricting attention doesn't just lose capacity).

**Where we would be careful, and what to do about it.**

1. **"Can express" is not "will learn".** The theorems are about expressivity, not trainability. The paper itself finds that larger windows (k = 2, 4) fail even on definite languages that are expressible, and our k = 4 runs agree. *Implication:* do not assume a theoretically expressible pattern will be found by gradient descent; check with a quick probe like ours.
2. **The strongest claim ("k = 1 is best") is conditional on depth.** At unbounded depth 1-local dominates; at fixed depth the paper itself notes up to k−1 extra layers may be needed, and in its WikiText runs local-only models actually preferred *larger* windows under RoPE and sinusoidal encodings. *Implication:* if you are depth-limited, don't blindly shrink the window to 1.
3. **Positional encodings blur the separation.** The clean results are for NoPE. Real LMs use RoPE or learned positions, which can partly simulate a previous-token read, and the paper's own experiments show the gap between window sizes narrows (and some encodings hurt). *Open:* how much of the real-world hybrid gain is the Y operator versus an optimization or inductive-bias effect?
4. **The natural-language evidence is thin.** One small GPT-2-style model on WikiText-2 (a small corpus), with very high perplexities (roughly 160 to 300), one training budget, and the authors' own caution. The perplexity gain under learned positions (69.7) is much larger than under RoPE (15.2) or sinusoidal (11.5), which suggests an interaction with position handling rather than a universal effect. *Action:* the claim needs larger-scale, longer-trained replication before it should guide architecture decisions.
5. **Idealized model.** Fixed precision, strict causal masking, and regular languages are tractable but far from LLM reasoning; the results say nothing about tasks outside LTL[S], and the dilution intuition we show in the explorer is the simplest case, not the proof.
6. **Missing comparisons.** The paper compares attention *patterns* but not against other cheap ways to inject a previous-token signal (e.g. a short causal convolution), so it does not separate "local attention" from "any local mixing".
7. **A connection worth testing (ours, not the paper's).** Trained language models are known to learn *previous-token heads* as part of induction circuits (Olsson et al., 2022). That looks like the same capability the paper formalizes, suggesting a link between expressivity theory and learned circuits; the paper doesn't make this claim, and it would need to be tested.

**Practical takeaway.** If you design a small or efficient sequence model, giving a few heads a 1-token (previous-token) window is cheap, theoretically motivated, and worth an ablation; don't treat it as proven at scale.

## 9. Where this stands in 2026

The paper was published at ACL in July 2026 ([ACL Anthology](https://aclanthology.org/2026.acl-long.1739/); arXiv v1 May 1, 2026, current v3 June 26, 2026), so it is current rather than pre-2026. It extends the authors' own earlier global-attention characterization ([arXiv:2505.23623](https://arxiv.org/abs/2505.23623), first submitted May 2025, revised December 2025), and the two should be read together: that paper gives global = LTL[P], this one adds local and hybrid. Local, windowed, and hybrid patterns remain a standard design family (the paper cites Longformer and BigBird, and notes modern LMs are deep, which is what makes the depth caveat in §8 mild in practice).

## 10. Discussion question

> A global-only transformer can read **every** earlier token. Yet it cannot reliably decide whether a string **ends in `a`**. Why not? What is the *smallest change* that fixes it, and does that change make the global heads unnecessary?

Think it through before opening the answer.

<details><summary>Answer explained</summary>

**Why not.** To answer, the model must isolate the *last* token. A global head returns a softmax-weighted *average* over all earlier tokens, so the last token is a ~1/N slice that is lost as N grows (and rounded away under fixed precision), and without positional information the head cannot even tell which token is last. Formally, global-only transformers correspond to LTL[P], which has no "right before" operator (Prop. 2.4).

**Smallest fix.** Make one head **1-local**: it has exactly one visible key, so its weight is 1 and it copies the previous token. That adds the Y operator.

**Does it make global heads unnecessary? No.** A 1-local-only model can recognize "ends in a" but not "starts with a" (the first token is out of its window); global heads can. P and Y are *incomparable*, so you want **both**: the hybrid recognizes "contains `ab`", which needs "somewhere earlier" (P) *and* "the token before that was `a`" (Y), and neither pure model can.

**Follow-up to push further.** With RoPE, would you expect the 1-local head's advantage to grow or shrink, and what does the paper's WikiText result suggest?
</details>

## 11. Repository layout and how to run things

| Path | What it holds |
|---|---|
| [`src/`](src/) | `local_attention.py` (heavily commented PyTorch), `PSEUDOCODE.md`, `README.md` (concept → code map) |
| [`experiments/`](experiments/) | Formal-language reproduction: `run_experiment.py`, `languages.py`, `make_figures.py`, `results.json`, `run_log.txt` |
| [`docs/`](docs/) | The interactive explorer (`index.html`, rebuilt from `index.template.html` by `build.py`) |
| [`notebooks/`](notebooks/) | Guided activity notebook (`local_attention_guided.ipynb`; `build_notebook.py` regenerates it) |
| [`figures/`](figures/) | Result plots and explorer screenshots |
| [`script/`](script/) | The 15-minute two-person presentation script |
| [`paper/`](paper/) | Citation / BibTeX |

```bash
pip install -r requirements.txt
python src/local_attention.py                                   # print the three masks
python experiments/run_experiment.py --seeds 2 --steps 1500     # reproduce the experiment (~10 min on 5 CPU processes)
python experiments/make_figures.py                              # regenerate the figures
python docs/build.py                                            # rebuild the explorer with new results
```
To host the explorer: *Settings → Pages → Deploy from branch → `main` / `/docs`*.

## 12. References

**The paper**
1. Jiaoda Li and Ryan Cotterell. 2026. **Characterizing the Expressivity of Local Attention in Transformers.** *Proceedings of the 64th Annual Meeting of the ACL (Volume 1: Long Papers)*, pp. 37485–37507. [aclanthology.org/2026.acl-long.1739](https://aclanthology.org/2026.acl-long.1739/) · [arXiv:2605.00768](https://arxiv.org/abs/2605.00768). *Why:* the subject of this resource; read §2 for the logic and §4 for the transformer correspondence.

**From the paper's own reference list** (each checked to exist)
2. Jiaoda Li and Ryan Cotterell. 2025. **Characterizing the Expressivity of Fixed-Precision Transformer Language Models.** [arXiv:2505.23623](https://arxiv.org/abs/2505.23623) *Why:* the predecessor result (global-only = LTL[P]) that this paper extends; needed to see what "global attention can do" means.
3. Ashish Vaswani et al. 2017. **Attention Is All You Need.** [arXiv:1706.03762](https://arxiv.org/abs/1706.03762). *Why:* the base architecture; our code follows its attention and post-LayerNorm blocks.
4. Minh-Thang Luong, Hieu Pham, Christopher D. Manning. 2015. **Effective Approaches to Attention-based Neural Machine Translation.** [arXiv:1508.04025](https://arxiv.org/abs/1508.04025). *Why:* early "local attention", motivating the puzzle that local helps quality.
5. Rewon Child, Scott Gray, Alec Radford, Ilya Sutskever. 2019. **Generating Long Sequences with Sparse Transformers.** [arXiv:1904.10509](https://arxiv.org/abs/1904.10509). *Why:* introduced factorized sparse attention patterns (including local ones) for efficiency.
6. Iz Beltagy, Matthew E. Peters, Arman Cohan. 2020. **Longformer: The Long-Document Transformer.** [arXiv:2004.05150](https://arxiv.org/abs/2004.05150). *Why:* a widely used sliding-window attention design, the practical face of "local attention".
7. Manzil Zaheer et al. 2020. **Big Bird: Transformers for Longer Sequences.** [arXiv:2007.14062](https://arxiv.org/abs/2007.14062). *Why:* combines local, global, and random attention, a close cousin of the hybrid idea.

**Beyond the paper, to learn more**
8. Catherine Olsson et al. 2022. **In-context Learning and Induction Heads.** [transformer-circuits.pub](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html). *Why:* shows trained models learning previous-token heads, a plausible real-world counterpart of the Y operator (our §8 point 7).
9. Jay Alammar. **The Illustrated Transformer.** [jalammar.github.io/illustrated-transformer](https://jalammar.github.io/illustrated-transformer/). *Why:* the clearest visual walk-through of attention if the mask picture feels unfamiliar.
10. Jay Alammar and Maarten Grootendorst. 2024. ***Hands-On Large Language Models.*** O'Reilly Media. [O'Reilly](https://www.oreilly.com/library/view/hands-on-large/9781098150952/). *Why:* illustrated chapters on attention and the transformer block (ch. 1 and 3) and tokenization (ch. 2); good grounding before reading the paper.
11. Lewis Tunstall, Leandro von Werra, Thomas Wolf. 2022. ***Natural Language Processing with Transformers, Revised Edition.*** O'Reilly Media. [O'Reilly](https://www.oreilly.com/library/view/natural-language-processing-with-transformers/9781098136789/). *Why:* hands-on Hugging Face treatment of transformer internals used in our course notebooks.

**Course materials this resource builds on** (DS 6340): the *Transformer Explainer* ([poloclub.github.io/transformer-explainer](https://poloclub.github.io/transformer-explainer/)) and the course Hugging Face Space for tokenization and generation, which inspired the explorer's click-through style, and the class notebooks on exploring transformers, attention on the transformer architecture, and tokenizers, which inspired the guided notebook.

## 13. AI-assistance disclosure

We used Claude (Anthropic) to help read the paper, write the code, build the explorer and notebook, and draft this write-up. We reviewed the technical content against the paper and can explain the pieces: the masks, why a 1-local head copies the previous token, the P/Y logic, and how to read the experiment. Where something is our interpretation rather than the paper's (for example, §8 point 7 and the dilution demo), it is labeled as such.
