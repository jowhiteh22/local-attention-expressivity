# Local Attention Expressivity: Why Looking at the Previous Token Makes Transformers Stronger

> A standalone learning resource for **"Characterizing the Expressivity of Local Attention in Transformers"**
> (Jiaoda Li & Ryan Cotterell, ACL 2026).
>
> DS 6340-02 Gen AI Models in Theory & Practice (Fall 2026), Vanderbilt University
> Presenters: Jordan Whitehouse and Jacqueline Huang

**▶ Interactive explorer:** _link added after GitHub Pages is enabled_
**▶ Guided notebook:** [`notebooks/local_attention_guided.ipynb`](notebooks/) _(coming in Step 3)_
**▶ Video presentation:** _link added after recording_

---

## How to read this repository

Read the sections in order. Each builds on the previous one.

1. Problem and contribution _(Step 4)_
2. Background: attention masks and linear temporal logic _(Step 4)_
3. How it works: global, local, and hybrid attention _(Step 2/4)_
4. Pseudocode and documented code _(Step 2)_
5. Results: the paper's evidence and our reproduction _(Step 2/4)_
6. Critique, tradeoffs, and open questions _(Step 4)_
7. Discussion question _(Step 5)_
8. References _(Step 4)_

## Repository layout

| Path | What it holds |
|---|---|
| `src/` | `local_attention.py` (documented PyTorch masks, attention, recognizer) and `PSEUDOCODE.md` |
| `experiments/` | Small CPU experiment reproducing the paper's formal-language results (see its README) |
| `docs/` | The interactive explorer (served by GitHub Pages) |
| `notebooks/` | Guided activity notebook (runs in Colab) |
| `figures/` | Diagrams and result plots used in this README |
| `script/` | The 15-minute presentation script |
| `paper/` | Citation and notes on the paper |
