# Our reproduction experiment

This folder is our small, laptop-scale version of the paper's formal-language experiment (paper section 5). It checks one claim:

> Global-only transformers can learn only the "P" rules, local-only transformers only the "Y" rules, and hybrids can learn both.

## What the experiment does, in plain steps

1. **Pick a rule**, for example "the string ends in `a`" or "the string contains `ab`". (Each rule is a "language": a yes/no rule over strings of the letters a, b, c.)
2. **Build a small transformer** with one of three attention types: global-only (4 global heads), local-only (4 heads that read just the previous token or the previous k tokens), or hybrid (2 local heads + 2 global heads).
3. **Train it on short strings** (length 1 to 40) to say "in the language" or "not in the language." Half the training strings are in the language and half are not.
4. **Test it on much longer strings** (length 50 to 500) that it has never seen. A model that learned the real rule keeps scoring about 100%. A model that cannot represent the rule drops to about 50%, which is a coin flip.
5. **Save the accuracies** to `results.json`, then draw the figures.

The model has **no positional encoding**, which is the setting where the paper's theory applies exactly.

## Files

| File | What it does |
|---|---|
| `languages.py` | The five rules: an exact checker for each, and a sampler that makes in-language and out-of-language strings |
| `run_experiment.py` | Trains every model and records accuracy at each test length |
| `make_figures.py` | Draws the heatmap and the accuracy-versus-length curves from `results.json` |
| `results.json` | The raw numbers (per seed, per test length) |
| `run_log.txt` | The console output from our run |

## How to run it

```bash
pip install -r requirements.txt
python experiments/run_experiment.py --seeds 2 --steps 1500     # about 10 minutes if you run the languages in parallel
python experiments/make_figures.py
```

## How ours differs from the paper's

| | Paper | Ours |
|---|---|---|
| Model | 5 layers, width 64, 8 heads | 2 layers, width 64, 4 heads |
| Training | 1,000,000 steps, batch 128 | 1,500 steps, batch 64 |
| Runs per setting | 5 seeds × 3 learning rates | 2 seeds, one learning rate |
| Positional encodings | none, sinusoidal, RoPE | none only |
| Rules | 8 | 5 |

So our numbers are a quick sanity check, not a replication of the paper's tables.

## What we found

![heatmap](../figures/heatmap_longest_perfect_length.png)

*Each cell is the longest test length at which the best of our 2 seeds stayed at or above 99.5% accuracy at every tested length. 500 is the maximum. A dash means it failed already at length 50.*

![curves](../figures/accuracy_vs_length.png)

| Rule (what it needs) | global | 1-local | hybrid |
|---|---|---|---|
| Ends in `a` (Y: "right before") | fails (~57%) | works | works |
| Starts with `a` (P: "somewhere earlier") | works | fails | works |
| An `a` somewhere before a `b` (P) | works | fails | works |
| Contains `ab` (P and Y) | fails | fails | works |
| `(ab)*` (P and Y) | fails | fails | works in one of two seeds |

**In words:** the pattern matches the theory. Global attention handles the rules that need "something happened earlier." One-token local attention handles the rule that needs "the previous token was `a`." Only the hybrid handles the rules that need both. The window-of-4 models are mostly worse than window 1, as the paper also found.

**Limits to keep in mind.** Two seeds and short training mean a single failure is not a proof. "Fails" here means "did not reach perfect accuracy on long strings within our budget." The reason it *cannot* work comes from the paper's theorems, not from our runs. Our sampling of test strings is also our own, which may explain why our global model does better than the paper's on "contains `ab`" (94% vs 57%); see the main README for the side-by-side comparison.
