# Reproduction experiment (laptop scale)

A small, CPU-only reproduction of the paper's formal-language experiment (§5).

* **Setup:** 2-layer post-LN transformer, d=64, 4 heads, **no positional encoding**.
  Train on strings of length 1-40 over {a,b,c}; test on lengths 50-500.
  Variants: `global` (4 global heads), `local k` (4 k-local heads), `hybrid k` (2 k-local + 2 global).
* **Scale vs. the paper:** 2 seeds × 1,500 steps per cell (paper: 5 seeds × 3 learning rates, more steps).
  "Perfect" = ≥ 99.5% accuracy at every tested length up to that point, best seed.
* **Run it:** `pip install -r requirements.txt && python experiments/run_experiment.py --seeds 2 --steps 1500`
  then `python experiments/make_figures.py`. Raw numbers: `results.json`, console log: `run_log.txt`.

![heatmap](../figures/heatmap_longest_perfect_length.png)
![curves](../figures/accuracy_vs_length.png)

## What we found

| Language (fragment) | global | 1-local | hybrid k=1 |
|---|---|---|---|
| Σ\*a, "ends in a" (LTL[Y]) | ✗ (~50-60%) | ✓ | ✓ |
| aΣ\*, "starts with a" (LTL[P]) | ✓ | ✗ | ✓ |
| Σ\*aΣ\*bΣ\*, "a before some b" (LTL[P]) | ✓ | ✗ | ✓ |
| Σ\*abΣ\*, "contains ab" (LTL[P,Y]) | ✗ | ✗ | ✓ |
| (ab)\* (LTL[P,Y]) | ✗ | ✗ | ✓ |

Exactly the pattern the theory predicts: global solves only the LTL[P] rows, 1-local only the LTL[Y] row, and the
hybrid solves all five. **Caveats:** only 2 seeds, small models, short training. The k=4 columns in `results.json`
show the paper's other finding (larger windows are worse here), but with few seeds it is suggestive, not conclusive.
A failure for a model means "did not reach perfect length generalization in our budget", not a proof of impossibility.
