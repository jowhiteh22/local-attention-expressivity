"""Turn results.json into figures/ (heatmap + accuracy-vs-length curves)."""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "figures")
res = json.load(open(os.path.join(HERE, "results.json")))
langs = list(dict.fromkeys(k.split("|")[0] for k in res)); models = list(dict.fromkeys(k.split("|")[1] for k in res))
lens = sorted(int(n) for n in next(iter(res.values()))["runs"][0]["test_acc"])

def acc(lang, m, n):  # mean test accuracy across seeds
    return float(np.mean([r["test_acc"][str(n)] for r in res[f"{lang}|{m}"]["runs"]]))
def best_len(lang, m):  # longest tested length with >= 99.5% accuracy for the best seed
    best = 0
    for r in res[f"{lang}|{m}"]["runs"]:
        ok = 0
        for n in lens:
            if r["test_acc"][str(n)] >= 0.995: ok = n
            else: break
        best = max(best, ok)
    return best

# heatmap of "longest perfect length"
H = np.array([[best_len(l, m) for m in models] for l in langs])
fig, ax = plt.subplots(figsize=(8.5, 4.2))
im = ax.imshow(H, cmap="viridis", vmin=0, vmax=max(lens), aspect="auto")
ax.set_xticks(range(len(models))); ax.set_xticklabels(models, rotation=20)
ax.set_yticks(range(len(langs))); ax.set_yticklabels([f"{l}  [{res[f'{l}|{models[0]}']['fragment']}]" for l in langs], fontsize=8)
for i in range(len(langs)):
    for j in range(len(models)):
        ax.text(j, i, "–" if H[i, j] == 0 else H[i, j], ha="center", va="center", color="w" if H[i, j] < 300 else "k", fontsize=9)
plt.colorbar(im, label="longest perfect length (best seed; trained on ≤ 40)")
ax.set_title("Length generalization, no positional encoding")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "heatmap_longest_perfect_length.png"), dpi=160); plt.close()

# accuracy vs length curves
fig, axs = plt.subplots(1, len(langs), figsize=(3.2 * len(langs), 3), sharey=True)
colors = {"global": "#d95f02", "local k=1": "#1b9e77", "hybrid k=1": "#7570b3", "local k=4": "#66a61e", "hybrid k=4": "#e6ab02"}
for ax, l in zip(np.atleast_1d(axs), langs):
    for m in models:
        ax.plot(lens, [acc(l, m, n) for n in lens], marker="o", ms=3, label=m, color=colors.get(m))
    ax.set_title(l.split("(")[0].strip() + "\n" + res[f"{l}|{models[0]}"]["fragment"], fontsize=9); ax.set_xlabel("test length"); ax.set_ylim(0.4, 1.02)
np.atleast_1d(axs)[0].set_ylabel("accuracy"); np.atleast_1d(axs)[-1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "accuracy_vs_length.png"), dpi=160); plt.close()
print(H)
