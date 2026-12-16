"""Reproduce the paper's formal-language experiment (Section 5) at laptop scale.

What this script does, in plain words:
  1. For each language and each attention type (global / local / hybrid), build a small transformer.
  2. Train it to say "in the language" / "not in the language" on SHORT strings (length 1-40).
  3. Test it on much LONGER strings (50-500) it has never seen. Only a model that learned the real
     rule gets these right; a model that memorized a length-specific trick falls to ~50% (a coin flip).
  4. Save accuracies to results.json. make_figures.py turns that file into the plots.


Train on strings of length <= 40, test on lengths 41..500 (length generalization),
for global-only, 1-local-only, and hybrid (half 1-local + half global) transformers, no positional encoding.

    python experiments/run_experiment.py --seeds 3 --steps 3000 --out experiments/results.json
"""
import argparse, json, os, random, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import languages as L
from local_attention import Recognizer, make_head_types

TRAIN_LENS = list(range(1, 41))
TEST_LENS = [50, 75, 100, 150, 200, 300, 400, 500]
MODELS = {"global": ("global", 1), "local k=1": ("local", 1), "hybrid k=1": ("hybrid", 1),
          "local k=4": ("local", 4), "hybrid k=4": ("hybrid", 4)}


def to_tensor(xs, ys):
    return torch.tensor(xs), torch.tensor(ys)


def make_batch(lang, lens, size, rng):
    # one length per batch so no padding is needed
    n = rng.choice(lens)
    xs, ys = L.batch(lang, [n], size, rng)
    return to_tensor(xs, ys)


@torch.no_grad()
def evaluate(model, lang, rng, per_len=200):
    model.eval(); acc = {}
    for n in TEST_LENS:
        x, y = to_tensor(*L.batch(lang, [n], per_len, rng))
        acc[n] = (model(x).argmax(-1) == y).float().mean().item()
    model.train()
    return acc


def train_one(lang, kind, k, seed, steps, bs=64, lr=1e-3):
    torch.manual_seed(seed); rng = random.Random(seed)
    model = Recognizer(L.VOCAB, make_head_types(kind, k))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    for step in range(steps):
        x, y = make_batch(lang, TRAIN_LENS, bs, rng)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    # in-distribution accuracy + length generalization
    train_acc = evaluate_train(model, lang, rng)
    return train_acc, evaluate(model, lang, random.Random(10_000 + seed))


@torch.no_grad()
def evaluate_train(model, lang, rng):
    model.eval()
    rs = []
    for n in (20, 30, 40):
        x, y = to_tensor(*L.batch(lang, [n], 200, rng))
        rs.append((model(x).argmax(-1) == y).float().mean().item())
    model.train(); return sum(rs) / len(rs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    ap.add_argument("--langs", nargs="*", default=list(L.LANGS))
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    results = {}
    if os.path.exists(a.out):
        results = json.load(open(a.out))
    for lang in a.langs:
        for name in a.models:
            key = f"{lang}|{name}"
            if key in results: continue
            kind, k = MODELS[name]; runs = []; t0 = time.time()
            for s in range(a.seeds):
                tr, te = train_one(lang, kind, k, s, a.steps)
                runs.append({"train_acc": tr, "test_acc": te})
            results[key] = {"fragment": L.LANGS[lang][2], "runs": runs}
            best = max(r["test_acc"][500] for r in runs)
            print(f"{lang:28s} {name:11s} train={sum(r['train_acc'] for r in runs)/len(runs):.2f} "
                  f"best@500={best:.2f} ({time.time()-t0:.0f}s)", flush=True)
            json.dump(results, open(a.out, "w"), indent=1)
