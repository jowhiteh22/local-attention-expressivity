"""Rebuild docs/index.html: inlines experiments/results.json into index.template.html (so the page works offline / from file://)."""
import json, os
here = os.path.dirname(os.path.abspath(__file__))
t = open(os.path.join(here, "index.template.html"), encoding="utf-8").read()
r = json.load(open(os.path.join(here, "..", "experiments", "results.json"), encoding="utf-8"))
for v in r.values():
    for run in v["runs"]:
        run["train_acc"] = round(run["train_acc"], 3)
        run["test_acc"] = {k: round(x, 3) for k, x in run["test_acc"].items()}
open(os.path.join(here, "index.html"), "w", encoding="utf-8").write(t.replace("/*__RESULTS__*/{}", json.dumps(r, ensure_ascii=False, separators=(",", ":"))))
print("built docs/index.html")
