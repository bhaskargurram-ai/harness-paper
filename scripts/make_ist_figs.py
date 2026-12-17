"""Figures for the IST revision. python scripts/make_ist_figs.py  (writes paper/ist/figs/)"""
import json
import shutil
import warnings
from pathlib import Path

import viz

warnings.simplefilter("ignore")
ROOT = Path(__file__).resolve().parents[1]
REV = json.loads((ROOT / "paper/stats_rev.json").read_text())
TXT = json.loads((ROOT / "paper/stats_rev_text.json").read_text())
OUT = ROOT / "paper/ist/figs"
OUT.mkdir(parents=True, exist_ok=True)
viz.set_defaults(size="paper")
SM = ["Qwen3-8B", "Phi-4"]

# accuracy against escalation: the figure of the previous version, unchanged data
shutil.copy(ROOT / "paper/figs_viz/cascade_curve.pdf", OUT / "cascade_curve.pdf")

# AUROC of every signal that needs no labels, with 95% bootstrap intervals
names = {"stated": "Stated confidence", "ptrue": "P(True)", "self_verdict": "Self-verdict",
         "answer_exists": "Answer exists", "short_reasoning": "Short reasoning",
         "two_repeats": "Two repeats", "two_transformed": "Two transformed", "four_repeats": "Four repeats",
         "semantic_entropy_5rep": "Semantic entropy, 5 repeats",
         "semantic_entropy_ours": "Semantic entropy, our 5 answers", "ours": "Agreement gate (ours)"}
data = {lab: [REV[m]["auroc"][k][0] for m in SM] for k, lab in names.items()}
ci = {lab: [tuple(REV[m]["auroc"][k][1:]) for m in SM] for k, lab in names.items()}
f = viz.dotplot(data, series=SM, ci=ci, ref=0.5, ref_label="Chance", unit="", decimals=2, domain=(0.45, 0.9),
                xlabel="AUROC for separating right from wrong answers of the small model")
f.save(str(OUT / "auroc.pdf"))
f.save(str(OUT / "auroc.png"))

# where the small model's errors come from, by domain
DN = {"medicine": "Medicine", "science": "Science", "sql": "Database", "finance": "Finance",
      "planning": "Planning", "math": "Mathematics", "law": "Law"}
kinds = ["sampling", "presentation", "systematic"]
labels = ["Removed by repeats", "Removed only by transformations", "Kept by the gate"]
figs = []
for m in SM:
    e = REV[m]["error_kinds_by_domain"]
    rows = {f"{DN[d]} (n={e[d]['n']})": [round(100 * e[d][k], 1) for k in kinds] for d in DN if e[d]["n"] > 0}
    tot = REV[m]["error_kinds"]
    rows["All domains"] = [round(100 * tot[k], 1) for k in kinds]
    figs.append(viz.stacked(rows, series=labels, unit="%", decimals=0, title=f"Wrong answers of {m}"))
p = viz.panels(figs, cols=2, legend=list(zip(labels, viz.SERIES)))
p.save(str(OUT / "error_kinds.pdf"))
p.save(str(OUT / "error_kinds.png"))
print("ok")
