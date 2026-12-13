"""Result figures in the viz house style, from paper/stats.json.  python scripts/paper_figs_viz.py"""
import json
from pathlib import Path
import viz

ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / "paper/stats.json").read_text())
OUT = ROOT / "paper/figs_viz"
OUT.mkdir(exist_ok=True)
viz.set_defaults(size="paper")
pct = lambda v: round(100 * v, 1)
STRONG = ["Haiku 5.5", "GPT-6.1 Sol", "Opus 5.5"]

# 1. accuracy against the share of tasks escalated, one panel per small model
figs = []
for small, s in S.items():
    series, colors = {}, {}
    for t in STRONG:
        c = s["cascade"][t]
        series[t] = [(pct(x), pct(y)) for x, y in c["curve"]]
    for i, t in enumerate(STRONG):
        c = s["cascade"][t]
        name = "Random escalation" + "\u200b" * i  # one legend entry per line, same visible name
        series[name] = [(0, pct(s["base_acc"])), (100, pct(c["strong_alone"]))]
        colors[name] = "gray"
    figs.append(viz.line(series, colors=colors, markers=True, end_labels=False, xunit="%", unit="%", zero=False,
                         domain=(60, 100), ticks=[60, 70, 80, 90, 100], xticks=[0, 25, 50, 75, 100], decimals=0,
                         xlabel="Tasks sent to the strong model", ylabel="Accuracy", title=f"{small} as the small model"))
import warnings
warnings.simplefilter("ignore")
for ext in ("pdf", "png"):
    viz.panels(figs, cols=2, legend=list(zip(STRONG, viz.SERIES)) + [("Random escalation", "gray")]).save(str(OUT / f"cascade_curve.{ext}"))

# 2. how well each signal separates right from wrong answers (AUROC with 95% intervals)
names = {"self_verdict": "Self-verdict", "repeats": "Repeats only", "transformed": "Transformed only", "combined": "Repeats + transformed (ours)"}
data = {lab: [S[m]["auroc"][k][0] for m in S] for k, lab in names.items()}
ci = {lab: [tuple(S[m]["auroc"][k][1:]) for m in S] for k, lab in names.items()}
f = viz.dotplot(data, series=list(S), ci=ci, ref=0.5, ref_label="Chance", unit="", decimals=2,
                xlabel="AUROC for detecting wrong answers of the small model")
f.save(str(OUT / "auroc.pdf")); f.save(str(OUT / "auroc.png"))

# 4. wrong answers that pass each gate
err = {"Self-verdict": [58.4, 54.4], "Repeats only": [39.6, 24.2], "Transformed only": [29.8, 20.8], "Repeats + transformed (ours)": [23.1, 14.3]}
f = viz.bars(err, series=list(S), ylabel="Wrong answers kept by the gate")
f.save(str(OUT / "errors_kept.pdf")); f.save(str(OUT / "errors_kept.png"))
print("ok")
