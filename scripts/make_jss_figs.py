"""Figure 3 of the rewritten article: what happens to each configuration's wrong base answers.
python scripts/make_jss_figs.py   (reads paper/stats_review4.json, writes paper/jss/figs/error_kinds.pdf)"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
C = json.loads((ROOT / "paper/stats_review4.json").read_text())["C_error_kinds_four_repeats"]
ORDER = ["Qwen3-8B (T=0.6)", "Qwen3-8B (T=1.0)", "Phi-4 (T=0.3)", "Phi-4 (T=0.6)", "Phi-4 (T=1.0)", "Llama-3.2-3B", "Llama-3.1-8B",
         "Gemma-3-12B", "Qwen3-30B-A3B"]
SEG = [("removed_by_first_two_repeats", "Removed by the first two repeats", "#b9b4aa"),
       ("of_those_also_removed_by_further_repeats", "Removed by either pair", "#8c8a84"),
       ("removed_only_by_transformations", "Removed only by the transformed pair", "#2f6f9f"),
       ("removed_only_by_further_repeats", "Removed only by two further repeats", "#c9603f"),
       ("survive_everything", "Agree in all seven answers", "#3b3b3b")]
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False})
fig, ax = plt.subplots(figsize=(7.2, 3.6))
ys = range(len(ORDER))[::-1]
for y, c in zip(ys, ORDER):
    left = 0.0
    n = C[c]["wrong"]
    for k, _, col in SEG:
        w = 100 * C[c][k] / n
        ax.barh(y, w, left=left, color=col, edgecolor="white", linewidth=0.8, height=0.72)
        if w >= 4.5:
            ax.text(left + w / 2, y, f"{w:.0f}%", ha="center", va="center", fontsize=7.5,
                    color="white" if col not in ("#b9b4aa",) else "#222222")
        left += w
ax.set_yticks(list(ys))
ax.set_yticklabels([f"{c.replace('(T=', '(temp. ')} (n={C[c]['wrong']})" for c in ORDER])
ax.set_xlim(0, 100)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("Share of the small model's wrong base answers")
ax.tick_params(axis="y", length=0)
h = [plt.Rectangle((0, 0), 1, 1, color=col) for _, _, col in SEG]
ax.legend(h, [lab for _, lab, _ in SEG], ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.36, 1.0),
          fontsize=8, handlelength=1.2, columnspacing=1.5)
fig.tight_layout()
fig.savefig(ROOT / "paper/jss/figs/error_kinds.pdf")
fig.savefig("/tmp/work/error_kinds_new.png", dpi=110)
print("ok")
