"""LaTeX table bodies for the IST revision, generated from the stored statistics so every number is traceable.

Reads paper/stats_rev.json, paper/stats_rev_text.json and (when present) paper/stats_runs.json; writes
paper/ist/tables/*.tex. Run: python scripts/make_ist_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/ist/tables"
OUT.mkdir(parents=True, exist_ok=True)
REV = json.loads((ROOT / "paper/stats_rev.json").read_text())
TXT = json.loads((ROOT / "paper/stats_rev_text.json").read_text())
SM = ["Qwen3-8B", "Phi-4"]
STRONG = ["Haiku 5.5", "GPT-6.1 Sol", "Opus 5.5"]
DOM = ["medicine", "science", "sql", "finance", "planning", "math", "law"]
DNAME = {"medicine": "Medicine", "science": "Science", "sql": "Database", "finance": "Finance",
         "planning": "Planning", "math": "Mathematics", "law": "Law"}
GATES = [("stated", "Stated confidence", 2), ("ptrue", "P(True)", 2), ("self_verdict", "Self-verdict", 2),
         ("answer_exists", "Answer exists", 1), ("short_reasoning", "Short reasoning", 1),
         ("task_length", "Task length", 1), ("text_router", "Text router (trained)", 1),
         ("router_cheap", "Feature router (trained)", 1),
         ("two_repeats", "Two repeats", 3), ("two_transformed", "Two transformed", 3),
         ("four_repeats", "Four repeats", 5), ("semantic_entropy_5rep", "Semantic entropy, 5 repeats", 5),
         ("semantic_entropy_ours", "Semantic entropy, our 5 answers", 5),
         ("router_all_signals", "All-signal router (trained)", 8), ("ours", "Agreement gate (ours)", 5)]


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}\\%"


def f3(x):
    return f"{x:.3f}"


def ci(a, scale=100, nd=1):
    return f"[{scale * a[0]:.{nd}f}, {scale * a[1]:.{nd}f}]"


def gate_cell(m, strong, key):
    """(auroc, cascade, wrong_kept, ours-minus CI) for one gate, small model and strong model."""
    q, t = REV[m], TXT[m]
    if key in ("task_length", "text_router"):
        g = t[key]
        return g["auroc"], g[strong][0], g[strong][1], None
    if key.startswith("router_"):
        g = q["learned"][key]
        return g["auroc"], g[strong]["cascade"], g[strong]["wrong_kept"], None
    g = q["matrix"][strong][key]
    return q["auroc"][key][0], g["cascade"], g["wrong_kept"], g.get("ours_minus_ci")


def write(name, text):
    (OUT / name).write_text(text)
    print("wrote", name)


def gates_table(strong, extra_rows=""):
    lines = []
    for key, label, calls in GATES:
        cells = []
        for m in SM:
            a, c, w, _ = gate_cell(m, strong, key)
            bold = key == "ours"
            fmt = (lambda s: f"\\textbf{{{s}}}") if bold else (lambda s: s)
            cells += [fmt(f"{a:.2f}"), fmt(pct(w)), fmt(f3(c))]
        lines.append(f"{label} & {calls} & " + " & ".join(cells) + r" \\")
        if key in ("router_cheap", "semantic_entropy_ours"):
            lines.append(r"\addlinespace")
    return "\n".join(lines) + extra_rows


write("gates_opus.tex", gates_table("Opus 5.5"))
write("gates_haiku.tex", gates_table("Haiku 5.5"))
write("gates_gpt.tex", gates_table("GPT-6.1 Sol"))

# ours minus each gate, paired CI of cascade accuracy at matched escalation, every strong model (points)
rows = []
for key, label, _ in GATES:
    if key in ("ours", "task_length", "text_router") or key.startswith("router_"):
        continue
    cells = []
    for m in SM:
        for s in STRONG:
            c = REV[m]["matrix"][s][key].get("ours_minus_ci")
            cells.append(ci(c) if c else "--")
    rows.append(f"{label} & " + " & ".join(cells) + r" \\")
write("ours_minus.tex", "\n".join(rows))

# per-domain cascade vs strong with intervals (exploratory), every strong model
rows = []
for s in STRONG:
    for i, d in enumerate(DOM + ["macro"]):
        cells = []
        for m in SM:
            p = REV[m]["per_domain"][s][d]
            if d == "macro":
                cells += [f3(p["strong"]), f3(p["cascade"]), ci(p["diff_ci"])]
            else:
                cells += [f3(p["strong"]), f"{p['cascade']:.3f} {ci(p['cascade_ci'], 1, 3)}", ci(p["diff_ci"])]
        lab = (s if i == 0 else "")
        name = "Macro average" if d == "macro" else DNAME[d]
        if d == "macro":
            rows.append(r"\cmidrule(l){2-7}")
        # strong accuracy is the same for both small models; print it once
        rows.append(f"{lab} & {name} & {cells[0]} & {cells[1]} & {cells[2]} & {cells[4]} & {cells[5]} \\\\")
    rows.append(r"\midrule")
write("per_domain.tex", "\n".join(rows[:-1]))

# risk of kept answers by domain, Clopper-Pearson 95% upper bound
rows = []
for d in DOM + ["all"]:
    cells = []
    for m in SM:
        r = REV[m]["risk"].get(d)
        if not r or r["kept"] == 0:
            cells += ["0", "--", "--"]
            continue
        cells += [str(r["kept"]), f"{r['kept_errors']} ({pct(r['kept_error'])})", pct(r["cp95_upper"])]
    name = "All domains" if d == "all" else DNAME[d]
    if d == "all":
        rows.append(r"\midrule")
    rows.append(f"{name} & " + " & ".join(cells) + r" \\")
write("risk.tex", "\n".join(rows))

# equivalence-test audit
rows = []
for d in DOM:
    cells = []
    for m in SM:
        a = REV[m]["equivalence_audit"][d]
        cells += [str(a["pairs"]), pct(a["false_agree_rate"]), pct(a["false_disagree_rate"])]
    rows.append(f"{DNAME[d]} & " + " & ".join(cells) + r" \\")
write("audit.tex", "\n".join(rows))

# relation violation: share of correct base answers that an additional answer disagrees with, per arm
rows = []
for d in DOM:
    cells = []
    for m in SM:
        v = REV[m]["violation"][d]
        rep = [v[k]["disagree"] for k in ("sc1", "sc2", "sc3", "sc4")]
        cells += [str(v["n_right"]), f"{100 * min(rep):.0f}--{100 * max(rep):.0f}",
                  f"{100 * v['mr1']['disagree']:.0f}", f"{100 * v['mr2']['disagree']:.0f}"]
    rows.append(f"{DNAME[d]} & " + " & ".join(cells) + r" \\")
write("violation.tex", "\n".join(rows))

# thresholds by domain (Opus 5.5)
rows = []
for d in DOM + ["all"]:
    for m in SM:
        t = REV[m]["thresholds"][d]
        cells = []
        for k in (">=3of5", ">=4of5", ">=5of5"):
            x = t[k]
            cells.append(f"{100 * x['kept']:.0f} / {100 * x['wrong_kept']:.0f} / {x['cascade_opus']:.3f}")
        name = ("All domains" if d == "all" else DNAME[d]) if m == SM[0] else ""
        rows.append(f"{name} & {m} & " + " & ".join(cells) + f" & {t['strong']:.3f} \\\\")
    if d == "law":
        rows.append(r"\midrule")
write("thresholds.tex", "\n".join(rows))

# error dependence
rows = []
lab = {"P(R)": r"$\Pr[R]$, both repeats agree", "P(T|R)": r"$\Pr[T \mid R]$, both transformed agree",
       "P(R'|R)": r"$\Pr[R' \mid R]$, two more repeats agree"}
for k in ("P(R)", "P(T|R)", "P(R'|R)"):
    cells = []
    for m in SM:
        dep = REV[m]["dependence"]
        cells += [f"{dep['wrong'][k]:.3f}", f"{dep['right'][k]:.3f}"]
    rows.append(f"{lab[k]} & " + " & ".join(cells) + r" \\")
sel = []
for m in SM:
    dep = REV[m]["dependence"]
    lt = (1 - dep["wrong"]["P(T|R)"]) / (1 - dep["right"]["P(T|R)"])
    lr = (1 - dep["wrong"]["P(R'|R)"]) / (1 - dep["right"]["P(R'|R)"])
    sel.append((lt, lr))
rows.append(r"\midrule")
rows.append(r"Selectivity $\lambda_T$ of two transformed answers & \multicolumn{2}{c}{" + f"{sel[0][0]:.2f}" +
            r"} & \multicolumn{2}{c}{" + f"{sel[1][0]:.2f}" + r"} \\")
rows.append(r"Selectivity $\lambda_{R'}$ of two more repeats & \multicolumn{2}{c}{" + f"{sel[0][1]:.2f}" +
            r"} & \multicolumn{2}{c}{" + f"{sel[1][1]:.2f}" + r"} \\")
rows.append(r"\midrule")
for k, name in (("sampling", "Sampling errors (repeats disagree)"),
                ("presentation", "Presentation errors (only transformed disagree)"),
                ("systematic", "Systematic errors (all five agree)"),
                ("extra_repeats_would_remove", "Errors two more repeats would remove")):
    rows.append(f"{name} & \\multicolumn{{2}}{{c}}{{{pct(REV[SM[0]]['error_kinds'][k])}}} & "
                f"\\multicolumn{{2}}{{c}}{{{pct(REV[SM[1]]['error_kinds'][k])}}} \\\\")
write("dependence.tex", "\n".join(rows))
json.dump({m: {"lambda_T": s[0], "lambda_R": s[1]} for m, s in zip(SM, sel)},
          open(OUT / "selectivity.json", "w"), indent=1)
