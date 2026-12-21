"""LaTeX table bodies for the new RunPod runs of the IST revision (seeds, temperature, other small models,
fresh tasks, extra baselines). Reads paper/stats_runs.json and paper/stats_rev.json and writes
paper/ist/tables/runs_*.tex plus paper/ist/tables/runs_numbers.json (numbers quoted in the text).
A table whose runs are missing is written with a note row, so the paper always compiles.
Run: python scripts/make_ist_tables_runs.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/ist/tables"
OUT.mkdir(parents=True, exist_ok=True)
RUN = json.loads((ROOT / "paper/stats_runs.json").read_text())
REV = json.loads((ROOT / "paper/stats_rev.json").read_text())
STRONG = ["Haiku 5.5", "GPT-6.1 Sol", "Opus 5.5"]
NEW = ["Llama-3.2-3B", "Llama-3.1-8B", "Gemma-3-12B", "Qwen3-30B-A3B"]
NUM: dict = {}


def pct(x, nd=1):
    return "--" if x is None else f"{100 * x:.{nd}f}"


def f3(x):
    return "--" if x is None else f"{x:.3f}"


def ci(a, scale=100, nd=1):
    return "--" if not a else f"[{scale * a[0]:.{nd}f}, {scale * a[1]:.{nd}f}]"


def write(name, text):
    (OUT / name).write_text(text)
    print("wrote", name)


def missing(ncol, what):
    return f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{{what} not yet available}}}} \\\\\n"


# ---- other small models -------------------------------------------------------------------------------
rows = ""
for m in NEW + ["Qwen3-8B", "Phi-4"]:
    if m in RUN["new_models"]:
        x = RUN["new_models"][m]
        g, c, e = x["gate"], x["compare"], x["equal_cost"]
        sv, pt, st = c["self_verdict"]["auroc"], c["ptrue"]["auroc"], c["stated"]["auroc"]
        lam = x["error_kinds"]["lambda_T"]
        d = e["transformed_minus_repeats_ci"]
        NUM[m] = {"acc": g["acc_alone"], "kept": g["kept"], "wrong_kept": g["wrong_kept"], "auroc": g["auroc"],
                  "cascade_opus": g["cascade"]["Opus 5.5"], "lambda_T": lam, "tr_minus_rep_ci": d,
                  "sv": sv, "two_rep_wk": e["two_repeats"]["wrong_kept"], "two_tr_wk": e["two_transformed"]["wrong_kept"]}
    elif "_main_" + m in RUN["new_models"]:
        x = RUN["new_models"]["_main_" + m]
        g = x["gate"]
        a = REV[m]["auroc"]
        sv, pt, st = a["self_verdict"][0], a["ptrue"][0], a["stated"][0]
        lam = x["error_kinds"]["lambda_T"]
        d = None
    else:
        continue
    # pooled over the model's three runs where they exist: mean of the per-run gate metrics and selectivity;
    # the one-call confidences and the last column need calls made on the first run only
    sd = RUN["seeds"].get(m)
    if m in NEW and sd and len(sd["runs"]) >= 3:
        rr = list(sd["runs"].values())
        mean = lambda k: sum(r[k] for r in rr) / len(rr)
        g = {"acc_alone": mean("acc_alone"), "kept": mean("kept"), "kept_acc": mean("kept_acc"),
             "wrong_kept": mean("wrong_kept"), "auroc": mean("auroc"),
             "cascade": {"Opus 5.5": sum(r["cascade"]["Opus 5.5"] for r in rr) / len(rr)}}
        lam = mean("lambda_T")
        NUM.setdefault("pooled", {})[m] = {"kept": g["kept"], "wrong_kept": g["wrong_kept"], "auroc": g["auroc"],
                                           "kept_acc": g["kept_acc"], "acc": g["acc_alone"],
                                           "cascade_opus": g["cascade"]["Opus 5.5"], "lambda_T": lam}
    tag = "$^\\dagger$" if m in ("Qwen3-8B", "Phi-4") else ""
    rows += (f"{m}{tag} & {pct(g['acc_alone'])} & {pct(g['kept'])} & "
             f"{pct(g['kept_acc'])} & {pct(g['wrong_kept'])} & {f3(g['auroc'])} & {f3(sv)} & {f3(pt)} & {f3(st)} & "
             f"{lam:.2f} & {f3(g['cascade']['Opus 5.5'])} & {ci(d)} \\\\\n")
if not any(m in RUN["new_models"] for m in NEW):
    rows = missing(12, "Runs of the other small models") + rows
write("runs_models.tex", rows)

# ---- extra baselines (cost-matched confidence, neutral rewording, CoT/PoT) ----------------------------------
EXTRA = [("self_verdict_x4", "Self-verdict, mean of 4", 5), ("stated_x5", "Stated confidence, mean of 5", 5),
         ("ptrue_per_answer", "P(True), mean over our 5 answers", 10),
         ("stated_per_answer", "Stated confidence, mean over our 5 answers", 10),
         ("ptrue_per_answer_x_agreement", "Agreement, ties broken by P(True)", 10),
         ("neutral_only", "Two neutral rewordings", 3),
         ("cargo_neutral", "Two repeats + two neutral rewordings", 5),
         ("two_repeats", "Two repeats", 3), ("two_transformed", "Two transformed", 3),
         ("ours", "Agreement gate (ours)", 5)]
rows = ""
have = [m for m in ("Qwen3-8B", "Phi-4") if m in RUN["extra_baselines"]]
for key, name, calls in EXTRA:
    cells = []
    for m in ("Qwen3-8B", "Phi-4"):
        if m not in have:
            cells += ["--"] * 3
            continue
        g = RUN["extra_baselines"][m][key]
        o = g["Opus 5.5"]
        cells += [f"{f3(g['auroc'])}", pct(o["wrong_kept"]), ci(o.get("ours_minus_ci"))]
    rows += f"{name} & {calls} & " + " & ".join(cells) + " \\\\\n"
write("runs_extra.tex", rows)

rows = ""
for m in ("Qwen3-8B", "Phi-4"):
    if m not in have:
        rows += f"{m} & " + " & ".join(["--"] * 7) + " \\\\\n"
        continue
    y = RUN["extra_baselines"][m]["yue_subset"]
    NUM.setdefault("yue", {})[m] = y
    NUM.setdefault("selectivity", {})[m] = RUN["extra_baselines"][m]["selectivity"]
    cell = lambda k: f"{f3(y[k]['auroc'])} & {pct(y[k]['Opus 5.5']['wrong_kept'])}"
    rows += (f"{m} & {pct(y['alt_accuracy'])} & {cell('yue_cot_pot')} & {cell('yue_plus_repeats')} & "
             f"{cell('ours')} \\\\\n")
write("runs_yue.tex", rows)

# ---- seeds -------------------------------------------------------------------------------------------------
rows = ""
for m in ("Qwen3-8B", "Phi-4", *[x for x in NEW if x in RUN["seeds"]]):
    s = RUN["seeds"].get(m)
    if not s:
        rows += f"{m} & \\multicolumn{{6}}{{l}}{{\\emph{{repeat runs not yet available}}}} \\\\\n"
        continue
    a = s["across_runs"]
    ms = lambda v: f"{100 * v['mean']:.1f} $\\pm$ {100 * v['sd']:.1f}"
    m3 = lambda v: f"{v['mean']:.3f} $\\pm$ {v['sd']:.3f}"
    rows += (f"{m} ({len(s['runs'])} runs) & {ms(a['acc_alone'])} & {ms(a['kept'])} & {ms(a['wrong_kept'])} & "
             f"{m3(a['auroc'])} & {m3(a['cascade']['Haiku 5.5'])} & {m3(a['cascade']['Opus 5.5'])} \\\\\n")
    NUM.setdefault("seeds", {})[m] = a
write("runs_seeds.tex", rows)

# ---- temperature ---------------------------------------------------------------------------------------------
rows = ""
for m, res in RUN["temperature"].items():
    for t in sorted(res, key=lambda k: float(k.split()[0])):
        x = res[t]
        g, e, q = x["gate"], x["error_kinds"], x["equal_cost"]
        rows += (f"{m} & {t} & {pct(g['acc_alone'])} & {pct(g['kept'])} & {pct(g['wrong_kept'])} & "
                 f"{pct(e['P(R|E)'])} & {e['lambda_T']:.2f} & "
                 f"{pct(q['two_repeats']['wrong_kept'])} & {pct(q['two_transformed']['wrong_kept'])} & "
                 f"{ci(q['transformed_minus_repeats_ci'])} \\\\\n")
    NUM.setdefault("temperature", {})[m] = {t: {"lambda_T": res[t]["error_kinds"]["lambda_T"],
                                                "P(R|E)": res[t]["error_kinds"]["P(R|E)"],
                                                "d": res[t]["equal_cost"]["transformed_minus_repeats_ci"]}
                                            for t in res}
if not rows:
    rows = missing(10, "Temperature runs")
write("runs_temperature.tex", rows)

# ---- fresh tasks ----------------------------------------------------------------------------------------------
LABEL = {"qwen_fresh": "Qwen3-8B", "phi_fresh": "Phi-4",
         "llama3b": "Llama-3.2-3B", "llama8b": "Llama-3.1-8B", "gemma12b": "Gemma-3-12B",
         "qwen30b": "Qwen3-30B-A3B", "qwen_seed2": "Qwen3-8B", "phi_seed2": "Phi-4", "phi_seed3": "Phi-4"}
rows = ""
seen = set()
for nm, x in RUN["fresh"].items():
    if nm.startswith("_"):
        continue
    lab = LABEL.get(nm)
    if lab is None or lab in seen:  # temperature runs are left out: their sampling differs
        continue
    seen.add(lab)
    g = x["gate"]
    if g["n"] < 200:  # a run cut off by its time limit
        lab = f"{lab} ({g['n']} tasks)"
    rows += (f"{lab} & fresh & {pct(g['acc_alone'])} & {pct(g['kept'])} & {pct(g['kept_acc'])} & "
             f"{pct(g['wrong_kept'])} & {f3(g['auroc'])} \\\\\n")
    NUM.setdefault("fresh", {})[lab] = g
for m in ("Qwen3-8B", "Phi-4"):
    g = RUN["fresh"]["_naturalplan_" + m]["gate"]
    rows += (f"{m} & NATURAL PLAN & {pct(g['acc_alone'])} & {pct(g['kept'])} & {pct(g['kept_acc'])} & "
             f"{pct(g['wrong_kept'])} & {f3(g['auroc'])} \\\\\n")
write("runs_fresh.tex", rows)

NUM["latency"] = RUN.get("latency", {})
(OUT / "runs_numbers.json").write_text(json.dumps(NUM, indent=1))
print("wrote runs_numbers.json")
