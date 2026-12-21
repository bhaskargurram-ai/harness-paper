"""Restatement validity probe: summary statistics.

  python scripts/restatement_probe_stats.py   -> paper/stats_probe.json, paper/ist/tables/probe.tex

Reads the judgements of scripts/restatement_probe.py (Claude Opus 5.5 as judge). Every relation violation
(base answer correct, restated answer disagrees) was judged; the other restatements were sampled at random within
model x domain, and each sampled row carries its inverse sampling weight. Shares for all restatements are
weighted; intervals are percentile bootstrap intervals that resample within each stratum.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/review_runs/rv-probe/review_runs/restatement_probe/judgements.jsonl"
POP = json.loads((ROOT / "data/review_runs/rv-probe/review_runs/restatement_probe/population.json").read_text())
rows = [json.loads(line) for line in SRC.read_text().splitlines() if line.strip()]
MODELS, DOMAINS = ["Qwen3-8B", "Phi-4"], ["math", "sql"]
B = 2000


def strata(sel):
    """Per stratum (model, domain, stratum): validity indicators and the population size."""
    out = {}
    for r in sel:
        if r.get("valid") is None:
            continue
        out.setdefault((r["model"], r["domain"], r["stratum"]), []).append(1.0 if r["valid"] else 0.0)
    return {k: (np.array(v), POP[f"{k[0]}|{k[1]}|{k[2]}"]) for k, v in out.items()}


def weighted_valid(st, rng=None):
    num = den = 0.0
    for (_, _, _), (v, n) in st.items():
        x = v if rng is None else v[rng.integers(0, len(v), len(v))]
        num += n * x.mean()
        den += n
    return num / den


def ci(st, seed=3):
    g = np.random.default_rng(seed)
    bs = [weighted_valid(st, g) for _ in range(B)]
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


res = {"n_judged": sum(r.get("valid") is not None for r in rows), "n_rows": len(rows),
       "n_unparsed": sum(r.get("valid") is None for r in rows),
       "judge_tokens": {"in": sum(r.get("in_tokens", 0) for r in rows), "out": sum(r.get("out_tokens", 0) for r in rows)},
       "cells": {}}
for m in MODELS + ["All"]:
    for d in DOMAINS + ["All"]:
        sel = [r for r in rows if (m == "All" or r["model"] == m) and (d == "All" or r["domain"] == d)]
        st = strata(sel)
        viol = [r for r in sel if r["stratum"] == "violation" and r.get("valid") is not None]
        oth = [r for r in sel if r["stratum"] == "other" and r.get("valid") is not None]
        pop = sum(n for (_, _, _), (_, n) in st.items())
        nviol = sum(POP[f"{mm}|{dd}|violation"] for mm in MODELS for dd in DOMAINS
                    if (m == "All" or mm == m) and (d == "All" or dd == d))
        cell = {"population": pop, "violations": nviol, "judged": len(viol) + len(oth),
                "valid_all": round(weighted_valid(st), 4), "valid_all_ci95": ci(st),
                "invalid_among_violations": int(sum(not r["valid"] for r in viol)),
                "share_violations_invalid": round(float(np.mean([not r["valid"] for r in viol])), 4) if viol else None}
        st_o = {k: v for k, v in st.items() if k[2] == "other"}
        cell["valid_other"] = round(weighted_valid(st_o), 4) if st_o else None
        res["cells"][f"{m}|{d}"] = cell
# by arm in mathematics (mr1 = restatement 1, mr2 = restatement 2)
for arm in ["mr1", "mr2"]:
    sel = [r for r in rows if r["domain"] == "math" and r["arm"] == arm and r.get("valid") is not None]
    res[f"math_{arm}_raw_valid"] = round(float(np.mean([r["valid"] for r in sel])), 4) if sel else None
# examples of problems among invalid violations
res["examples"] = [{"model": r["model"], "domain": r["domain"], "id": r["id"], "problem": r.get("problem", "")[:300]}
                   for r in rows if r["stratum"] == "violation" and r.get("valid") is False][:12]
(ROOT / "paper/stats_probe.json").write_text(json.dumps(res, indent=1))

pc = lambda x: "--" if x is None else f"{100 * x:.1f}"  # noqa: E731
lines = []
for m in MODELS + ["All"]:
    for d in DOMAINS + ["All"]:
        c = res["cells"][f"{m}|{d}"]
        dn = {"math": "Mathematics", "sql": "Database querying", "All": "Both"}[d]
        lo, hi = c["valid_all_ci95"]
        lines.append(f"{m if d == DOMAINS[0] else ''} & {dn} & {c['population']} & {c['judged']} & "
                     f"{pc(c['valid_all'])} [{pc(lo)}, {pc(hi)}] & {c['violations']} & "
                     f"{c['invalid_among_violations']} ({pc(c['share_violations_invalid'])})" + r" \\")
    if m != "All":
        lines.append(r"\midrule")
tex = r"""\begin{table}[t]
\caption{Independent check of the restatements by Claude Opus~5.5. Restatements: all restatements of the two
models (mathematics: two per task; database querying: one); Judged: every relation violation (base answer correct,
restated answer disagreeing) plus a random sample of the others. Valid: weighted share of all restatements judged to
keep the task, with a bootstrap 95\% interval. Violations: restatements that caused a relation violation; Invalid:
those judged not to keep the task (share of violations).}
\label{tab:probe}
\scriptsize
\begin{tabular}{@{}llrrlrr@{}}
\toprule
Small model & Domain & Restatements & Judged & Valid (\%) & Violations & Invalid (\%) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
(ROOT / "paper/ist/tables/probe.tex").write_text(tex)
print(json.dumps({k: v for k, v in res.items() if k != "examples"}, indent=1))
