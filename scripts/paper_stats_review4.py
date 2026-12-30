"""Referee round on the rewritten article (RQ3). Reanalysis of stored outputs only; no model calls.

  A  Does the decision rule discriminate? Cases in which the candidate pair should lose to two further repeats:
     neutral rewordings used as the candidate pair, the code domain, and every domain of every configuration
     (rank correlation between the selectivity difference and the observed difference in wrong answers kept).
  B  Matched temperature: both main models at 0.6, and Qwen3-8B at 1.0 on the tasks that have four repeats.
  C  Error kinds with four repeats: errors that survive all four repeats and are removed only by the transformed
     pair, against the mirror count for the further repeats.
Writes paper/stats_review4.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats_common import DOMAINS, ROOT, frac  # noqa: E402

RUNS = ROOT / "data/runs"
R, T, RP, NX = ["sc1", "sc2"], ["mr1", "mr2"], ["sc3", "sc4"], ["nx1", "nx2"]
CONFIGS = {"Qwen3-8B (T=0.6)": "data/more_qwen3_8b", "Phi-4 (T=1.0)": "data/more_phi4",
           "Phi-4 (T=0.6)": "data/runs/phi_t06_more", "Phi-4 (T=0.3)": "data/runs/phi_t03_more",
           "Llama-3.2-3B": "data/runs/llama3b_more", "Llama-3.1-8B": "data/runs/llama8b_more",
           "Gemma-3-12B": "data/runs/gemma12b_more", "Qwen3-30B-A3B": "data/runs/qwen30b_more",
           "Qwen3-8B (T=1.0, partial)": "data/runs/qwen_t10_more"}


def read(folder, domains=DOMAINS):
    rows = []
    for d in domains:
        f = ROOT / folder / f"{d}.jsonl"
        if f.exists():
            rows += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return [r for r in rows if not str(r["id"]).startswith("fresh_")]


def key(r):
    return (r["domain"], str(r["id"]))


def vecs(rows, cand=T, cand_rows=None):
    """Boolean vectors: wrong base, first two repeats agree, candidate pair agrees, further repeats agree."""
    E = np.array([r["correct"]["base"] < .5 for r in rows])
    Rv = np.array([frac(r, R) == 1 for r in rows])
    src = cand_rows or rows
    Xv = np.array([frac(r, cand) == 1 for r in src])
    Pv = np.array([frac(r, RP) == 1 for r in rows])
    return E, Rv, Xv, Pv


def lam(E, Rv, X):
    qE = (X & E & Rv).sum() / max(1, (E & Rv).sum())
    qC = (X & ~E & Rv).sum() / max(1, (~E & Rv).sum())
    return float((1 - qE) / (1 - qC)) if qC < 1 else float("nan")


def keep_weights(s, m):
    order = np.argsort(s, kind="stable")
    vals, counts = np.unique(s[order], return_counts=True)
    cum = np.cumsum(counts)
    w = np.ones(len(s))
    j = np.searchsorted(cum, m - 1e-9)
    if j >= len(vals):
        return np.zeros(len(s))
    below = cum[j] - counts[j]
    w[order[:below]] = 0.0
    w[order[below:cum[j]]] = 1.0 - (m - below) / counts[j]
    return w


def observed(E, sX, sP):
    """Wrong answers kept (share of wrong base answers) by base+R+candidate minus base+R+R', at the candidate
    gate's escalation share, ranking by the number of agreeing answers. Negative favours the candidate."""
    tgt = float(np.mean(sX < 1))
    n = len(E)
    wX, wP = keep_weights(sX, tgt * n), keep_weights(sP, tgt * n)
    return float((wX[E].sum() - wP[E].sum()) / max(1, E.sum()))


def scores(rows, cand=T, cand_rows=None):
    if cand_rows is None:
        return np.array([frac(r, R + cand) for r in rows]), np.array([frac(r, R + RP) for r in rows])
    a = np.array([frac(r, R) for r in rows])
    x = np.array([frac(r, cand) for r in cand_rows])
    return (a + x) / 2, np.array([frac(r, R + RP) for r in rows])


def analyse(rows, cand=T, cand_rows=None, B=2000, seed=5):
    E, Rv, Xv, Pv = vecs(rows, cand, cand_rows)
    sX, sP = scores(rows, cand, cand_rows)
    dom = np.array([r["domain"] for r in rows])
    groups = [np.where(dom == d)[0] for d in np.unique(dom)]
    g = np.random.default_rng(seed)
    dl, dw = [], []
    for _ in range(B):
        i = np.concatenate([gi[g.integers(0, len(gi), len(gi))] for gi in groups])
        dl.append(lam(E[i], Rv[i], Xv[i]) - lam(E[i], Rv[i], Pv[i]))
        dw.append(observed(E[i], sX[i], sP[i]))
    dl = np.array(dl)[np.isfinite(dl)]
    pc = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
    return {"n": len(rows), "wrong": int(E.sum()), "lambda_cand": round(lam(E, Rv, Xv), 3),
            "lambda_repeats": round(lam(E, Rv, Pv), 3), "dlambda_ci95": pc(dl),
            "wrong_kept_diff_points": round(100 * observed(E, sX, sP), 2),
            "wrong_kept_diff_ci95_points": [round(100 * x, 2) for x in pc(np.array(dw))]}


out = {}
cfg = {c: read(f) for c, f in CONFIGS.items()}
# Rows that lack an arm (for example the weekday shift on a Friday task) are kept, as in the earlier scripts:
# agreement is the share of the arms that exist. Only the partial run is cut to the tasks with four repeats.
cfg = {c: ([r for r in rows if all(a in r["cluster"] for a in RP)] if "partial" in c else rows) for c, rows in cfg.items()}

# ---------------------------------------------------------------- A1: neutral rewordings as the candidate pair
A = {}
for name, more, rev in (("Qwen3-8B (T=0.6)", "data/more_qwen3_8b", "data/runs/qwen_rev"),
                        ("Phi-4 (T=1.0)", "data/more_phi4", "data/runs/phi_rev")):
    rv = {key(r): r for r in read(rev)}
    rows = [r for r in cfg[name] if key(r) in rv and all(a in rv[key(r)]["cluster"] for a in NX)]
    A[name] = analyse(rows, NX, [rv[key(r)] for r in rows])
out["A1_neutral_rewordings_vs_repeats"] = A

# ---------------------------------------------------------------- A2: code domain
A2 = {}
for name, f in (("Qwen3-8B", "data/runs/code_qwen"), ("Phi-4", "data/runs/code_phi")):
    rows = [r for r in read(f, ["code"]) if all(a in r["cluster"] for a in R + T + RP)]
    if rows:
        A2[name] = analyse(rows)
out["A2_code"] = A2

# ---------------------------------------------------------------- A3: every domain of every configuration
cells = []
for c, rows in cfg.items():
    if "partial" in c:
        continue
    for d in DOMAINS:
        rs = [r for r in rows if r["domain"] == d]
        E, Rv, Xv, Pv = vecs(rs)
        if (E & Rv).sum() < 10:
            continue
        sX, sP = scores(rs)
        lt, lr = lam(E, Rv, Xv), lam(E, Rv, Pv)
        if not (np.isfinite(lt) and np.isfinite(lr)):
            continue
        cells.append({"config": c, "domain": d, "n": len(rs), "errors_after_two_repeats": int((E & Rv).sum()),
                      "dlambda": round(lt - lr, 3), "wrong_kept_diff_points": round(100 * observed(E, sX, sP), 2)})
x = np.array([c["dlambda"] for c in cells])
y = np.array([c["wrong_kept_diff_points"] for c in cells])
rho, p = spearmanr(x, y)
rep = y > 0
tr = y < 0
out["A3_domain_cells"] = {
    "cells": cells, "n_cells": len(cells), "repeats_won": int(rep.sum()), "transformations_won": int(tr.sum()),
    "ties": int((y == 0).sum()), "spearman_dlambda_vs_diff": round(float(rho), 3), "spearman_p": float(p),
    "rule_correct_when_repeats_won": int(((x < 0) & rep).sum()), "rule_correct_when_transformations_won": int(((x > 0) & tr).sum()),
    "rule_accuracy": round(float((((x > 0) & tr) | ((x < 0) & rep)).sum() / max(1, (rep | tr).sum())), 3)}
# Out of sample: the selectivities come from one random half of a cell and the winner from the other half, so the
# prediction and the outcome share no task.
g = np.random.default_rng(3)
hit = {"rep": [0, 0], "tr": [0, 0]}
xs, ys = [], []
for c, rows in cfg.items():
    if "partial" in c:
        continue
    for d in DOMAINS:
        rs = [r for r in rows if r["domain"] == d]
        E, Rv, Xv, Pv = vecs(rs)
        if (E & Rv).sum() < 10:
            continue
        sX, sP = scores(rs)
        for _ in range(200):
            perm = g.permutation(len(rs))
            a, b = perm[: len(rs) // 2], perm[len(rs) // 2:]
            dl = lam(E[a], Rv[a], Xv[a]) - lam(E[a], Rv[a], Pv[a])
            ob = observed(E[b], sX[b], sP[b])
            if not np.isfinite(dl) or dl == 0 or ob == 0:
                continue
            xs.append(dl)
            ys.append(ob)
            k = "rep" if ob > 0 else "tr"
            hit[k][0] += (dl < 0) == (ob > 0)
            hit[k][1] += 1
rho2, _ = spearmanr(xs, ys)
out["A3_domain_cells"]["split_half"] = {
    "splits_per_cell": 200, "spearman": round(float(rho2), 3),
    "accuracy_when_repeats_won": round(hit["rep"][0] / max(1, hit["rep"][1]), 3), "n_repeats_won": hit["rep"][1],
    "accuracy_when_transformations_won": round(hit["tr"][0] / max(1, hit["tr"][1]), 3), "n_transformations_won": hit["tr"][1],
    "accuracy": round((hit["rep"][0] + hit["tr"][0]) / max(1, hit["rep"][1] + hit["tr"][1]), 3)}

# ---------------------------------------------------------------- B: matched temperature
out["B_configs"] = {c: analyse(rows) for c, rows in cfg.items()}

# ---------------------------------------------------------------- C: error kinds with four repeats
C = {}
for c, rows in cfg.items():
    E, Rv, Tv, Pv = vecs(rows)
    n = int(E.sum())
    s = E & Rv
    C[c] = {"wrong": n,
            "removed_by_first_two_repeats": int((E & ~Rv).sum()),
            "survive_two_repeats": int(s.sum()),
            "old_presentation_errors": int((s & ~Tv).sum()),
            "of_those_also_removed_by_further_repeats": int((s & ~Tv & ~Pv).sum()),
            "removed_only_by_transformations": int((s & ~Tv & Pv).sum()),
            "removed_only_by_further_repeats": int((s & Tv & ~Pv).sum()),
            "survive_everything": int((s & Tv & Pv).sum())}
    for k in ("removed_only_by_transformations", "removed_only_by_further_repeats", "old_presentation_errors",
              "survive_everything", "removed_by_first_two_repeats"):
        C[c][k + "_pct"] = round(100 * C[c][k] / max(1, n), 1)
    # paired comparison among errors that survive two repeats: T removes it and R' does not, against the reverse
    b, cc = C[c]["removed_only_by_transformations"], C[c]["removed_only_by_further_repeats"]
    from scipy.stats import binomtest
    C[c]["mcnemar_p"] = float(binomtest(b, b + cc, .5).pvalue) if b + cc else 1.0
out["C_error_kinds_four_repeats"] = C
# by domain for the two main models
Cd = {}
for c in ("Qwen3-8B (T=0.6)", "Phi-4 (T=1.0)", "Phi-4 (T=0.6)"):
    Cd[c] = {}
    for d in DOMAINS:
        rs = [r for r in cfg[c] if r["domain"] == d]
        E, Rv, Tv, Pv = vecs(rs)
        s = E & Rv
        Cd[c][d] = {"wrong": int(E.sum()), "only_T": int((s & ~Tv & Pv).sum()), "only_R": int((s & Tv & ~Pv).sum())}
out["C_by_domain"] = Cd

(ROOT / "paper/stats_review4.json").write_text(json.dumps(out, indent=1))
for k in ("A1_neutral_rewordings_vs_repeats", "A2_code", "B_configs", "C_error_kinds_four_repeats", "C_by_domain"):
    print(k)
    for c, v in out[k].items():
        print("  ", c, v)
a3 = {k: v for k, v in out["A3_domain_cells"].items() if k != "cells"}
print("A3", a3)
