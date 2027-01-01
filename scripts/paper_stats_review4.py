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
           "Qwen3-8B (T=1.0)": "data/runs/qwen_t10_more"}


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

# ---------------------------------------------------------------- D: repeats five to eight
REP8 = {"Qwen3-8B (T=0.6)": "data/runs/qwen_rep8", "Phi-4 (T=1.0)": "data/runs/phi_rep8"}
MORE = ["sc5", "sc6", "sc7", "sc8"]
D = {}
for c, f in REP8.items():
    rows = [r for r in read(f) if all(a in r["cluster"] for a in MORE)]
    if len(rows) < 1200:
        continue
    E = np.array([r["correct"]["base"] < .5 for r in rows])
    ag = lambda arms: np.array([frac(r, arms) == 1 for r in rows])
    R2v, R4v, R8v, Tv = ag(R), ag(R + RP), ag(R + RP + MORE), ag(T)
    R6v = ag(R + RP + MORE[:2])
    pres = E & R4v & ~Tv           # presentation errors: survive four repeats, removed by the transformed pair
    d = {"n": len(rows), "wrong": int(E.sum()),
         "errors_surviving_repeats": {k: int((E & v).sum()) for k, v in (("2", R2v), ("4", R4v), ("6", R6v), ("8", R8v))},
         "presentation_errors": int(pres.sum()),
         "presentation_errors_surviving_eight_repeats": int((pres & R8v).sum()),
         "errors_surviving_eight_repeats_removed_by_T": int((E & R8v & ~Tv).sum()),
         "errors_surviving_two_repeats_and_T_removed_by_six_more_repeats": int((E & R2v & Tv & ~R8v).sum())}
    # wrong answers kept at the five-answer gate's escalation share: 2 repeats + 2 transformed, 4 repeats, 8 repeats
    corr = np.array([r["correct"]["base"] for r in rows], float)
    sG = np.array([frac(r, R + T) for r in rows])
    tgt = float(np.mean(sG < 1))
    for nm, arms in (("gate_2R_2T", R + T), ("four_repeats", R + RP), ("eight_repeats", R + RP + MORE),
                     ("six_repeats_2T", R + RP + MORE[:2] + T)):
        sc = np.array([frac(r, arms) for r in rows])
        w = keep_weights(sc, tgt * len(rows))
        d["wrong_kept_pct_" + nm] = round(100 * float(w[E].sum() / E.sum()), 1)
    # eight repeats against the gate: bootstrap interval of the difference in wrong answers kept
    s8 = np.array([frac(r, R + RP + MORE) for r in rows])
    dom = np.array([r["domain"] for r in rows])
    groups = [np.where(dom == x)[0] for x in np.unique(dom)]
    g = np.random.default_rng(9)
    dd = []
    for _ in range(2000):
        i = np.concatenate([gi[g.integers(0, len(gi), len(gi))] for gi in groups])
        dd.append(100 * observed(E[i], sG[i], s8[i]))
    d["gate_minus_eight_repeats_points"] = round(100 * observed(E, sG, s8), 2)
    d["gate_minus_eight_repeats_ci95"] = [round(float(np.percentile(dd, 2.5)), 1), round(float(np.percentile(dd, 97.5)), 1)]
    D[c] = d
out["D_eight_repeats"] = D

# ---------------------------------------------------------------- E: is the gain larger at lower temperature?
def temperature_contrast(a, b, B=4000, seed=11):
    """Paired bootstrap over tasks (within domain) of the difference between two temperatures of one model in
    the matched-escalation difference (transformed pair minus two further repeats, points)."""
    def prep(c):
        rows = cfg[c]
        sX, sP = scores(rows)
        return {key(r): i for i, r in enumerate(rows)}, np.array([r["correct"]["base"] < .5 for r in rows]), sX, sP, rows
    ia, Ea, Xa, Pa, rows_a = prep(a)
    ib, Eb, Xb, Pb, _ = prep(b)
    ks = [k for k in ia if k in ib]
    A, Bi = np.array([ia[k] for k in ks]), np.array([ib[k] for k in ks])
    dom = np.array([rows_a[i]["domain"] for i in A])
    f = lambda i: 100 * (observed(Ea[A[i]], Xa[A[i]], Pa[A[i]]) - observed(Eb[Bi[i]], Xb[Bi[i]], Pb[Bi[i]]))
    groups = [np.where(dom == d)[0] for d in np.unique(dom)]
    g = np.random.default_rng(seed)
    bs = np.array([f(np.concatenate([gi[g.integers(0, len(gi), len(gi))] for gi in groups])) for _ in range(B)])
    return {"n": len(ks), "difference_points": round(float(f(np.arange(len(ks)))), 2),
            "ci95": [round(float(np.percentile(bs, 2.5)), 1), round(float(np.percentile(bs, 97.5)), 1)],
            "p_two_sided": round(float(2 * min((bs >= 0).mean(), (bs <= 0).mean())), 3)}


out["E_temperature_contrasts"] = {f"{a} minus {b}": temperature_contrast(a, b) for a, b in (
    ("Phi-4 (T=0.3)", "Phi-4 (T=1.0)"), ("Phi-4 (T=0.6)", "Phi-4 (T=1.0)"), ("Phi-4 (T=0.3)", "Phi-4 (T=0.6)"),
    ("Qwen3-8B (T=0.6)", "Qwen3-8B (T=1.0)"))}
print("E", json.dumps(out["E_temperature_contrasts"], indent=1))

# ---------------------------------------------------------------- F: three runs per setting of the two main models
RUNS3 = {"Qwen3-8B (T=0.6)": (0, 0.6, ["data/more_qwen3_8b", "data/runs/qwen_seed2_more", "data/runs/qwen_seed3_more"]),
         "Qwen3-8B (T=1.0)": (0, 1.0, ["data/runs/qwen_t10_more", "data/runs/qwen_t10_seed2_more", "data/runs/qwen_t10_seed3_more"]),
         "Phi-4 (T=0.3)": (1, 0.3, ["data/runs/phi_t03_more", "data/runs/phi_t03_seed2_more", "data/runs/phi_t03_seed3_more"]),
         "Phi-4 (T=0.6)": (1, 0.6, ["data/runs/phi_t06_more", "data/runs/phi_t06_seed2_more", "data/runs/phi_t06_seed3_more"]),
         "Phi-4 (T=1.0)": (1, 1.0, ["data/more_phi4", "data/runs/phi_seed2_more", "data/runs/phi_seed3_more"])}


def _aligned(folders):
    """Per run: (E, sX, sP) in one common task order, plus the domains."""
    runs = [{key(r): r for r in read(f)} for f in folders]
    ks = sorted(set.intersection(*[set(d) for d in runs]))
    packs = []
    for d in runs:
        rows = [d[k] for k in ks]
        sX, sP = scores(rows)
        E = np.array([r["correct"]["base"] < .5 for r in rows])
        only_T = int(sum(r["correct"]["base"] < .5 and frac(r, R + RP) == 1 and frac(r, T) < 1 for r in rows))
        only_R = int(sum(r["correct"]["base"] < .5 and frac(r, R + T) == 1 and frac(r, RP) < 1 for r in rows))
        packs.append((E, sX, sP, only_T, only_R))
    return ks, np.array([k[0] for k in ks]), packs


F, run_level, ALN = {}, [], {}
if all(len(read(f)) >= 1200 for _, _, fs in RUNS3.values() for f in fs):
    for c, (is_phi, temp, folders) in RUNS3.items():
        ks, dom, packs = _aligned(folders)
        ALN[c] = (ks, dom, packs)
        per = [100 * observed(E, sX, sP) for E, sX, sP, _, _ in packs]
        groups = [np.where(dom == d)[0] for d in np.unique(dom)]
        g = np.random.default_rng(21)
        bs = []
        for _ in range(2000):
            i = np.concatenate([gi[g.integers(0, len(gi), len(gi))] for gi in groups])
            bs.append(np.mean([100 * observed(E[i], sX[i], sP[i]) for E, sX, sP, _, _ in packs]))
        F[c] = {"n": len(ks), "per_run_points": [round(x, 2) for x in per], "mean": round(float(np.mean(per)), 2),
                "sd_between_runs": round(float(np.std(per, ddof=1)), 2),
                "ci95_mean_over_tasks": [round(float(np.percentile(bs, 2.5)), 1), round(float(np.percentile(bs, 97.5)), 1)],
                "runs_favouring_T": int(sum(x < 0 for x in per)),
                "only_T_per_run": [p[3] for p in packs], "only_Rprime_per_run": [p[4] for p in packs]}
        run_level += [(is_phi, temp, x) for x in per]
    # regression of the run-level difference on temperature, with model as a factor (15 runs)
    from scipy import stats as _st
    Xm = np.array([[1, m, t] for m, t, _ in run_level], float)
    y = np.array([d for _, _, d in run_level])
    beta, res, *_ = np.linalg.lstsq(Xm, y, rcond=None)
    dof = len(y) - 3
    cov = (float(res[0]) / dof) * np.linalg.inv(Xm.T @ Xm)
    se = float(np.sqrt(cov[2, 2]))
    tq = float(_st.t.ppf(.975, dof))
    F["regression_on_temperature"] = {"runs": len(y), "slope_points_per_unit_temperature": round(float(beta[2]), 2),
                                      "ci95": [round(float(beta[2] - tq * se), 2), round(float(beta[2] + tq * se), 2)],
                                      "p": round(float(2 * _st.t.sf(abs(beta[2] / se), dof)), 4),
                                      "model_effect_phi_minus_qwen": round(float(beta[1]), 2), "dof": dof}

    def contrast3(a, b, B=2000, seed=23):
        ka, da, pa = ALN[a]
        kb, _, pb = ALN[b]
        ia, ib = {k: i for i, k in enumerate(ka)}, {k: i for i, k in enumerate(kb)}
        ks = [k for k in ka if k in ib]
        A, Bi = np.array([ia[k] for k in ks]), np.array([ib[k] for k in ks])
        dom = da[A]
        f = lambda i: (np.mean([100 * observed(E[A[i]], sX[A[i]], sP[A[i]]) for E, sX, sP, _, _ in pa])
                       - np.mean([100 * observed(E[Bi[i]], sX[Bi[i]], sP[Bi[i]]) for E, sX, sP, _, _ in pb]))
        groups = [np.where(dom == d)[0] for d in np.unique(dom)]
        g = np.random.default_rng(seed)
        bs = np.array([f(np.concatenate([gi[g.integers(0, len(gi), len(gi))] for gi in groups])) for _ in range(B)])
        return {"difference_points": round(float(f(np.arange(len(ks)))), 2),
                "ci95": [round(float(np.percentile(bs, 2.5)), 1), round(float(np.percentile(bs, 97.5)), 1)],
                "p_two_sided": round(float(2 * min((bs >= 0).mean(), (bs <= 0).mean())), 3)}

    F["contrasts_three_run_means"] = {f"{a} minus {b}": contrast3(a, b) for a, b in (
        ("Phi-4 (T=0.3)", "Phi-4 (T=1.0)"), ("Phi-4 (T=0.6)", "Phi-4 (T=1.0)"), ("Phi-4 (T=0.3)", "Phi-4 (T=0.6)"),
        ("Qwen3-8B (T=0.6)", "Qwen3-8B (T=1.0)"))}
out["F_three_runs"] = F
print("F", json.dumps(F, indent=1))

# ---------------------------------------------------------------- G: agreement gates over three runs; Holm; slope
def _wk(E, s, tgt):
    """Wrong answers kept (percent of wrong base answers) when the tgt share with the lowest score is escalated."""
    w = keep_weights(s, tgt * len(E))
    return 100 * float(w[E].sum() / max(1, E.sum()))


G = {}
if ALN:
    for c in ("Qwen3-8B (T=0.6)", "Phi-4 (T=1.0)"):
        folders = RUNS3[c][2]
        per = {"kept_pct": [], "ours": [], "four_repeats": [], "two_repeats": [], "two_transformed": []}
        for f in folders:
            rows = read(f)
            E = np.array([r["correct"]["base"] < .5 for r in rows])
            s5 = np.array([frac(r, R + T) for r in rows])
            tgt = float(np.mean(s5 < 1))
            per["kept_pct"].append(100 * (1 - tgt))
            per["ours"].append(_wk(E, s5, tgt))
            per["four_repeats"].append(_wk(E, np.array([frac(r, R + RP) for r in rows]), tgt))
            per["two_repeats"].append(_wk(E, np.array([frac(r, R) for r in rows]), tgt))
            per["two_transformed"].append(_wk(E, np.array([frac(r, T) for r in rows]), tgt))
        G[c] = {k: {"per_run": [round(x, 1) for x in v], "mean": round(float(np.mean(v)), 1),
                    "sd": round(float(np.std(v, ddof=1)), 1)} for k, v in per.items()}

    # one bootstrap over tasks for everything that needs the joint distribution of the nine settings' differences
    g = np.random.default_rng(31)
    ks0, dom0, _ = ALN["Phi-4 (T=1.0)"]
    groups0 = [np.where(dom0 == d)[0] for d in np.unique(dom0)]
    pvals = {}
    for c in RUNS3:                                    # three-run means
        ks, dom, packs = ALN[c]
        groups = [np.where(dom == d)[0] for d in np.unique(dom)]
        bs = []
        for _ in range(4000):
            i = np.concatenate([gi[g.integers(0, len(gi), len(gi))] for gi in groups])
            bs.append(np.mean([observed(E[i], sX[i], sP[i]) for E, sX, sP, _, _ in packs]))
        bs = np.array(bs)
        pvals[c] = float(max(1 / 4000, 2 * min((bs >= 0).mean(), (bs <= 0).mean())))
    for c in ("Llama-3.2-3B", "Llama-3.1-8B", "Gemma-3-12B", "Qwen3-30B-A3B"):   # one run each
        rows = cfg[c]
        E = np.array([r["correct"]["base"] < .5 for r in rows])
        sX, sP = scores(rows)
        dom = np.array([r["domain"] for r in rows])
        groups = [np.where(dom == d)[0] for d in np.unique(dom)]
        bs = []
        for _ in range(4000):
            i = np.concatenate([gi[g.integers(0, len(gi), len(gi))] for gi in groups])
            bs.append(observed(E[i], sX[i], sP[i]))
        bs = np.array(bs)
        pvals[c] = float(max(1 / 4000, 2 * min((bs >= 0).mean(), (bs <= 0).mean())))
    order = sorted(pvals, key=pvals.get)
    holm, run_max = {}, 0.0
    for j, c in enumerate(order):
        run_max = max(run_max, min(1.0, (len(order) - j) * pvals[c]))
        holm[c] = round(run_max, 4)
    G["nine_settings_p"] = {c: {"p_bootstrap": round(pvals[c], 4), "p_holm": holm[c]} for c in order}
    G["nine_settings_significant_after_holm"] = int(sum(v <= 0.05 for v in holm.values()))

    # temperature slope with the tasks resampled jointly for all 15 runs (runs of one setting are not independent)
    common = sorted(set.intersection(*[set(ALN[c][0]) for c in RUNS3]))
    idx = {c: np.array([{k: i for i, k in enumerate(ALN[c][0])}[k] for k in common]) for c in RUNS3}
    domc = np.array([k[0] for k in common])
    groupsc = [np.where(domc == d)[0] for d in np.unique(domc)]
    Xd = np.array([[1, RUNS3[c][0], RUNS3[c][1]] for c in RUNS3], float)      # five setting means

    def slope(i):
        y = [np.mean([100 * observed(E[idx[c][i]], sX[idx[c][i]], sP[idx[c][i]]) for E, sX, sP, _, _ in ALN[c][2]])
             for c in RUNS3]
        return float(np.linalg.lstsq(Xd, np.array(y), rcond=None)[0][2])
    bs = np.array([slope(np.concatenate([gi[g.integers(0, len(gi), len(gi))] for gi in groupsc])) for _ in range(2000)])
    G["temperature_slope_task_bootstrap"] = {"slope": round(slope(np.arange(len(common))), 2),
                                             "ci95": [round(float(np.percentile(bs, 2.5)), 1), round(float(np.percentile(bs, 97.5)), 1)],
                                             "p_two_sided": round(float(max(1 / 2000, 2 * min((bs >= 0).mean(), (bs <= 0).mean()))), 4),
                                             "note": "five setting means regressed on temperature with a model factor; tasks resampled within domains"}
    for m, cs in (("Phi-4", [c for c in RUNS3 if c.startswith("Phi")]),):
        Xp = np.array([[1, RUNS3[c][1]] for c in cs], float)
        def slope_m(i, cs=cs, Xp=Xp):
            y = [np.mean([100 * observed(E[idx[c][i]], sX[idx[c][i]], sP[idx[c][i]]) for E, sX, sP, _, _ in ALN[c][2]]) for c in cs]
            return float(np.linalg.lstsq(Xp, np.array(y), rcond=None)[0][1])
        bs = np.array([slope_m(np.concatenate([gi[g.integers(0, len(gi), len(gi))] for gi in groupsc])) for _ in range(2000)])
        G["temperature_slope_" + m] = {"slope": round(slope_m(np.arange(len(common))), 2),
                                       "ci95": [round(float(np.percentile(bs, 2.5)), 1), round(float(np.percentile(bs, 97.5)), 1)]}
out["G_three_run_gates"] = G
print("G", json.dumps(G, indent=1))

# ---------------------------------------------------------------- H: three runs for the four added models
ADDED3 = {"Llama-3.2-3B": ["data/runs/llama3b_more", "data/runs/llama3b_seed2_more", "data/runs/llama3b_seed3_more"],
          "Llama-3.1-8B": ["data/runs/llama8b_more", "data/runs/llama8b_seed2_more", "data/runs/llama8b_seed3_more"],
          "Gemma-3-12B": ["data/runs/gemma12b_more", "data/runs/gemma12b_seed2_more", "data/runs/gemma12b_seed3_more"],
          "Qwen3-30B-A3B": ["data/runs/qwen30b_more", "data/runs/qwen30b_seed2_more", "data/runs/qwen30b_seed3_more"]}
H = {}
if ALN and all(len(read(f)) >= 1200 for fs in ADDED3.values() for f in fs):
    g = np.random.default_rng(41)
    pv = {c: G["nine_settings_p"][c]["p_bootstrap"] for c in RUNS3}
    for c, folders in ADDED3.items():
        ks, dom, packs = _aligned(folders)
        per = [100 * observed(E, sX, sP) for E, sX, sP, _, _ in packs]
        groups = [np.where(dom == d)[0] for d in np.unique(dom)]
        bs = []
        for _ in range(4000):
            i = np.concatenate([gi[g.integers(0, len(gi), len(gi))] for gi in groups])
            bs.append(np.mean([100 * observed(E[i], sX[i], sP[i]) for E, sX, sP, _, _ in packs]))
        bs = np.array(bs)
        pv[c] = float(max(1 / 4000, 2 * min((bs >= 0).mean(), (bs <= 0).mean())))
        H[c] = {"n": len(ks), "per_run_points": [round(x, 2) for x in per], "mean": round(float(np.mean(per)), 2),
                "sd_between_runs": round(float(np.std(per, ddof=1)), 2),
                "ci95_mean_over_tasks": [round(float(np.percentile(bs, 2.5)), 1), round(float(np.percentile(bs, 97.5)), 1)],
                "runs_favouring_T": int(sum(x < 0 for x in per)),
                "base_accuracy_per_run": [round(100 * float(1 - E.mean()), 1) for E, *_ in packs],
                "only_T_per_run": [p[3] for p in packs], "only_Rprime_per_run": [p[4] for p in packs]}
    order = sorted(pv, key=pv.get)
    holm, run_max = {}, 0.0
    for j, c in enumerate(order):
        run_max = max(run_max, min(1.0, (len(order) - j) * pv[c]))
        holm[c] = round(run_max, 4)
    H["nine_settings_three_run_p"] = {c: {"p_bootstrap": round(pv[c], 4), "p_holm": holm[c]} for c in order}
    H["significant_after_holm"] = int(sum(v <= 0.05 for v in holm.values()))
    allper = [x for c in RUNS3 for x in F[c]["per_run_points"]] + [x for c in ADDED3 for x in H[c]["per_run_points"]]
    H["runs_total"] = len(allper)
    H["runs_favouring_T_total"] = int(sum(x < 0 for x in allper))
out["H_added_models_three_runs"] = H
print("H", json.dumps(H, indent=1))

# ---------------------------------------------------------------- I: how alike the repeats are at each temperature
I = {}
if ALN:
    for c in RUNS3:
        allt, wrong = [], []
        for f in RUNS3[c][2]:
            rows = read(f)
            ok = np.array([frac(r, R + RP) == 1 for r in rows])
            E = np.array([r["correct"]["base"] < .5 for r in rows])
            allt.append(100 * float(ok.mean()))
            wrong.append(100 * float(ok[E].mean()))
        I[c] = {"all_four_repeats_agree_pct_of_tasks": round(float(np.mean(allt)), 1),
                "all_four_repeats_agree_pct_of_wrong_base": round(float(np.mean(wrong)), 1),
                "per_run_wrong_base": [round(x, 1) for x in wrong]}
out["I_repeat_agreement_by_temperature"] = I
print("I", json.dumps(I, indent=1))

# ---------------------------------------------------------------- J: do the later repeats behave like the first two? (hardware)
# rented: the whole run on the rented processor; spark: the whole run on DGX Spark;
# mixed: base, first two repeats and transformed answers rented, repeats three and four on DGX Spark
J = {}
if ALN and H:
    ALL3 = {c: v[2] for c, v in RUNS3.items()}
    ALL3.update(ADDED3)
    SPARK_WHOLE = ("Qwen3-8B (T=1.0)", "Phi-4 (T=0.3)", "Phi-4 (T=0.6)")
    groups = {"rented": [], "spark": [], "mixed": []}
    for c, folders in ALL3.items():
        J[c] = []
        for i, f in enumerate(folders):
            rows = read(f)
            E = np.array([r["correct"]["base"] < .5 for r in rows])
            a12 = np.array([frac(r, R) == 1 for r in rows])
            a34 = np.array([frac(r, RP) == 1 for r in rows])
            hw = "rented" if i == 0 else ("spark" if c in SPARK_WHOLE else "mixed")
            rec = {"run": i + 1, "hardware": hw,
                   "first_two_agree_pct": round(100 * float(a12.mean()), 1), "further_two_agree_pct": round(100 * float(a34.mean()), 1),
                   "first_two_agree_pct_wrong_base": round(100 * float(a12[E].mean()), 1),
                   "further_two_agree_pct_wrong_base": round(100 * float(a34[E].mean()), 1)}
            J[c].append(rec)
            groups[hw].append((rec["further_two_agree_pct"] - rec["first_two_agree_pct"],
                               rec["further_two_agree_pct_wrong_base"] - rec["first_two_agree_pct_wrong_base"]))
    J["further_minus_first_pair_by_hardware"] = {
        h: {"runs": len(v), "all_tasks_mean": round(float(np.mean([x for x, _ in v])), 2),
            "all_tasks_range": [round(min(x for x, _ in v), 1), round(max(x for x, _ in v), 1)],
            "wrong_base_mean": round(float(np.mean([y for _, y in v])), 2),
            "wrong_base_range": [round(min(y for _, y in v), 1), round(max(y for _, y in v), 1)]} for h, v in groups.items()}
    first = {c: (F[c] if c in F else H[c])["per_run_points"][0] for c in ALL3}
    J["first_runs_only_rented"] = {"difference_points": first, "settings_favouring_T": int(sum(v < 0 for v in first.values()))}
    byhw = {h: [] for h in groups}
    for c in ALL3:
        per = (F[c] if c in F else H[c])["per_run_points"]
        for rec, x in zip(J[c], per):
            byhw[rec["hardware"]].append(x)
    J["rq3_difference_by_hardware"] = {h: {"runs": len(v), "mean": round(float(np.mean(v)), 2), "favouring_T": int(sum(x < 0 for x in v))} for h, v in byhw.items()}
out["J_hardware_check"] = J
print("J", json.dumps(J, indent=1))

(ROOT / "paper/stats_review4.json").write_text(json.dumps(out, indent=1))
for k in ("B_configs", "C_error_kinds_four_repeats"):
    print(k)
    for c, v in out[k].items():
        print("  ", c, v)
a3 = {k: v for k, v in out["A3_domain_cells"].items() if k != "cells"}
print("A3", a3)
print("D", json.dumps(out["D_eight_repeats"], indent=1))
