"""Numbers for the second review round, from stored outputs only (no model calls).
  python scripts/paper_stats_review2.py            -> paper/stats_review2.json, paper/ist/figs/{pareto,breakeven}.pdf

Covers the roadmap items that need no new model calls:
  R4  repeats x transformations grid with local cost and the Pareto frontier
  R2  the error-dependence decision rule: lambda, q and m per configuration, Proposition 2 checked against the
      gate's actual matching rule, and an out-of-sample test (500 random half splits; leave one configuration
      out when at least three configurations have four repeats)
  R3  selection-aware estimates: threshold and empty-result rule chosen on a random half, evaluated on the other
  R5a two-level bootstrap (tasks within domain, then runs within task) for every model with several runs, and
      Holm / Benjamini-Hochberg adjustment over the gate-comparison family
  R6a the non-saturated pool (domains where Claude Opus 5.5 alone scores below 0.95)
  R7a cost scenarios and the break-even grid
  R7c tokens sent to the provider per 1,000 tasks, and sensitive entities when data/leakage/entities.jsonl exists
  R10 per-domain learn-then-test and a conformal-selection (FDR) rule on the same score
Runs added later (data/runs/<name>) are picked up automatically; missing ones are skipped.
"""
import collections
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from stats_common import (DOMAINS, EXTRA, EMPTY_KEY, auroc, cp_upper, entropy_score, frac,  # noqa: E402
                          load_strong)

REPS = int(os.environ.get("REVIEW2_REPS", "2000"))
RUNS = ROOT / "data/runs"
STRONG = {"Haiku 5.5": "claude-haiku-5-5", "GPT-6.1 Sol": "gpt-6.1-sol", "Opus 5.5": "claude-opus-5-5"}
SROWS = {t: load_strong(tag) for t, tag in STRONG.items()}
MAIN = {"Qwen3-8B": "data/more_qwen3_8b", "Phi-4": "data/more_phi4"}
# Independent runs of the same model (same five arms), main run first. qwen_rev and phi_rev reuse the main
# run's answers and are not independent runs.
RUNSETS = {"Qwen3-8B": ["MAIN", "qwen_seed2", "qwen_seed3"], "Phi-4": ["MAIN", "phi_seed2", "phi_seed3"],
           "Llama-3.2-3B": ["llama3b", "llama3b_seed2", "llama3b_seed3"],
           "Llama-3.1-8B": ["llama8b", "llama8b_seed2", "llama8b_seed3"],
           "Gemma-3-12B": ["gemma12b", "gemma12b_seed2", "gemma12b_seed3"],
           "Qwen3-30B-A3B": ["qwen30b", "qwen30b_seed2", "qwen30b_seed3"]}
# Configurations with four repeats (needed for lambda_R'): main runs, and first runs extended with --more.
CONFIGS = {"Qwen3-8B (T=0.6)": "MAIN:Qwen3-8B", "Phi-4 (T=1.0)": "MAIN:Phi-4",
           "Qwen3-8B (T=1.0)": "qwen_t10_more", "Phi-4 (T=0.6)": "phi_t06_more", "Phi-4 (T=0.3)": "phi_t03_more",
           "Llama-3.2-3B": "llama3b_more", "Llama-3.1-8B": "llama8b_more", "Gemma-3-12B": "gemma12b_more",
           "Qwen3-30B-A3B": "qwen30b_more"}
# GPU-hours per pass over the 1,288 held-out tasks on one L40S (run logs; manuscript Section 5.5)
GPU_H = {"Qwen3-8B": 4.5, "Phi-4": 1.1}
SATURATED = 0.95


def read(folder):
    p = ROOT / folder if not Path(folder).is_absolute() else Path(folder)
    rows = []
    for d in DOMAINS:
        f = p / f"{d}.jsonl"
        if f.exists():
            rows += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return [r for r in rows if not str(r["id"]).startswith("fresh_")]


def run_rows(name, model=None):
    if name == "MAIN" or name.startswith("MAIN:"):
        return read(MAIN[model or name.split(":")[1]])
    rows = read(RUNS / name)
    return rows if len(rows) >= 1200 else None


def key(r):
    return (r["domain"], str(r["id"]))


def strong_scores(rows, tag):
    return np.array([SROWS[tag][key(r)]["score"] for r in rows], float)


def has(r, arms):
    return all(a in r["cluster"] for a in arms)


# ------------------------------------------------------------------ vectorised matched escalation
def keep_weights(s, m):
    """Weights (1 = kept) when the m lowest-scoring tasks are escalated, ties split in expectation."""
    order = np.argsort(s, kind="stable")
    ss = s[order]
    vals, start, counts = np.unique(ss, return_index=True, return_counts=True)
    cum = np.cumsum(counts)
    w = np.ones(len(s))
    j = np.searchsorted(cum, m - 1e-9)  # first value block that crosses m
    if j >= len(vals):
        return np.zeros(len(s))
    below = cum[j] - counts[j]
    w[order[:below]] = 0.0
    f = (m - below) / counts[j]
    w[order[below:cum[j]]] = 1.0 - f
    return w


def matched(score, correct, strong, target):
    """Cascade accuracy and share of wrong answers kept at escalation share `target`."""
    n = len(score)
    w = keep_weights(score, target * n)
    acc = float(np.mean(w * correct + (1 - w) * strong))
    wrong = correct < .5
    wk = float(w[wrong].sum() / max(1, wrong.sum()))
    return acc, wk


def ci(v):
    v = np.sort(np.asarray(v))
    return [round(float(v[int(.025 * len(v))]), 4), round(float(v[int(.975 * len(v)) - 1]), 4)]


def pval(v):
    v = np.asarray(v)
    return float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def bh(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i], reverse=True)
    adj, run = [0.0] * len(ps), 1.0
    for rank, i in enumerate(order):
        run = min(run, ps[i] * len(ps) / (len(ps) - rank))
        adj[i] = run
    return adj


def strata_idx(rows, rng):
    by = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by[r["domain"]].append(i)
    return np.concatenate([rng.choice(v, len(v), replace=True) for v in by.values()])


out = {"reps": REPS}

# ================================================================== R4: repeats x transformations grid
TOKENS_ARMS = ["base", "sc1", "sc2", "sc3", "sc4", "mr1", "mr2"]


def restate_tokens(r, arm):
    """Output tokens of the rewriting call behind a transformed answer (math: both, sql: the second)."""
    rs = r.get("restated") or []
    if r["domain"] == "math" and arm in ("mr1", "mr2"):
        i = int(arm[-1]) - 1
        return rs[i]["out_tokens"] if i < len(rs) else 0
    if r["domain"] == "sql" and arm == "mr2":
        return rs[0]["out_tokens"] if rs else 0
    return 0


R4 = {}
for sname, sdir in MAIN.items():
    rows = read(sdir)
    n = len(rows)
    corr = np.array([r["correct"]["base"] for r in rows], float)
    lab = [bool(c >= .5) for c in corr]
    # seconds per output token, calibrated so that the five-answer gate (with rewriting) costs GPU_H per pass
    tok5 = sum(sum(r["out_tokens"].get(a, 0) or 0 for a in ["base"] + EXTRA) + restate_tokens(r, "mr1") +
               restate_tokens(r, "mr2") for r in rows)
    sec_per_tok = GPU_H[sname] * 3600 / tok5
    full_target = float(np.mean([frac(r, EXTRA) < 1 for r in rows]))
    st = {t: strong_scores(rows, t) for t in STRONG}
    hosted_cost = {t: np.array([SROWS[t][key(r)]["cost_usd"] for r in rows]) for t in STRONG}
    grid = []
    reps_arms = ["sc1", "sc2", "sc3", "sc4"]
    variants = [(rr, tt, name) for rr in range(5) for tt, name in [(0, "none"), (1, "T1"), (2, "T1+T2")]]
    variants += [(rr, 1, "T2") for rr in range(5)]
    for rr, tt, tname in variants:
        arms = reps_arms[:rr] + {"none": [], "T1": ["mr1"], "T2": ["mr2"], "T1+T2": ["mr1", "mr2"]}[tname]
        calls = 1 + len(arms)
        toks = np.array([(r["out_tokens"].get("base", 0) or 0) + sum((r["out_tokens"].get(a, 0) or 0) +
                         restate_tokens(r, a) for a in arms) for r in rows], float)
        gpu_h_1000 = toks.sum() * sec_per_tok / 3600 / n * 1000
        cell = {"repeats": rr, "transforms": tname, "calls": calls,
                "rewriting_calls_per_task": round(float(np.mean([sum(restate_tokens(r, a) > 0 for a in arms) for r in rows])), 3),
                "gpu_hours_per_1000": round(gpu_h_1000, 3), "local_usd_per_1000_l40s": round(gpu_h_1000 * 1.09, 3)}
        if arms:
            score = np.array([frac(r, arms) for r in rows])
            keep = score >= 1 - 1e-9
            wrong = corr < .5
            cell.update({"auroc": round(auroc(list(score), lab), 4), "kept": round(float(keep.mean()), 4),
                         "kept_acc": round(float(corr[keep].mean()) if keep.any() else 0, 4),
                         "wrong_kept": round(float(keep[wrong].mean()), 4)})
            for t in STRONG:
                acc = float(np.mean(np.where(keep, corr, st[t])))
                cell[f"cascade_{t}"] = round(acc, 4)
                cell[f"total_usd_per_1000_{t}"] = round(gpu_h_1000 * 1.09 + float(hosted_cost[t][~keep].sum()) / n * 1000, 3)
                macc, mwk = matched(score, corr, st[t], full_target)
                cell[f"matched_cascade_{t}"] = round(macc, 4)
                if t == "Opus 5.5":
                    cell["matched_wrong_kept"] = round(mwk, 4)
        else:
            cell.update({"auroc": 0.5, "kept": 1.0, "kept_acc": round(float(corr.mean()), 4), "wrong_kept": 1.0})
            for t in STRONG:
                cell[f"cascade_{t}"] = round(float(corr.mean()), 4)
                cell[f"total_usd_per_1000_{t}"] = round(gpu_h_1000 * 1.09, 3)
        grid.append(cell)
    # Pareto frontier on (local cost, cascade accuracy with Opus 5.5 at the gate's own unanimity point)
    pts = [g for g in grid if g["transforms"] != "none" or g["repeats"] > 0]
    for g in grid:
        g["pareto"] = bool(g in pts and not any(
            o["gpu_hours_per_1000"] <= g["gpu_hours_per_1000"] and o["cascade_Opus 5.5"] >= g["cascade_Opus 5.5"] and
            (o["gpu_hours_per_1000"] < g["gpu_hours_per_1000"] or o["cascade_Opus 5.5"] > g["cascade_Opus 5.5"])
            for o in pts))
        # second frontier: local cost against wrong answers kept at matched escalation
    for g in grid:
        g["pareto_wrong_kept"] = bool("matched_wrong_kept" in g and not any(
            "matched_wrong_kept" in o and o["gpu_hours_per_1000"] <= g["gpu_hours_per_1000"] and
            o["matched_wrong_kept"] <= g["matched_wrong_kept"] and
            (o["gpu_hours_per_1000"] < g["gpu_hours_per_1000"] or o["matched_wrong_kept"] < g["matched_wrong_kept"])
            for o in grid))
    R4[sname] = {"n": n, "target_escalation": round(full_target, 4), "sec_per_output_token": sec_per_tok, "grid": grid}
out["R4_grid"] = R4
try:
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    colors = {"none": "#7f7f7f", "T1": "#4c72b0", "T2": "#55a868", "T1+T2": "#c44e52"}
    for ax, (sname, v) in zip(axes, R4.items()):
        pts = [g for g in v["grid"] if g["calls"] > 1]
        for tname, col in colors.items():
            q = [g for g in pts if g["transforms"] == tname]
            ax.scatter([g["gpu_hours_per_1000"] for g in q], [100 * g["cascade_Opus 5.5"] for g in q], color=col,
                       s=28, label={"none": "repeats only", "T1": "+ T1", "T2": "+ T2", "T1+T2": "+ T1 and T2"}[tname], zorder=3)
            for g in q:
                ax.annotate(str(g["repeats"]), (g["gpu_hours_per_1000"], 100 * g["cascade_Opus 5.5"]), fontsize=6,
                            xytext=(3, -6), textcoords="offset points", color=col)
        fr = sorted([g for g in pts if g["pareto"]], key=lambda g: g["gpu_hours_per_1000"])
        ax.plot([g["gpu_hours_per_1000"] for g in fr], [100 * g["cascade_Opus 5.5"] for g in fr], color="k", lw=0.8, zorder=2)
        cur = next(g for g in pts if g["repeats"] == 2 and g["transforms"] == "T1+T2")
        ax.scatter([cur["gpu_hours_per_1000"]], [100 * cur["cascade_Opus 5.5"]], s=110, facecolors="none", edgecolors="k", zorder=4)
        ax.set_title(sname, fontsize=10)
        ax.set_xlabel("local GPU-hours per 1,000 tasks (L40S)")
        ax.set_ylabel("cascade accuracy with Opus 5.5 (%)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower right", title="numbers = repeats", title_fontsize=7)
    fig.savefig(ROOT / "paper/ist/figs/pareto.pdf")
    plt.close(fig)
except Exception as e:  # noqa: BLE001
    print("no Pareto figure:", e)

# ================================================================== R2: error dependence and its decision rule
R = ["sc1", "sc2"]
T = ["mr1", "mr2"]
RP = ["sc3", "sc4"]


def dep_quantities(rows):
    n = len(rows)
    E = np.array([r["correct"]["base"] < .5 for r in rows])
    Rv = np.array([frac(r, R) == 1 for r in rows])
    Tv = np.array([frac(r, T) == 1 for r in rows])
    Pv = np.array([frac(r, RP) == 1 for r in rows])
    e, c = (E & Rv).mean(), (~E & Rv).mean()
    res = {"e": e, "c": c}
    for nm, X in (("T", Tv), ("R'", Pv)):
        qE = (X & E & Rv).sum() / max(1, (E & Rv).sum())
        qC = (X & ~E & Rv).sum() / max(1, (~E & Rv).sum())
        res[f"qE_{nm}"], res[f"qC_{nm}"] = qE, qC
        res[f"lambda_{nm}"] = (1 - qE) / (1 - qC) if qC < 1 else float("inf")
        res[f"r_{nm}"], res[f"l_{nm}"] = e * (1 - qE), c * (1 - qC)
        res[f"m_{nm}"] = res[f"r_{nm}"] + res[f"l_{nm}"]
    k_R = e * res["qE_R'"] / max(1e-12, e * res["qE_R'"] + c * res["qC_R'"])
    k_T = e * res["qE_T"] / max(1e-12, e * res["qE_T"] + c * res["qC_T"])
    res["k_R'"], res["k_T"] = k_R, k_T
    dm = res["m_T"] - res["m_R'"]
    # Proposition 2 (random fill): T keeps fewer wrong answers iff the extra escalation of the larger gate is more
    # error-rich than the other gate's kept set; symmetric when R' escalates more.
    if abs(dm) < 1e-12:
        res["prop2_T_wins"] = bool(res["lambda_T"] > res["lambda_R'"])
    elif dm > 0:
        res["prop2_T_wins"] = bool((res["r_T"] - res["r_R'"]) / dm > k_R)
    else:
        res["prop2_T_wins"] = bool((res["r_R'"] - res["r_T"]) / (-dm) < k_T)
    res["prop1_T_wins"] = bool(res["lambda_T"] > res["lambda_R'"])
    return res


def actual_T_wins(rows, target=None):
    """Observed: at matched escalation (the gate's rank-by-agreement rule, ties split), does base+R+T keep fewer
    wrong answers than base+R+R'? Returns (T wins, difference in wrong-kept share, random-fill difference)."""
    corr = np.array([r["correct"]["base"] for r in rows], float)
    sT = np.array([frac(r, R + T) for r in rows])
    sP = np.array([frac(r, R + RP) for r in rows])
    tgt = target if target is not None else float(np.mean(sT < 1))
    _, wT = matched(sT, corr, corr, tgt)
    _, wP = matched(sP, corr, corr, tgt)
    # random fill (Proposition 2's setting): unanimity gates, the smaller one filled at random to the same share
    gT, gP = sT >= 1 - 1e-9, sP >= 1 - 1e-9
    wrong = corr < .5

    def fill(g):
        kept_share = g.mean()
        f = max(0.0, (kept_share - (1 - tgt)) / max(1e-12, kept_share))  # share of the kept set to escalate
        return float((g[wrong] * (1 - f)).sum() / max(1, wrong.sum()))
    return bool(wT < wP), wT - wP, fill(gT) - fill(gP)


R2 = {"configs": {}}
cfg_rows = {}
for cname, src in CONFIGS.items():
    rows = run_rows(src) if src.startswith("MAIN") else run_rows(src)
    if not rows:
        continue
    if sum(has(r, RP) for r in rows) < 1000:  # four repeats are needed for lambda_R'
        continue
    cfg_rows[cname] = rows
    q = dep_quantities(rows)
    win, diff, diff_fill = actual_T_wins(rows)
    R2["configs"][cname] = {**{k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in q.items()},
                            "n": len(rows), "actual_T_wins_rank_rule": win, "wrong_kept_diff_rank_rule": round(diff, 4),
                            "wrong_kept_diff_random_fill": round(diff_fill, 4),
                            "prop2_matches_random_fill": bool(q["prop2_T_wins"] == (diff_fill < 0)),
                            "prop2_matches_rank_rule": bool(q["prop2_T_wins"] == win),
                            "prop1_matches_rank_rule": bool(q["prop1_T_wins"] == win)}
# bootstrap 95% interval of lambda_T - lambda_R' per configuration (tasks resampled within domain)
def _dlam_ci(rows, B=2000, seed=11):
    E = np.array([r["correct"]["base"] < .5 for r in rows])
    Rv = np.array([frac(r, R) == 1 for r in rows])
    Tv = np.array([frac(r, T) == 1 for r in rows])
    Pv = np.array([frac(r, RP) == 1 for r in rows])
    dom = np.array([r["domain"] for r in rows])
    groups = [np.where(dom == d)[0] for d in np.unique(dom)]
    g = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        idx = np.concatenate([gi[g.integers(0, len(gi), len(gi))] for gi in groups])
        e, rv = E[idx], Rv[idx]
        lam = []
        for X in (Tv[idx], Pv[idx]):
            qE = (X & e & rv).sum() / max(1, (e & rv).sum())
            qC = (X & ~e & rv).sum() / max(1, (~e & rv).sum())
            lam.append((1 - qE) / (1 - qC) if qC < 1 else np.nan)
        out.append(lam[0] - lam[1])
    out = np.array(out)
    out = out[np.isfinite(out)]
    return [round(float(np.percentile(out, 2.5)), 3), round(float(np.percentile(out, 97.5)), 3)]


for cname, rows in cfg_rows.items():
    R2["configs"][cname]["dlambda_ci95"] = _dlam_ci(rows)
# out of sample, within configuration: estimate on a random half, predict the sign on the other half
rng = random.Random(7)
oos = {}
for cname, rows in cfg_rows.items():
    hits = {"prop1": 0, "prop2": 0}
    for _ in range(500):
        idx = list(range(len(rows)))
        rng.shuffle(idx)
        cal, test = [rows[i] for i in idx[: len(rows) // 2]], [rows[i] for i in idx[len(rows) // 2:]]
        q = dep_quantities(cal)
        win = actual_T_wins(test)[0]
        hits["prop1"] += q["prop1_T_wins"] == win
        hits["prop2"] += q["prop2_T_wins"] == win
    oos[cname] = {k: round(v / 500, 4) for k, v in hits.items()}
R2["within_config_split"] = oos
# pooled over configurations: share of correct split predictions with a Clopper-Pearson interval
from scipy.stats import beta as _beta  # noqa: E402


def cp_two(k, n):
    lo = 0.0 if k == 0 else float(_beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(_beta.ppf(0.975, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


if cfg_rows:
    for rule in ("prop1", "prop2"):
        k = sum(round(v[rule] * 500) for v in oos.values())
        nn = 500 * len(oos)
        R2[f"split_accuracy_{rule}"] = {"accuracy": round(k / nn, 4), "n_predictions": nn, "configs": len(oos),
                                        "note": "splits of one configuration are dependent; the per-configuration "
                                                "accuracies are the unit of evidence"}
# leave one configuration out: each held-out configuration's sign predicted from its own lambda estimated on the
# other configurations' calibration of the rule (a threshold on lambda_T - lambda_R')
if len(cfg_rows) >= 3:
    feats = {c: R2["configs"][c]["lambda_T"] - R2["configs"][c]["lambda_R'"] for c in cfg_rows}
    truth = {c: R2["configs"][c]["actual_T_wins_rank_rule"] for c in cfg_rows}
    correct_lo = 0
    for c in cfg_rows:
        others = [o for o in cfg_rows if o != c]
        cands = sorted({feats[o] for o in others}) + [0.0]
        best = max(cands, key=lambda th: sum((feats[o] > th) == truth[o] for o in others))
        correct_lo += (feats[c] > best) == truth[c]
    R2["leave_one_config_out"] = {"correct": correct_lo, "n": len(cfg_rows), "accuracy": round(correct_lo / len(cfg_rows), 4),
                                  "cp95": cp_two(correct_lo, len(cfg_rows))}
else:
    R2["leave_one_config_out"] = {"n": len(cfg_rows), "note": "needs at least three configurations with four repeats"}
out["R2_dependence"] = R2

# ================================================================== R3: selection-aware estimates (nested resampling)
R3 = {}
for sname, sdir in MAIN.items():
    rows = read(sdir)
    st = strong_scores(rows, "Opus 5.5")
    corr = np.array([r["correct"]["base"] for r in rows], float)
    fr = np.array([frac(r, EXTRA) for r in rows])
    empty_sql = np.array([r["domain"] == "sql" and (r.get("keys") or {}).get("base") == EMPTY_KEY for r in rows])
    options = {}
    for k in (3, 4, 5):
        for rule in (False, True):
            keep = fr >= (k - 1) / 4 - 1e-9
            if rule:
                keep = keep & ~empty_sql
            options[f">={k}of5{'+empty_rule' if rule else ''}"] = keep
    final = ">=5of5"  # the reported gate; the empty-result rule is a sensitivity variant

    def stats(keep, idx):
        kp, c, s = keep[idx], corr[idx], st[idx]
        return {"kept": float(kp.mean()), "kept_err": float(1 - c[kp].mean()) if kp.any() else 0.0,
                "cascade_opus": float(np.mean(np.where(kp, c, s))), "wrong_kept": float(kp[c < .5].mean())}
    rng_np = np.random.default_rng(3)
    picks, sel_eval, fix_eval = collections.Counter(), collections.defaultdict(list), collections.defaultdict(list)
    for _ in range(500):
        perm = rng_np.permutation(len(rows))
        a, b = perm[: len(rows) // 2], perm[len(rows) // 2:]
        # the selection rule the study used in effect: the most coverage whose kept-answer error on the selection
        # half is at most 10%; if none qualifies, the lowest kept error
        sa = {nm: stats(k, a) for nm, k in options.items()}
        ok = [nm for nm, v in sa.items() if v["kept_err"] <= 0.10]
        pick = max(ok, key=lambda nm: sa[nm]["kept"]) if ok else min(sa, key=lambda nm: sa[nm]["kept_err"])
        picks[pick] += 1
        for kk, v in stats(options[pick], b).items():
            sel_eval[kk].append(v)
        for kk, v in stats(options[final], b).items():
            fix_eval[kk].append(v)
    R3[sname] = {"options_full_data": {nm: {k: round(v, 4) for k, v in stats(k_, np.arange(len(rows))).items()}
                                       for nm, k_ in options.items()},
                 "selected_share": {k: round(v / 500, 4) for k, v in picks.items()},
                 "selection_aware": {k: round(float(np.mean(v)), 4) for k, v in sel_eval.items()},
                 "final_rule_on_test_half": {k: round(float(np.mean(v)), 4) for k, v in fix_eval.items()},
                 "empty_sql_base": int(empty_sql.sum()),
                 "empty_sql_kept_without_rule": int((options[">=5of5"] & empty_sql).sum())}
out["R3_selection"] = R3

# ================================================================== R5a: two-level bootstrap and multiplicity
GATES5 = {"two repeats": lambda r: frac(r, R), "two transformed": lambda r: frac(r, T),
          "semantic entropy (same five answers)": lambda r: entropy_score(r, EXTRA)}
R5 = {"models": {}}
rng_np = np.random.default_rng(11)
for sname, names in RUNSETS.items():
    runs = [(nm, run_rows(nm, sname)) for nm in names]
    runs = [(nm, rs) for nm, rs in runs if rs]
    if not runs:
        continue
    common = set.intersection(*[{key(r) for r in rs} for _, rs in runs])
    base_rows = sorted([r for r in runs[0][1] if key(r) in common], key=key)
    order = [key(r) for r in base_rows]
    mats = []
    for _, rs in runs:
        by = {key(r): r for r in rs}
        mats.append([by[k] for k in order])
    n, J = len(order), len(mats)
    corr = np.array([[m[i]["correct"]["base"] for i in range(n)] for m in mats], float)
    ours = np.array([[frac(m[i], EXTRA) for i in range(n)] for m in mats])
    alts = {g: np.array([[fn(m[i]) for i in range(n)] for m in mats]) for g, fn in GATES5.items()}
    st = {t: strong_scores(base_rows, t) for t in STRONG}
    dom = [r["domain"] for r in base_rows]
    by_dom = collections.defaultdict(list)
    for i, d in enumerate(dom):
        by_dom[d].append(i)
    by_dom = [np.array(v) for v in by_dom.values()]
    metrics = collections.defaultdict(list)
    for _ in range(REPS):
        idx = np.concatenate([rng_np.choice(v, len(v), replace=True) for v in by_dom])
        run = rng_np.integers(0, J, len(idx))
        c = corr[run, idx]
        o = ours[run, idx]
        keep = o >= 1 - 1e-9
        wrong = c < .5
        metrics["kept"].append(keep.mean())
        metrics["kept_acc"].append(c[keep].mean() if keep.any() else 0)
        metrics["wrong_kept"].append(keep[wrong].mean())
        tgt = 1 - keep.mean()
        for t in STRONG:
            s = st[t][idx]
            metrics[f"cascade_{t}"].append(np.mean(np.where(keep, c, s)))
            for g, A in alts.items():
                acc_o, wk_o = matched(o, c, s, tgt)
                acc_a, wk_a = matched(A[run, idx], c, s, tgt)
                metrics[f"diff_cascade|{g}|{t}"].append(acc_o - acc_a)
                if t == "Opus 5.5":
                    metrics[f"diff_wrong_kept|{g}"].append(wk_o - wk_a)
    M = {"runs": [nm for nm, _ in runs], "n_tasks": n,
         "point_mean_over_runs": {"kept": round(float(np.mean([(ours[j] >= 1).mean() for j in range(J)])), 4),
                                  "kept_sd": round(float(np.std([(ours[j] >= 1).mean() for j in range(J)], ddof=1)) if J > 1 else 0.0, 4),
                                  "wrong_kept": round(float(np.mean([(ours[j][corr[j] < .5] >= 1).mean() for j in range(J)])), 4),
                                  "wrong_kept_sd": round(float(np.std([(ours[j][corr[j] < .5] >= 1).mean() for j in range(J)], ddof=1)) if J > 1 else 0.0, 4)},
         "ci": {k: ci(v) for k, v in metrics.items()},
         "p": {k: round(pval(v), 4) for k, v in metrics.items() if k.startswith("diff_")}}
    R5["models"][sname] = M
# multiplicity over the comparison family (gate x small model x hosted model, cascade accuracy)
fam = [(m, k, v) for m, M in R5["models"].items() for k, v in M["p"].items() if k.startswith("diff_cascade")]
if fam:
    ph, pb = holm([v for _, _, v in fam]), bh([v for _, _, v in fam])
    R5["family"] = {"size": len(fam), "rows": [{"model": m, "comparison": k, "p": v, "holm": round(h, 4), "bh": round(b, 4)}
                                              for (m, k, v), h, b in zip(fam, ph, pb)]}
out["R5a_two_level"] = R5

# Holm/BH over the full single-run gate matrix of the manuscript (stats_rev.json: 'matrix' with ours_minus_ci)
# is recomputed here as p-values from a single-level bootstrap over the main runs' stored signals.
SIGS = {
    "stated confidence": lambda r: -1 if r.get("stated") is None else r["stated"],
    "P(True)": lambda r: -1 if r.get("ptrue") is None else r["ptrue"],
    "self-verdict": lambda r: -1 if r.get("selfcheck") is None else r["selfcheck"],
    "two repeats": lambda r: frac(r, R), "two transformed": lambda r: frac(r, T),
    "four repeats": lambda r: frac(r, ["sc1", "sc2", "sc3", "sc4"]),
    "semantic entropy (five samples)": lambda r: entropy_score(r, ["sc1", "sc2", "sc3", "sc4"]),
    "semantic entropy (same five answers)": lambda r: entropy_score(r, EXTRA),
    "answer exists": lambda r: 0 if not str(r["answers"].get("base") or "").strip() else 1,
}
REV = {"Qwen3-8B": "qwen_rev", "Phi-4": "phi_rev"}
fam_single = []
single = {}
for sname, sdir in MAIN.items():
    rows = read(sdir)
    rev = {key(r): r for r in read(RUNS / REV[sname])}
    sig = dict(SIGS)
    if rev:
        sig["neutral rewordings (CARGO-style)"] = lambda r, rev=rev: frac(rev[key(r)], ["sc1", "sc2", "nx1", "nx2"]) if key(r) in rev else 0
        sig["mean of four self-verdicts"] = lambda r, rev=rev: (np.mean([x for x in [r.get("selfcheck")] + (rev.get(key(r), {}).get("selfcheck_more") or []) if x is not None])
                                                               if any(x is not None for x in [r.get("selfcheck")] + (rev.get(key(r), {}).get("selfcheck_more") or [])) else -1)
    corr = np.array([r["correct"]["base"] for r in rows], float)
    ours = np.array([frac(r, EXTRA) for r in rows])
    tgt = float(np.mean(ours < 1))
    S = {g: np.array([fn(r) for r in rows], float) for g, fn in sig.items()}
    st = {t: strong_scores(rows, t) for t in STRONG}
    strata = collections.defaultdict(list)
    for i, r in enumerate(rows):
        strata[r["domain"]].append(i)
    strata = [np.array(v) for v in strata.values()]
    diffs = collections.defaultdict(list)
    for _ in range(REPS):
        idx = np.concatenate([rng_np.choice(v, len(v), replace=True) for v in strata])
        for t in STRONG:
            a_o, _ = matched(ours[idx], corr[idx], st[t][idx], tgt)
            for g, s in S.items():
                a_g, _ = matched(s[idx], corr[idx], st[t][idx], tgt)
                diffs[(g, t)].append(a_o - a_g)
    single[sname] = {}
    for (g, t), v in diffs.items():
        p = pval(v)
        single[sname][f"{g}|{t}"] = {"diff": round(float(np.mean(v)), 4), "ci": ci(v), "p": round(p, 4)}
        fam_single.append((sname, g, t, p))
ph, pb = holm([x[3] for x in fam_single]), bh([x[3] for x in fam_single])
for (sname, g, t, p), h, b in zip(fam_single, ph, pb):
    single[sname][f"{g}|{t}"].update({"holm": round(h, 4), "bh": round(b, 4)})
out["R5a_single_run_family"] = {"size": len(fam_single), "by_model": single}

# ================================================================== R6a: non-saturated pool
opus_dom = {}
for d in DOMAINS:
    v = [r["score"] for k, r in SROWS["Opus 5.5"].items() if k[0] == d]
    opus_dom[d] = sum(v) / len(v)
sat = [d for d, v in opus_dom.items() if v >= SATURATED]
nonsat = [d for d in DOMAINS if d not in sat]
R6 = {"opus_by_domain": {d: round(v, 4) for d, v in opus_dom.items()}, "saturated": sat, "pool": nonsat, "models": {}}
for sname, sdir in MAIN.items():
    rows = [r for r in read(sdir) if r["domain"] in nonsat]
    corr = np.array([r["correct"]["base"] for r in rows], float)
    ours = np.array([frac(r, EXTRA) for r in rows])
    keep = ours >= 1
    lab = [bool(c >= .5) for c in corr]
    res = {"n": len(rows), "kept": round(float(keep.mean()), 4), "kept_acc": round(float(corr[keep].mean()), 4),
           "wrong_kept": round(float(keep[corr < .5].mean()), 4), "auroc": round(auroc(list(ours), lab), 4),
           "small_alone": round(float(corr.mean()), 4)}
    tgt = 1 - keep.mean()
    for t in STRONG:
        s = strong_scores(rows, t)
        res[f"strong_{t}"] = round(float(s.mean()), 4)
        res[f"cascade_{t}"] = round(float(np.mean(np.where(keep, corr, s))), 4)
        # macro average over the pool's domains
        res[f"cascade_macro_{t}"] = round(float(np.mean([np.mean(np.where(keep, corr, s)[[r['domain'] == d for r in rows]]) for d in nonsat])), 4)
    s = strong_scores(rows, "Opus 5.5")
    comp = {}
    for g, fn in [("four repeats", SIGS["four repeats"]), ("semantic entropy (same five answers)", SIGS["semantic entropy (same five answers)"]),
                  ("two repeats", SIGS["two repeats"])]:
        a = np.array([fn(r) for r in rows], float)
        v = []
        strata = collections.defaultdict(list)
        for i, r in enumerate(rows):
            strata[r["domain"]].append(i)
        strata = [np.array(x) for x in strata.values()]
        for _ in range(REPS):
            idx = np.concatenate([rng_np.choice(x, len(x), replace=True) for x in strata])
            v.append(matched(ours[idx], corr[idx], s[idx], tgt)[0] - matched(a[idx], corr[idx], s[idx], tgt)[0])
        comp[g] = {"diff": round(float(np.mean(v)), 4), "ci": ci(v)}
    res["ours_minus_opus_cascade"] = comp
    R6["models"][sname] = res
out["R6a_nonsaturated"] = R6

# ================================================================== R7a: cost scenarios and break-even grid
# RunPod Secure Cloud on-demand rates after the September 2026 change (L40S $1.09, A100 PCIe $1.59, H100 SXM
# $3.49 per hour; https://pricingsaas.com/companies/runpod/diffs/2026W37); owned hardware at electricity cost only.
HW = {"owned, electricity only ($0.15/kWh, 350 W)": 0.35 * 0.15, "rented L40S ($1.09/h)": 1.09,
      "rented A100 PCIe ($1.59/h)": 1.59, "rented H100 SXM ($3.49/h)": 3.49}
R7 = {"hardware_usd_per_hour": HW, "models": {}}
grid_gpu = np.linspace(0, 3.5, 71)
grid_mult = np.linspace(0.5, 1.5, 41)
for sname, sdir in MAIN.items():
    rows = read(sdir)
    n = len(rows)
    keep = np.array([frac(r, EXTRA) >= 1 for r in rows])
    gh = GPU_H[sname] / n * 1000
    res = {"gpu_hours_per_1000": round(gh, 3), "escalated": round(float(1 - keep.mean()), 4), "by_hosted": {}}
    for t, tag in STRONG.items():
        cost = np.array([SROWS[t][key(r)]["cost_usd"] for r in rows])
        hosted_only = cost.sum() / n * 1000
        esc = cost[~keep].sum() / n * 1000
        row = {"hosted_only_usd_per_1000": round(float(hosted_only), 3), "escalated_usd_per_1000": round(float(esc), 3)}
        for h, price in HW.items():
            row[h] = {"cascade_usd_per_1000": round(gh * price + esc, 3), "ratio_to_hosted": round((gh * price + esc) / hosted_only, 3)}
        # break-even GPU price: the cascade is cheaper iff local cost < hosted cost of the kept tasks
        row["break_even_gpu_usd_per_hour"] = round(float((hosted_only - esc) / gh), 3)
        ratio = (gh * grid_gpu[None, :] + esc * grid_mult[:, None]) / (hosted_only * grid_mult[:, None])
        row["_ratio_grid"] = ratio
        res["by_hosted"][t] = row
    R7["models"][sname] = res
# figure: break-even heatmaps
try:
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6), sharex=True, sharey=True, constrained_layout=True)
    for i, sname in enumerate(MAIN):
        for j, t in enumerate(STRONG):
            ax = axes[i, j]
            ratio = R7["models"][sname]["by_hosted"][t]["_ratio_grid"]
            im = ax.imshow(np.log2(ratio), origin="lower", aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2,
                           extent=[grid_gpu[0], grid_gpu[-1], grid_mult[0], grid_mult[-1]])
            ax.contour(grid_gpu, grid_mult, ratio, levels=[1.0], colors="k", linewidths=1.2)
            ax.axvline(1.09, color="0.3", lw=0.8, ls=":")
            ax.set_title(f"{sname} + {t}", fontsize=9)
            if i == 1:
                ax.set_xlabel("GPU price (USD per hour)")
            if j == 0:
                ax.set_ylabel("hosted price (x list price)")
    cb = fig.colorbar(im, ax=axes, shrink=0.8)
    cb.set_label("cascade cost / hosted-only cost (log2; blue = cascade cheaper)")
    cb.set_ticks([-2, -1, 0, 1, 2])
    cb.set_ticklabels(["1/4", "1/2", "1", "2", "4"])
    fig.savefig(ROOT / "paper/ist/figs/breakeven.pdf")
    plt.close(fig)
except Exception as e:  # noqa: BLE001
    print("no break-even figure:", e)
for sname in R7["models"]:
    for t in R7["models"][sname]["by_hosted"]:
        R7["models"][sname]["by_hosted"][t].pop("_ratio_grid")
out["R7a_cost"] = R7

# ================================================================== R7c: what leaves the premises
ENT = ROOT / "data/leakage/entities.jsonl"
ents = {}
if ENT.exists():
    for l in ENT.read_text().splitlines():
        if l.strip():
            x = json.loads(l)
            ents[(x["domain"], str(x["id"]))] = x
R7c = {"entities_available": bool(ents), "models": {}}
for sname, sdir in MAIN.items():
    rows = read(sdir)
    n = len(rows)
    esc = np.array([frac(r, EXTRA) < 1 for r in rows])
    tok = np.array([SROWS["Opus 5.5"][key(r)]["input_tokens"] for r in rows], float)
    res = {"hosted_only_tokens_per_1000": round(float(tok.sum() / n * 1000)), "cascade_tokens_per_1000": round(float(tok[esc].sum() / n * 1000)),
           "escalated_share": round(float(esc.mean()), 4), "token_share_sent": round(float(tok[esc].sum() / tok.sum()), 4),
           "by_domain": {}}
    strata = collections.defaultdict(list)
    for i, r in enumerate(rows):
        strata[r["domain"]].append(i)
    if ents:
        sens = np.array([sum(ents.get(key(r), {}).get("entities", {}).values()) + ents.get(key(r), {}).get("org", 0) for r in rows], float)
        rub = np.array([ents.get(key(r), {}).get("rubric", 0) for r in rows], float)
        for nm, v in (("entities", sens), ("rubric", rub)):
            res[f"{nm}_hosted_only_per_1000"] = round(float(v.sum() / n * 1000), 1)
            res[f"{nm}_cascade_per_1000"] = round(float(v[esc].sum() / n * 1000), 1)
            boots = []
            for _ in range(REPS):
                idx = np.concatenate([rng_np.choice(np.array(x), len(x), replace=True) for x in strata.values()])
                vv, ee = v[idx], esc[idx]
                boots.append((vv[ee].sum() / max(1e-9, vv.sum())) / max(1e-9, ee.mean()))
            res[f"{nm}_enrichment"] = round(float((v[esc].sum() / max(1e-9, v.sum())) / esc.mean()), 4)
            res[f"{nm}_enrichment_ci"] = ci(boots)
            res[f"{nm}_share_sent_ci"] = ci([(v[idx][esc[idx]].sum() / max(1e-9, v[idx].sum())) for idx in
                                             [np.concatenate([rng_np.choice(np.array(x), len(x), replace=True) for x in strata.values()]) for _ in range(min(REPS, 500))]])
    for d, ix in strata.items():
        ix = np.array(ix)
        dd = {"escalated": round(float(esc[ix].mean()), 4), "token_share_sent": round(float(tok[ix][esc[ix]].sum() / tok[ix].sum()), 4)}
        if ents:
            v = np.array([ents.get(key(rows[i]), {}).get("rubric", 0) for i in ix], float)
            dd["rubric_share_sent"] = round(float(v[esc[ix]].sum() / max(1e-9, v.sum())), 4)
            dd["rubric_per_task"] = round(float(v.mean()), 3)
        res["by_domain"][d] = dd
    R7c["models"][sname] = res
out["R7c_leakage"] = R7c

# ================================================================== R10: per-domain LTT and conformal selection
SEV = ["sc1", "sc2", "sc3", "sc4", "mr1", "mr2"]


def ltt_pick(score, err, levels, alpha, delta=0.1):
    chosen = None
    for t in levels:
        k = score >= t - 1e-9
        if k.sum() and cp_upper(int(err[k].sum()), int(k.sum()), 1 - delta) <= alpha:
            chosen = t
        else:
            break
    return chosen


def conformal_select(cal_s, cal_err, test_s, alpha):
    """Conformal selection (Jin and Candes): p-value of 'this answer is wrong' from the calibration errors' scores,
    then Benjamini-Hochberg at level alpha; selected = kept. Controls the false-discovery rate (kept error)."""
    null = np.sort(cal_s[cal_err])
    ncal = len(cal_s)
    # p_j = (1 + #{wrong calibration answers with score >= s_j}) / (n_cal + 1)
    ge = len(null) - np.searchsorted(null, test_s, side="left")
    p = (1 + ge) / (ncal + 1)
    order = np.argsort(p)
    m = len(p)
    thr = alpha * np.arange(1, m + 1) / m
    passed = np.nonzero(p[order] <= thr)[0]
    keep = np.zeros(m, bool)
    if len(passed):
        keep[order[: passed[-1] + 1]] = True
    return keep


R10 = {}
for sname, sdir in MAIN.items():
    rows = read(sdir)
    score = np.array([frac(r, SEV) for r in rows])
    err = np.array([r["correct"]["base"] < .5 for r in rows])
    dom = np.array([r["domain"] for r in rows])
    rng10 = np.random.default_rng(5)
    res = {}
    for alpha in (0.05, 0.10, 0.15):
        acc = collections.defaultdict(list)
        for _ in range(300):
            perm = rng10.permutation(len(rows))
            cal, test = perm[: len(rows) // 2], perm[len(rows) // 2:]
            # pooled LTT
            levels = sorted(set(np.round(score, 4)), reverse=True)
            t = ltt_pick(score[cal], err[cal], levels, alpha)
            k = (score[test] >= t - 1e-9) if t is not None else np.zeros(len(test), bool)
            e = err[test][k].mean() if k.any() else 0.0
            acc["ltt_pooled_kept"].append(k.mean())
            acc["ltt_pooled_err"].append(e)
            acc["ltt_pooled_viol"].append(e > alpha)
            # per-domain LTT
            kk = np.zeros(len(test), bool)
            dviol = []
            for d in DOMAINS:
                cd, td = cal[dom[cal] == d], test[dom[test] == d]
                lv = sorted(set(np.round(score[cd], 4)), reverse=True)
                t = ltt_pick(score[cd], err[cd], lv, alpha)
                kd = (score[td] >= t - 1e-9) if t is not None else np.zeros(len(td), bool)
                mask = dom[test] == d
                kk[mask] = kd
                if kd.any():
                    dviol.append(err[td][kd].mean() > alpha)
            acc["ltt_domain_kept"].append(kk.mean())
            acc["ltt_domain_err"].append(err[test][kk].mean() if kk.any() else 0.0)
            acc["ltt_domain_viol_any_domain"].append(any(dviol))
            acc["ltt_domain_viol_mean_domain"].append(np.mean(dviol) if dviol else 0.0)
            # conformal selection, pooled
            ks = conformal_select(score[cal], err[cal], score[test], alpha)
            es = err[test][ks].mean() if ks.any() else 0.0
            acc["conformal_kept"].append(ks.mean())
            acc["conformal_err"].append(es)
            acc["conformal_viol"].append(es > alpha)
        res[str(alpha)] = {k: round(float(np.mean(v)), 4) for k, v in acc.items()}
    # why pooled LTT violates more than delta: score levels (discreteness) and repeated overlapping splits
    res["score_levels"] = int(len(set(np.round(score, 4))))
    R10[sname] = res
out["R10_risk"] = R10

(ROOT / "paper/stats_review2.json").write_text(json.dumps(out, indent=1, default=float))
print("wrote paper/stats_review2.json")
