"""Numbers for the IST revision that come from the stored outputs (no model calls).
  python scripts/paper_stats_rev.py   -> paper/stats_rev.json

Covers: equivalence-test audit (false agreement / false disagreement, SQL empty result sets, finance
tolerance), base-only versus all-pairs agreement, what the kept wrong answers look like, every agreement
threshold by domain, Clopper-Pearson bounds and a calibrated (learn-then-test) threshold for a target
kept-error rate, cost-matched baselines on the same outputs (semantic entropy, vote share), simple
heuristics, learned routers (cross-validated), the full gate x strong-model matrix at matched escalation
(cascade accuracy and wrong answers kept), per-domain and macro-averaged intervals, the error-dependence
analysis behind Section 3.5, the relation-violation rates per transformation, escalation by domain, and
an energy estimate.
"""
import collections
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dh.probe import same  # noqa: E402
from dh.scorers import normalize, _num  # noqa: E402

SMALL = {"Qwen3-8B": "data/more_qwen3_8b", "Phi-4": "data/more_phi4"}
STRONG = {"Haiku 5.5": "claude-haiku-5-5", "GPT-6.1 Sol": "gpt-6.1-sol", "Opus 5.5": "claude-opus-5-5"}
DOMAINS = ["medicine", "science", "sql", "finance", "planning", "math", "law"]
EXTRA = ["sc1", "sc2", "mr1", "mr2"]
REPS = 2000
EMPTY_KEY = hashlib.md5(repr([]).encode()).hexdigest()


def load_rows(folder):
    rows = []
    for d in DOMAINS:
        p = ROOT / folder / f"{d}.jsonl"
        rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return rows


def load_strong(tag):
    out = {}
    for l in (ROOT / "data/heldout_strong" / f"{tag}__cot.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            out[(r["domain"], str(r["id"]))] = r
    return out


def agree(r, a):
    c = r["cluster"]
    if a not in c:
        return None
    return float(c[a] >= 0 and c[a] == c.get("base", -1))


def frac(r, arms):
    v = [agree(r, a) for a in arms]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else 0.0


def empty(r):
    return str(r["answers"].get("base") or "").strip() == ""


def auroc(scores, labels):
    pos, neg = collections.Counter(), collections.Counter()
    for s, y in zip(scores, labels):
        (pos if y else neg)[s] += 1
    npos, nneg = sum(pos.values()), sum(neg.values())
    if not npos or not nneg:
        return 0.5
    wins, below = 0.0, 0
    for v in sorted(set(pos) | set(neg)):
        wins += pos[v] * (below + 0.5 * neg[v])
        below += neg[v]
    return wins / (npos * nneg)


def boot(items, fn, seed=0, reps=REPS, strata=None):
    rng = random.Random(seed)
    if strata is None:
        v = sorted(fn(rng.choices(items, k=len(items))) for _ in range(reps))
    else:
        groups = collections.defaultdict(list)
        for it in items:
            groups[strata(it)].append(it)
        v = sorted(fn([x for g in groups.values() for x in rng.choices(g, k=len(g))]) for _ in range(reps))
    return [round(v[int(.025 * reps)], 4), round(v[int(.975 * reps) - 1], 4)]


def cp_upper(k, n, conf=0.95):
    """One-sided Clopper-Pearson upper bound on an error rate."""
    if n == 0:
        return 1.0
    return 1.0 if k == n else float(beta.ppf(conf, k + 1, n - k))


def keep_fractions(scores, target_esc):
    """Keep weights (1 = kept) when the lowest-scoring share target_esc is escalated, ties split in expectation."""
    n = len(scores)
    order = sorted(set(scores))
    m = target_esc * n
    w = [1.0] * n
    done = 0.0
    for v in order:
        idx = [i for i, s in enumerate(scores) if s == v]
        if done + len(idx) <= m + 1e-9:
            for i in idx:
                w[i] = 0.0
            done += len(idx)
        else:
            f = (m - done) / len(idx)
            for i in idx:
                w[i] = 1.0 - f
            break
    return w


def matched_metrics(rows, strong, score_fn, target_esc):
    scores = [score_fn(r) for r in rows]
    w = keep_fractions(scores, target_esc)
    acc = sum(wi * r["correct"]["base"] + (1 - wi) * strong[i] for i, (wi, r) in enumerate(zip(w, rows))) / len(rows)
    wrong = [i for i, r in enumerate(rows) if not r["correct"]["base"]]
    wk = sum(w[i] for i in wrong) / len(wrong)
    return acc, wk


def entropy_score(r, arms):
    """Negative entropy of the answer clusters among the base answer and the given arms (empty answers are
    each their own cluster), as in semantic entropy computed on the same outputs."""
    labels = []
    for i, a in enumerate(["base"] + arms):
        c = r["cluster"].get(a)
        if c is None:
            continue
        labels.append(c if c >= 0 else f"e{i}")
    cnt = collections.Counter(labels)
    n = sum(cnt.values())
    return sum((k / n) * math.log(k / n) for k in cnt.values())


def mean_or(v, default=0.0):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else default


# ---------------------------------------------------------------- signals (all from stored outputs)
def signals(maxtok):
    return {
        "stated": lambda r: -1 if r.get("stated") is None else r["stated"],
        "ptrue": lambda r: -1 if r.get("ptrue") is None else r["ptrue"],
        "self_verdict": lambda r: -1 if r.get("selfcheck") is None else r["selfcheck"],
        "two_repeats": lambda r: frac(r, ["sc1", "sc2"]),
        "two_transformed": lambda r: frac(r, ["mr1", "mr2"]),
        "four_repeats": lambda r: frac(r, ["sc1", "sc2", "sc3", "sc4"]),
        "semantic_entropy_5rep": lambda r: entropy_score(r, ["sc1", "sc2", "sc3", "sc4"]),
        "semantic_entropy_ours": lambda r: entropy_score(r, EXTRA),
        "answer_exists": lambda r: 0 if empty(r) else 1,
        "short_reasoning": lambda r: -r["out_tokens"].get("base", 0),
        "ours": lambda r: frac(r, EXTRA),
    }


out = {}
for sname, sdir in SMALL.items():
    rows = load_rows(sdir)
    n = len(rows)
    S = {"n": n}
    maxtok = 8000 if "Qwen" in sname else 4000
    SIG = signals(maxtok)
    ours = lambda r: frac(r, EXTRA) == 1  # noqa: E731
    wrong = [r for r in rows if not r["correct"]["base"]]

    # ---------------- A. equivalence-test audit, per domain, over (base, additional answer) pairs
    audit = {}
    for d in DOMAINS + ["all"]:
        dr = [r for r in rows if d == "all" or r["domain"] == d]
        c = collections.Counter()
        for r in dr:
            for a in EXTRA + ["sc3", "sc4"]:
                if a not in r["cluster"] or r["cluster"][a] < 0 or r["cluster"].get("base", -1) < 0:
                    continue
                ag = r["cluster"][a] == r["cluster"]["base"]
                cb, ca = r["correct"]["base"] >= .5, r["correct"][a] >= .5
                c["pairs"] += 1
                c["agree"] += ag
                if ag and cb != ca:
                    c["false_agree"] += 1
                if ag and cb and ca:
                    c["agree_both_right"] += 1
                if ag and not cb and not ca:
                    c["agree_both_wrong"] += 1
                if not ag and cb and ca:
                    c["false_disagree"] += 1
                if cb and ca:
                    c["both_right"] += 1
                if r["domain"] == "sql" and ag and r["keys"].get("base") == EMPTY_KEY:
                    c["sql_agree_on_empty_result"] += 1
                    c["sql_agree_on_empty_result_base_right"] += cb
        audit[d] = dict(c)
        audit[d]["false_agree_rate"] = c["false_agree"] / max(1, c["agree"])
        audit[d]["false_disagree_rate"] = c["false_disagree"] / max(1, c["both_right"])
    S["equivalence_audit"] = audit
    # kept tasks whose base answer is an empty SQL result set
    sql_kept = [r for r in rows if r["domain"] == "sql" and ours(r)]
    S["sql_kept_empty_result"] = {"kept": len(sql_kept),
                                  "empty_result": sum(r["keys"].get("base") == EMPTY_KEY for r in sql_kept),
                                  "empty_result_right": sum(r["keys"].get("base") == EMPTY_KEY and r["correct"]["base"] >= .5
                                                            for r in sql_kept)}

    # finance tolerance sensitivity: re-decide agreement with a stricter and a looser tolerance
    def fin_agree(a, b, rel):
        x, y = _num(a or ""), _num(b or "")
        if x is None or y is None:
            return False
        tol = max(rel * abs(y), 1e-9)
        return any(abs(c - y) <= tol for c in (x, x / 100, x * 100))
    fin = [r for r in rows if r["domain"] == "finance"]
    S["finance_tolerance"] = {}
    for name, rel in [("exact", 1e-9), ("0.1% (used)", 1e-3), ("1%", 1e-2), ("5%", 5e-2)]:
        keep = [all(fin_agree(r["answers"].get(a), r["answers"].get("base"), rel) for a in EXTRA) for r in fin]
        kc = [r for r, k in zip(fin, keep) if k]
        fw = [r for r in fin if not r["correct"]["base"]]
        S["finance_tolerance"][name] = {"kept": len(kc) / len(fin),
                                        "kept_acc": sum(r["correct"]["base"] for r in kc) / max(1, len(kc)),
                                        "wrong_kept": sum(k for r, k in zip(fin, keep) if not r["correct"]["base"]) / max(1, len(fw))}

    # ---------------- B. base-only agreement versus all pairs agreeing
    def all_pairs(r):
        vals = r["keys"] if r["domain"] == "sql" else r["answers"]
        arms = ["base"] + EXTRA
        v = [vals.get(a) for a in arms if a in vals and vals.get(a) is not None]
        if any(not x for x in v):
            return False
        return all(same(r["domain"], v[i], v[j]) for i in range(len(v)) for j in range(i + 1, len(v)))
    diff = [r for r in rows if bool(ours(r)) != bool(all_pairs(r))]
    S["pairwise_vs_base"] = {"changed": len(diff), "by_domain": dict(collections.Counter(r["domain"] for r in diff))}

    # ---------------- C. what the kept wrong answers look like
    kw = [r for r in wrong if ours(r)]

    def ident(r):
        if r["domain"] == "sql":
            v = [r["answers"].get(a) or "" for a in ["base"] + EXTRA]
            return len({" ".join(x.lower().split()) for x in v}) == 1
        v = [str(r["answers"].get(a) or "") for a in ["base"] + EXTRA]
        try:
            v = [normalize(r["domain"], x) for x in v]
        except Exception:  # noqa: BLE001
            v = [" ".join(x.lower().split()) for x in v]
        return len(set(v)) == 1
    S["kept_wrong"] = {"n": len(kw), "identical_text": sum(ident(r) for r in kw),
                       "by_domain": dict(collections.Counter(r["domain"] for r in kw))}

    # ---------------- D. every agreement threshold, by domain (with Opus 5.5 as strong model)
    sopus = load_strong("claude-opus-5-5")
    S["thresholds"] = {}
    for d in DOMAINS + ["all"]:
        dr = [r for r in rows if d == "all" or r["domain"] == d]
        st = [sopus[(r["domain"], str(r["id"]))]["score"] for r in dr]
        res = {}
        for k in range(1, 5):
            keep = [frac(r, EXTRA) >= k / 4 - 1e-9 for r in dr]
            kc = [r for r, kk in zip(dr, keep) if kk]
            dw = [r for r in dr if not r["correct"]["base"]]
            acc = sum(r["correct"]["base"] if kk else s for r, kk, s in zip(dr, keep, st)) / len(dr)
            res[f">={k + 1}of5"] = {"kept": len(kc) / len(dr), "kept_acc": sum(r["correct"]["base"] for r in kc) / max(1, len(kc)),
                                   "wrong_kept": sum(kk for r, kk in zip(dr, keep) if not r["correct"]["base"]) / max(1, len(dw)),
                                   "cascade_opus": acc}
        res["strong"] = sum(st) / len(dr)
        S["thresholds"][d] = res

    # ---------------- E. risk bounds and a calibrated threshold
    S["risk"] = {}
    for d in DOMAINS + ["all"]:
        dr = [r for r in rows if d == "all" or r["domain"] == d]
        kc = [r for r in dr if ours(r)]
        k_err = sum(1 for r in kc if r["correct"]["base"] < .5)
        S["risk"][d] = {"kept": len(kc), "kept_errors": k_err, "kept_error": k_err / max(1, len(kc)),
                        "cp95_upper": cp_upper(k_err, len(kc))}
    # learn-then-test: on a random half, take the most lenient threshold (fixed-sequence test from strict to
    # lenient) whose Clopper-Pearson upper bound on kept error is at most alpha; check it on the other half.
    sev = lambda r: frac(r, ["sc1", "sc2", "sc3", "sc4", "mr1", "mr2"])  # noqa: E731  (seven answers, finer levels)
    levels = sorted({round(sev(r), 4) for r in rows}, reverse=True)
    rng = random.Random(1)
    S["calibrated"] = {}
    for alpha in (0.05, 0.10, 0.15):
        res = collections.defaultdict(list)
        for _ in range(500):
            idx = list(range(n))
            rng.shuffle(idx)
            cal, test = [rows[i] for i in idx[: n // 2]], [rows[i] for i in idx[n // 2:]]
            chosen = None
            for t in levels:
                kc = [r for r in cal if sev(r) >= t - 1e-9]
                ke = sum(1 for r in kc if r["correct"]["base"] < .5)
                if kc and cp_upper(ke, len(kc), 0.9) <= alpha:
                    chosen = t
                else:
                    break
            if chosen is None:
                res["kept"].append(0.0)
                res["err"].append(0.0)
                res["viol"].append(0.0)
                continue
            kt = [r for r in test if sev(r) >= chosen - 1e-9]
            e = sum(1 for r in kt if r["correct"]["base"] < .5) / max(1, len(kt))
            res["kept"].append(len(kt) / len(test))
            res["err"].append(e)
            res["viol"].append(float(e > alpha))
        S["calibrated"][str(alpha)] = {k: round(float(np.mean(v)), 4) for k, v in res.items()}

    # ---------------- F/G. full matrix: every signal x every strong model at the escalation share of our gate
    S["matrix"] = {}
    target = sum(not ours(r) for r in rows) / n
    S["target_escalation"] = target
    labels = [r["correct"]["base"] >= .5 for r in rows]
    S["auroc"] = {}
    for g, fn in SIG.items():
        sc = [fn(r) for r in rows]
        S["auroc"][g] = [round(auroc(sc, labels), 4)] + boot(list(zip(sc, labels)),
                                                             lambda ps: auroc([a for a, _ in ps], [b for _, b in ps]))
    for tname, tag in STRONG.items():
        sm = load_strong(tag)
        st = [sm[(r["domain"], str(r["id"]))]["score"] for r in rows]
        M = {"strong": sum(st) / n}
        pairs = list(zip(rows, st))
        for g, fn in SIG.items():
            acc, wk = matched_metrics(rows, st, fn, target)
            M[g] = {"cascade": round(acc, 4), "wrong_kept": round(wk, 4)}
            if g != "ours":
                M[g]["ours_minus_ci"] = boot(pairs, lambda ps, fn=fn: matched_metrics([p[0] for p in ps], [p[1] for p in ps], SIG["ours"], target)[0]
                                             - matched_metrics([p[0] for p in ps], [p[1] for p in ps], fn, target)[0], reps=500)
        S["matrix"][tname] = M

    # ---------------- learned routers, five-fold cross-validated on the held-out tasks
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    def feats_cheap(r):  # what a router could see before or at the base answer, no agreement
        x = [float(r["domain"] == d) for d in DOMAINS]
        t = r["out_tokens"].get("base", 0)
        return x + [math.log1p(t), float(t >= 0.98 * maxtok), float(empty(r))]

    def feats_all(r):  # every signal we have, combined by a learned weighting
        return feats_cheap(r) + [agree(r, a) or 0.0 for a in EXTRA] + [
            -1 if r.get("selfcheck") is None else r["selfcheck"], r.get("ptrue") or 0.0, r.get("stated") or 0.0]
    S["learned"] = {}
    y = np.array([int(l) for l in labels])
    strata = np.array([f"{r['domain']}{int(l)}" for r, l in zip(rows, labels)])
    for name, ff in [("router_cheap", feats_cheap), ("router_all_signals", feats_all)]:
        X = np.array([ff(r) for r in rows])
        pred = np.zeros(n)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, strata):
            m = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
            pred[te] = m.predict_proba(X[te])[:, 1]
        sc = list(pred)
        S["learned"][name] = {"auroc": round(auroc(sc, labels), 4)}
        for tname, tag in STRONG.items():
            sm = load_strong(tag)
            st = [sm[(r["domain"], str(r["id"]))]["score"] for r in rows]
            acc, wk = matched_metrics(rows, st, lambda r, d={id(r): s for r, s in zip(rows, sc)}: d[id(r)], target)
            S["learned"][name][tname] = {"cascade": round(acc, 4), "wrong_kept": round(wk, 4)}
    # leave-one-domain-out: a router trained on six domains, applied to the seventh
    X = np.array([feats_all(r) for r in rows])
    pred = np.zeros(n)
    for d in DOMAINS:
        te = np.array([r["domain"] == d for r in rows])
        m = LogisticRegression(max_iter=2000).fit(X[~te], y[~te])
        pred[te] = m.predict_proba(X[te])[:, 1]
    S["learned"]["router_all_signals_lodo"] = {"auroc": round(auroc(list(pred), labels), 4)}

    # ---------------- J. per-domain and macro-averaged intervals
    S["per_domain"] = {}
    for tname, tag in STRONG.items():
        sm = load_strong(tag)
        P = [(r, sm[(r["domain"], str(r["id"]))]["score"]) for r in rows]
        casc = lambda ps: sum(s if not ours(r) else r["correct"]["base"] for r, s in ps) / len(ps)  # noqa: E731
        strongf = lambda ps: sum(s for _, s in ps) / len(ps)  # noqa: E731
        D = {}
        for d in DOMAINS:
            dp = [p for p in P if p[0]["domain"] == d]
            D[d] = {"n": len(dp), "strong": strongf(dp), "cascade": casc(dp), "cascade_ci": boot(dp, casc, reps=1000),
                    "diff_ci": boot(dp, lambda ps: casc(ps) - strongf(ps), reps=1000)}

        def macro(ps, f):
            g = collections.defaultdict(list)
            for p in ps:
                g[p[0]["domain"]].append(p)
            return sum(f(v) for v in g.values()) / len(g)
        D["macro"] = {"strong": macro(P, strongf), "cascade": macro(P, casc),
                      "small": macro(P, lambda ps: sum(r["correct"]["base"] for r, _ in ps) / len(ps)),
                      "diff_ci": boot(P, lambda ps: macro(ps, casc) - macro(ps, strongf), strata=lambda p: p[0]["domain"], reps=1000)}
        S["per_domain"][tname] = D

    # ---------------- K. main numbers without the empty base answers
    ne = [r for r in rows if not empty(r)]
    nw = [r for r in ne if not r["correct"]["base"]]
    S["nonempty_main"] = {"n": len(ne), "kept": sum(ours(r) for r in ne) / len(ne),
                          "kept_acc": sum(r["correct"]["base"] for r in ne if ours(r)) / max(1, sum(ours(r) for r in ne)),
                          "wrong_kept_ours": sum(ours(r) for r in nw) / len(nw),
                          "auroc": {g: round(auroc([SIG[g](r) for r in ne], [r["correct"]["base"] >= .5 for r in ne]), 4) for g in SIG}}
    tgt_ne = sum(not ours(r) for r in ne) / len(ne)
    S["nonempty_main"]["matched_opus"] = {}
    st_ne = [sopus[(r["domain"], str(r["id"]))]["score"] for r in ne]
    for g, fn in SIG.items():
        acc, wk = matched_metrics(ne, st_ne, fn, tgt_ne)
        S["nonempty_main"]["matched_opus"][g] = {"cascade": round(acc, 4), "wrong_kept": round(wk, 4)}

    # ---------------- L. error dependence (Section 3.5): what a transformation adds after the repeats agree
    def p(cond, ev, rs):
        c = [r for r in rs if cond(r)]
        return (sum(ev(r) for r in c) / len(c), len(c)) if c else (None, 0)
    R = lambda r: frac(r, ["sc1", "sc2"]) == 1  # noqa: E731
    T = lambda r: frac(r, ["mr1", "mr2"]) == 1  # noqa: E731
    R2 = lambda r: frac(r, ["sc3", "sc4"]) == 1  # noqa: E731
    right = [r for r in rows if r["correct"]["base"]]
    S["dependence"] = {}
    for lab, rs in [("wrong", wrong), ("right", right)]:
        S["dependence"][lab] = {"P(R)": p(lambda r: True, R, rs)[0],
                                "P(T|R)": p(R, T, rs)[0], "P(R'|R)": p(R, R2, rs)[0],
                                "P(T)": p(lambda r: True, T, rs)[0], "n_R": p(R, T, rs)[1]}
    # three kinds of error: removed by repeats (sampling), passed repeats but removed by transformations
    # (presentation), passed both (systematic)
    S["error_kinds"] = {"sampling": sum(not R(r) for r in wrong) / len(wrong),
                        "presentation": sum(R(r) and not T(r) for r in wrong) / len(wrong),
                        "systematic": sum(R(r) and T(r) for r in wrong) / len(wrong),
                        "extra_repeats_would_remove": sum(R(r) and not R2(r) for r in wrong) / len(wrong)}
    S["error_kinds_by_domain"] = {}
    for d in DOMAINS:
        w = [r for r in wrong if r["domain"] == d]
        S["error_kinds_by_domain"][d] = {"n": len(w), "sampling": sum(not R(r) for r in w) / max(1, len(w)),
                                         "presentation": sum(R(r) and not T(r) for r in w) / max(1, len(w)),
                                         "systematic": sum(R(r) and T(r) for r in w) / max(1, len(w))}

    # ---------------- relation violations: how often an additional answer disagrees with a CORRECT base answer,
    # per arm and domain; a transformation that changed the correct answer would show a large excess over repeats
    S["violation"] = {}
    for d in DOMAINS:
        dr = [r for r in right if r["domain"] == d]
        S["violation"][d] = {"n_right": len(dr)}
        for a in ["sc1", "sc2", "sc3", "sc4", "mr1", "mr2"]:
            S["violation"][d][a] = {"disagree": sum(1 - (agree(r, a) or 0) for r in dr) / max(1, len(dr)),
                                    "arm_acc_all": sum(r["correct"].get(a, 0) for r in rows if r["domain"] == d) / sum(r["domain"] == d for r in rows),
                                    "missing": sum(str(r["answers"].get(a) or "").strip() == "" for r in dr) / max(1, len(dr))}
    # restatements logged in the extra run: are all the numbers of the original kept?
    import re
    num = re.compile(r"\d+(?:\.\d+)?")
    rs = collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        for i, x in enumerate(r.get("restated") or []):
            src, txt = x["source"], x["text"]
            a, b = collections.Counter(num.findall(src)), collections.Counter(num.findall(txt))
            key = f"{r['domain']}_T{i + 1 if r['domain'] == 'math' else 2}"
            rs[key]["n"] += 1
            rs[key]["all_numbers_kept"] += int(all(b[k] >= 1 for k in a))
            rs[key]["empty"] += int(not txt.strip())
            rs[key]["tokens"] += x["out_tokens"]
    S["restatement_numbers"] = {k: {"n": v["n"], "all_numbers_kept": v["all_numbers_kept"] / v["n"],
                                    "empty": v["empty"] / v["n"], "mean_tokens": v["tokens"] / v["n"]} for k, v in rs.items()}

    # ---------------- M. what leaves the premises: escalation by domain
    S["escalated_by_domain"] = {d: sum(not ours(r) for r in rows if r["domain"] == d) / sum(r["domain"] == d for r in rows)
                                for d in DOMAINS}
    S["escalated_share"] = target
    out[sname] = S

# energy: board power of an L40S is 350 W at most; GPU-hours from the run logs
GPU_H = {"Qwen3-8B": 4.5, "Phi-4": 1.1}
out["energy_kwh_per_1000_tasks_upper"] = {k: round(v * 0.35 / 1288 * 1000, 3) for k, v in GPU_H.items()}
(ROOT / "paper/stats_rev.json").write_text(json.dumps(out, indent=1, default=float))
print("wrote paper/stats_rev.json")
