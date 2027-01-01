"""Limitations that stored answers can settle (no model calls). Writes paper/stats_review5.json.

  A  Sequential evaluation: the same decisions as the five-answer gate, stopping at the first disagreement.
     The order of the calls is chosen on the development split by output tokens.
  B  Agreement across small models: an agreement-based cascade over one answer each of several models, and our
     gate with one answer of the other main small model added.
  C  Empty database results counted as a disagreement, on the four added models (not used to derive the rule).
  D  Why confidence misses errors: repeated verdicts on one answer against repeated answers.
  E  Error of kept answers per domain over three runs.
  F  Answers that could not be read, by setting and domain.
"""
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats_common import DOMAINS, EMPTY_KEY, ROOT, STRONG, load_strong  # noqa: E402
from dh.probe import same  # noqa: E402

B = 2000
SR = {t: load_strong(tag) for t, tag in STRONG.items()}
GATE = ["sc1", "sc2", "mr1", "mr2"]
GPU_H = {"Qwen3-8B": 4.5, "Phi-4": 1.1}
MAIN = {"Qwen3-8B": "data/more_qwen3_8b", "Phi-4": "data/more_phi4"}
SEEDS = {"Qwen3-8B": ["data/more_qwen3_8b", "data/runs/qwen_seed2", "data/runs/qwen_seed3"],
         "Phi-4": ["data/more_phi4", "data/runs/phi_seed2", "data/runs/phi_seed3"],
         "Llama-3.2-3B": ["data/runs/llama3b", "data/runs/llama3b_seed2", "data/runs/llama3b_seed3"],
         "Llama-3.1-8B": ["data/runs/llama8b", "data/runs/llama8b_seed2", "data/runs/llama8b_seed3"],
         "Gemma-3-12B": ["data/runs/gemma12b", "data/runs/gemma12b_seed2", "data/runs/gemma12b_seed3"],
         "Qwen3-30B-A3B": ["data/runs/qwen30b", "data/runs/qwen30b_seed2", "data/runs/qwen30b_seed3"]}


def read(folder):
    rows = {}
    for d in DOMAINS:
        for l in (ROOT / folder / f"{d}.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if not str(r["id"]).startswith("fresh_"):
                    rows[(r["domain"], str(r["id"]))] = r
    return rows


def ok(r, a):
    c = r["cluster"]
    return True if a not in c else c[a] >= 0 and c[a] == c.get("base", -1)


def base_ok(r):
    return r["cluster"].get("base", -1) >= 0


def gate(r):
    return base_ok(r) and all(ok(r, a) for a in GATE)


def val(r, a="base"):
    return r["keys"][a] if r["domain"] in ("sql", "code") else r["answers"][a]


def restate(r, arm):
    rs = r.get("restated") or []
    if r["domain"] == "math" and arm in ("mr1", "mr2"):
        i = int(arm[-1]) - 1
        return rs[i]["out_tokens"] if i < len(rs) else 0
    if r["domain"] == "sql" and arm == "mr2":
        return rs[0]["out_tokens"] if rs else 0
    return 0


def tok(r, a):
    return (r["out_tokens"].get(a, 0) or 0) + restate(r, a)


def seq(r, order):
    """Calls and output tokens when evaluation stops at the first disagreement."""
    t, n = tok(r, "base"), 1
    if not base_ok(r):
        return n, t
    for a in order:
        if a not in r["cluster"]:
            continue
        t, n = t + tok(r, a), n + 1
        if not ok(r, a):
            break
    return n, t


def strat(keys, rng):
    by = {}
    for i, k in enumerate(keys):
        by.setdefault(k[0], []).append(i)
    return np.concatenate([rng.choice(v, len(v)) for v in by.values()])


def ci(v, nd=4):
    return [round(float(x), nd) for x in np.percentile(v, [2.5, 97.5])]


out = {}
# ---------------------------------------------------------------- A sequential evaluation
A = {}
orders = {"repeats first": ["sc1", "sc2", "mr1", "mr2"], "transformed first": ["mr1", "mr2", "sc1", "sc2"],
          "alternating, transformed first": ["mr1", "sc1", "mr2", "sc2"]}
for m, dev in [("Qwen3-8B", "data/runs/dev_qwen"), ("Phi-4", "data/runs/dev_phi")]:
    dv = list(read(dev).values())
    devtok = {o: sum(seq(r, v)[1] for r in dv) / sum(tok(r, "base") + sum(tok(r, a) for a in GATE) for r in dv)
              for o, v in orders.items()}
    pick = min(devtok, key=devtok.get)
    rows = read(MAIN[m]); K = list(rows); R = [rows[k] for k in K]; n = len(K)
    full = np.array([tok(r, "base") + sum(tok(r, a) for a in GATE) for r in R], float)
    sec = GPU_H[m] * 3600 / full.sum()
    keep = np.array([gate(r) for r in R])
    res = {"dev_token_share": devtok, "order": pick}
    for o, v in orders.items():
        s = [seq(r, v) for r in R]
        t = np.array([x[1] for x in s], float)
        g = t.sum() * sec / 3600 / n * 1000
        c = {"calls": float(np.mean([x[0] for x in s])), "token_share": float(t.sum() / full.sum()), "gpu_h_per_1000": g}
        for st in STRONG:
            h = np.array([SR[st][k]["cost_usd"] for k in K])
            esc, allh = h[~keep].sum() / n * 1000, h.sum() / n * 1000
            c[st] = {"ratio_l40s": (g * 1.09 + esc) / allh, "ratio_a100": (g * 1.59 + esc) / allh,
                     "ratio_h100": (g * 3.49 + esc) / allh, "break_even": (allh - esc) / g,
                     "ratio_five_l40s": (GPU_H[m] / n * 1000 * 1.09 + esc) / allh,
                     "ratio_electricity": (g * .35 * .15 + esc) / allh}
        res[o] = c
    A[m] = res
out["A_sequential"] = A

# ---------------------------------------------------------------- B agreement across models
runs = {m: [read(f) for f in fs] for m, fs in SEEDS.items()}
BB = {}


def eqv(r, q):
    return base_ok(r) and base_ok(q) and same(r["domain"], val(r), val(q))


def report(keep, corr, K, gatekeep=None):
    w = corr < .5
    o = {"kept": float(keep.mean()), "kept_error": float(1 - corr[keep].mean()), "wrong_kept": float(keep[w].mean())}
    for st in STRONG:
        s = np.array([SR[st][k]["score"] for k in K])
        o["cascade_" + st] = float(np.where(keep, corr, s).mean())
        o["strong_" + st] = float(s.mean())
    return o


eqcache = {}
for m, o in [("Qwen3-8B", "Phi-4"), ("Phi-4", "Qwen3-8B")]:
    K = list(runs[m][0]); res = {}
    acc = {}
    third = ["Gemma-3-12B", "Llama-3.1-8B"]
    for i in range(3):
        R = [runs[m][i][k] for k in K]; corr = np.array([r["correct"]["base"] for r in R], float)
        e = {x: np.array([eqv(r, runs[x][i][k]) for k, r in zip(K, R)]) for x in [o] + third}
        g = np.array([gate(r) for r in R])
        two = np.array([base_ok(r) and ok(r, "mr1") and ok(r, "mr2") for r in R])
        V = {"our gate": g, f"one answer each, with {o}": e[o],
             f"one answer each, with {o} and {third[0]}": e[o] & e[third[0]],
             f"one answer each, with {o} and {third[1]}": e[o] & e[third[1]],
             f"two transformed plus {o}": two & e[o], f"our gate plus {o}": g & e[o]}
        for name, kv in V.items():
            acc.setdefault(name, []).append((kv, corr))
    for name, L in acc.items():
        per = [report(kv, c, K) for kv, c in L]
        res[name] = {"mean": {q: round(float(np.mean([p[q] for p in per])), 4) for q in per[0]},
                     "runs": [{q: round(v, 4) for q, v in p.items()} for p in per]}
    # paired bootstrap, mean of three runs
    rng = np.random.default_rng(5); dif = {}
    ref = acc["our gate"]
    for name, L in acc.items():
        if name == "our gate":
            continue
        d1, d2 = [], {st: [] for st in STRONG}
        S = {st: np.array([SR[st][k]["score"] for k in K]) for st in STRONG}
        for _ in range(B):
            ix = strat(K, rng)
            f = lambda Q: np.mean([1 - c[ix][kv[ix]].mean() for kv, c in Q])  # noqa: E731
            d1.append(f(L) - f(ref))
            for st in STRONG:
                h = lambda Q: np.mean([np.where(kv[ix], c[ix], S[st][ix]).mean() for kv, c in Q])  # noqa: E731
                d2[st].append(h(L) - h(ref))
        dif[name] = {"kept_error_diff": ci(d1), **{"cascade_diff_" + st: ci(v) for st, v in d2.items()}}
    res["vs_our_gate"] = dif
    dom = {}
    for d in DOMAINS:
        ix = np.array([k[0] == d for k in K])
        dom[d] = {nm: [int(sum(kv[ix].sum() for kv, _ in acc[nm])), int(sum((kv & (c < .5))[ix].sum() for kv, c in acc[nm]))]
                  for nm in ("our gate", f"our gate plus {o}")}
    res["by_domain_kept_wrong_three_runs"] = dom
    BB[m] = res
out["B_across_models"] = BB

# ---------------------------------------------------------------- C empty database results
C = {}
for m in SEEDS:
    tot = np.zeros(4, int); rr = []
    for run in runs[m]:
        R = [r for k, r in run.items() if k[0] == "sql"]
        E = [r for r in R if gate(r) and val(r) == EMPTY_KEY]
        tot += [len(E), sum(r["correct"]["base"] < .5 for r in E), sum(gate(r) for r in R),
                sum(gate(r) and r["correct"]["base"] < .5 for r in R)]
        allr = list(run.values()); w = [r for r in allr if r["correct"]["base"] < .5]
        rr.append([np.mean([gate(r) for r in w]), np.mean([gate(r) and not (r["domain"] == "sql" and val(r) == EMPTY_KEY) for r in w])])
    C[m] = {"kept_empty": int(tot[0]), "of_these_wrong": int(tot[1]), "kept_sql": int(tot[2]), "kept_sql_wrong": int(tot[3]),
            "wrong_kept_without_with_rule": [round(float(x), 4) for x in np.mean(rr, 0)]}
out["C_empty_rule"] = C

# ---------------------------------------------------------------- D mechanism
Dm = {}
for m, f in [("Qwen3-8B", "data/runs/qwen_rev"), ("Phi-4", "data/runs/phi_rev")]:
    R = [r for r in read(f).values() if base_ok(r)]
    v = lambda r: [r["selfcheck"]] + list(r["selfcheck_more"])  # noqa: E731
    o = {}
    for nm, sel in [("wrong", [r for r in R if r["correct"]["base"] < .5]), ("right", [r for r in R if r["correct"]["base"] >= .5])]:
        o[nm] = {"n": len(sel), "four_verdicts_all_accept": round(np.mean([all(str(x) == "1" for x in v(r)) for r in sel]), 4),
                 "first_verdict_accepts": round(np.mean([str(r["selfcheck"]) == "1" for r in sel]), 4),
                 "verdicts_differ": round(np.mean([len({str(x) for x in v(r)}) > 1 for r in sel]), 4),
                 "three_further_answers_agree": round(np.mean([ok(r, "sc1") and ok(r, "sc2") and ok(r, "mr1") for r in sel]), 4),
                 "answers_all_agree": round(np.mean([gate(r) for r in sel]), 4)}
        acc4 = [r for r in sel if all(str(x) == "1" for x in v(r))]
        o[nm]["answers_differ_given_four_accept"] = round(np.mean([not gate(r) for r in acc4]), 4); o[nm]["n_four_accept"] = len(acc4)
    Dm[m] = o
out["D_mechanism"] = Dm

# ---------------------------------------------------------------- E per-domain risk, three runs
E_ = {}
rng = np.random.default_rng(7)
for m in SEEDS:
    o = {}
    for d in DOMAINS:
        K = [k for k in runs[m][0] if k[0] == d]
        g = np.array([[gate(run[k]) for k in K] for run in runs[m]]); w = np.array([[run[k]["correct"]["base"] < .5 for k in K] for run in runs[m]])
        bs = []
        for _ in range(B):
            ix = rng.integers(0, len(K), len(K)); kk = g[:, ix].sum()
            bs.append((g & w)[:, ix].sum() / kk if kk else np.nan)
        o[d] = {"kept": g.sum(1).tolist(), "wrong": (g & w).sum(1).tolist(), "kept_error": round(float((g & w).sum() / max(1, g.sum())), 4),
                "ci": ci([b for b in bs if b == b]) if g.sum() else None, "tasks_kept_once": int(g.any(0).sum())}
    E_[m] = o
out["E_domain_risk"] = E_

out["F_unreadable_base"] = {m: {d: [sum(not base_ok(r) for k, r in run.items() if k[0] == d) for run in runs[m]] for d in DOMAINS} for m in SEEDS}
(ROOT / "paper/stats_review5.json").write_text(json.dumps(out, indent=1))
