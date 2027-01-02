"""Numbers from the last set of model runs (data/part3, hosted answers in data/hosted_new). No model calls.

  A  1,000 further tasks (items 300 to 500 of five benchmarks) that no choice in the study was based on
  B  200 easier generated scheduling tasks
  C  the whole held-out set under a second wording of the prompt
  D  confidence scores and the other gates in runs 2 and 3, next to run 1
Writes paper/stats_review6.json. Runs that are missing or unfinished are skipped.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats_common import DOMAINS, EXTRA, ROOT, STRONG, auroc, frac, load_strong, matched_metrics  # noqa: E402

P3 = ROOT / "data/part3"
NEW = ["medicine", "sql", "finance", "planning", "math"]
B = 2000
MODELS = {"Qwen3-8B": "qwen", "Phi-4": "phi", "Gemma-3-12B": "gemma12b"}
MAIN = {"Qwen3-8B": "data/more_qwen3_8b", "Phi-4": "data/more_phi4", "Gemma-3-12B": "data/runs/gemma12b_more"}
REV = {"Qwen3-8B": ["data/runs/qwen_rev", "data/part3/qwen_seed2_rev", "data/part3/qwen_seed3_rev"],
       "Phi-4": ["data/runs/phi_rev", "data/part3/phi_seed2_rev", "data/part3/phi_seed3_rev"]}


def read(folder, domains=DOMAINS, need=0):
    rows = []
    for d in domains:
        f = Path(folder) / f"{d}.jsonl" if Path(folder).is_absolute() else ROOT / folder / f"{d}.jsonl"
        if f.exists():
            rows += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if not str(r["id"]).startswith("fresh_") or "fresh" in " ".join(domains)]
    return rows if len(rows) >= need else None


def hosted_new():
    out = {}
    for t, tag in STRONG.items():
        out[t] = {}
        for d in NEW + ["fresh_easy"]:
            for f in (ROOT / "data/hosted_new" / d).glob(f"*{tag}__cot.jsonl"):
                for l in f.read_text().splitlines():
                    r = json.loads(l)
                    out[t][("fresh_easy" if d == "fresh_easy" else r["domain"], str(r["id"]))] = float(r["score"])
    return out


def num(x):
    return -1.0 if x is None else float(x)


def vote(v):
    v = [num(x) for x in v]
    return sum(v) / len(v)


SIG = {"all five answers": lambda r: frac(r, EXTRA), "two repeats": lambda r: frac(r, ["sc1", "sc2"]),
       "two transformed": lambda r: frac(r, ["mr1", "mr2"]), "four repeats": lambda r: frac(r, ["sc1", "sc2", "sc3", "sc4"]),
       "self-verdict": lambda r: num(r.get("selfcheck")), "P(True)": lambda r: num(r.get("ptrue")),
       "stated confidence": lambda r: num(r.get("stated")),
       "four self-verdicts": lambda r: vote([r.get("selfcheck")] + r["selfcheck_more"]),
       "five stated confidences": lambda r: vote([r.get("stated")] + r["stated_more"]),
       "neutral rewordings": lambda r: frac(r, ["sc1", "sc2", "nx1", "nx2"]), "second method": lambda r: frac(r, ["alt"])}


def groups(rows):
    dom = np.array([r["domain"] for r in rows])
    return [np.where(dom == d)[0] for d in np.unique(dom)]


def ci(v, k=100, nd=1):
    return [round(k * float(np.percentile(v, 2.5)), nd), round(k * float(np.percentile(v, 97.5)), nd)]


def keep_w(s, m):
    """Share of each task kept when the m lowest scores are escalated, ties split evenly."""
    vals, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    cum = np.cumsum(cnt)
    w = np.ones(len(vals))
    j = int(np.searchsorted(cum, m - 1e-9))
    w[:j] = 0
    if j < len(vals):
        w[j] = 1 - (m - (cum[j] - cnt[j])) / cnt[j]
    return w[inv]


def gate(rows, strong, seed=0):
    """Accuracy, share kept, error among kept and cascade accuracy when all five answers must agree."""
    y = np.array([r["correct"]["base"] >= .5 for r in rows], float)
    k = np.array([frac(r, EXTRA) == 1 for r in rows], float)
    rng = np.random.default_rng(seed)
    gs = groups(rows)
    idx = [np.concatenate([g[rng.integers(0, len(g), len(g))] for g in gs]) for _ in range(B)]
    err = lambda i: ((1 - y[i]) * k[i]).sum() / max(1, k[i].sum())  # noqa: E731
    al = np.arange(len(y))
    out = {"n": len(y), "accuracy": round(100 * y.mean(), 1), "kept": round(100 * k.mean(), 1),
           "kept_error": round(100 * err(al), 1), "kept_error_ci": ci([err(i) for i in idx]),
           "wrong_kept": round(100 * float(((1 - y) * k).sum() / (1 - y).sum()), 1), "cascade": {}}
    for t, st in strong.items():
        s = [st.get((r["domain"], str(r["id"]))) for r in rows]
        if any(v is None for v in s):
            continue
        s = np.array(s)
        c = k * y + (1 - k) * s
        out["cascade"][t] = {"hosted": round(100 * s.mean(), 1), "cascade": round(100 * c.mean(), 1),
                             "difference": round(100 * (c - s).mean(), 1), "difference_ci": ci([(c - s)[i].mean() for i in idx])}
    return out


def compare(packs, names, seed=1):
    """Wrong answers kept (share of wrong base answers) and AUROC of each signal at the escalation share of the
    five-answer gate, averaged over the runs; differences to the five-answer gate with a bootstrap over tasks."""
    out = {"runs": len(packs), "signals": {}}
    ids = [(r["domain"], str(r["id"])) for r in packs[0]]
    al = []
    for p in packs:
        m = {(r["domain"], str(r["id"])): r for r in p}
        al.append(m)
    ids = [i for i in ids if all(i in m for m in al)]
    rows = [[m[i] for i in ids] for m in al]
    gs = groups(rows[0])
    rng = np.random.default_rng(seed)
    idx = [np.concatenate([g[rng.integers(0, len(g), len(g))] for g in gs]) for _ in range(B)]
    Y = [np.array([r["correct"]["base"] >= .5 for r in rs]) for rs in rows]
    S = {n: [np.array([SIG[n](r) for r in rs]) for rs in rows] for n in names}

    def wk(n, i, j):
        y, s, g = Y[j][i], S[n][j][i], S["all five answers"][j][i]
        w = keep_w(s, (g < 1).sum())
        return float((w * ~y).sum() / max(1, (~y).sum()))

    al_ = np.arange(len(ids))
    R = range(len(rows))
    ref = [np.mean([wk("all five answers", i, j) for j in R]) for i in idx]
    for n in names:
        per = [wk(n, al_, j) for j in R]
        d = [np.mean([wk(n, i, j) for j in R]) - r for i, r in zip(idx, ref)]
        out["signals"][n] = {"wrong_kept_per_run": [round(100 * x, 1) for x in per], "wrong_kept": round(100 * float(np.mean(per)), 1),
                             "minus_ours": round(100 * float(np.mean(per) - np.mean([wk("all five answers", al_, j) for j in R])), 1),
                             "minus_ours_ci": ci(d),
                             "auroc_per_run": [round(auroc(list(S[n][j]), list(map(bool, Y[j]))), 3) for j in R]}
    out["n"] = len(ids)
    return out


def rq3(rows, seed=2):
    """Base, two repeats and the transformed pair minus base, two repeats and two further repeats, at equal escalation."""
    E = np.array([r["correct"]["base"] < .5 for r in rows])
    x = np.array([frac(r, EXTRA) for r in rows])
    p = np.array([frac(r, ["sc1", "sc2", "sc3", "sc4"]) for r in rows])
    f = lambda i: float(((keep_w(x[i], (x[i] < 1).sum()) - keep_w(p[i], (x[i] < 1).sum())) * E[i]).sum() / max(1, E[i].sum()))  # noqa: E731
    rng = np.random.default_rng(seed)
    gs = groups(rows)
    bs = [f(np.concatenate([g[rng.integers(0, len(g), len(g))] for g in gs])) for _ in range(B)]
    return {"difference": round(100 * f(np.arange(len(E))), 1), "ci": ci(bs)}


def main():
    new, held = hosted_new(), {t: {k: float(r["score"]) for k, r in load_strong(tag).items()} for t, tag in STRONG.items()}
    out = {"A_new_tasks": {}, "B_easy_scheduling": {}, "C_second_prompt": {}, "D_gates_three_runs": {}}
    for m, p in MODELS.items():
        rows = read(P3 / f"{p}_new", NEW, 990)
        if rows:
            a = {"new": gate(rows, new), "earlier_same_domains": gate(read(MAIN[m], NEW), held),
                 "per_domain": {d: gate([r for r in rows if r["domain"] == d], new) for d in NEW}}
            more = read(P3 / f"{p}_new_more", NEW, 990)
            if more:
                a["rq3"] = rq3(more)
                a["rq3_earlier_same_domains"] = rq3(read(MAIN[m], NEW))
            if rows[0].get("ptrue") is not None or m != "Gemma-3-12B":
                a["signals"] = compare([rows], ["all five answers", "two repeats", "two transformed", "self-verdict", "P(True)", "stated confidence"])
            out["A_new_tasks"][m] = a
        rows = read(P3 / f"{p}_easy", ["fresh_easy"], 195)
        if rows:
            rows = [dict(r, domain="fresh_easy") for r in rows]
            out["B_easy_scheduling"][m] = gate(rows, new)
        rows = read(P3 / f"{p}_prompt2", DOMAINS, 1280)
        if rows:
            a = {"second": gate(rows, held), "first": gate(read(MAIN[m]), held)}
            more = read(P3 / f"{p}_prompt2_more", DOMAINS, 1280)
            if more:
                a["rq3"] = rq3(more)
            out["C_second_prompt"][m] = a
        packs = [x for x in (read(f, DOMAINS, 1280) for f in REV.get(m, [])) if x]
        if len(packs) > 1:
            first = {(r["domain"], str(r["id"])): r for r in read(MAIN[m])}  # run 1 keeps its confidences with the main rows
            for r in packs[0]:
                for k in ("selfcheck", "ptrue", "stated"):
                    if r.get(k) is None:
                        r[k] = first[(r["domain"], str(r["id"]))].get(k)
            out["D_gates_three_runs"][m] = compare(packs, [n for n in SIG if n != "four repeats"])
    (ROOT / "paper/stats_review6.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=None))


main()
