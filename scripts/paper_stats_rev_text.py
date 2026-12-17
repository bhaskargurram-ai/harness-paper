"""Analyses that need the task texts (not stored in the repository: GPQA asks that its questions not be posted
in plain text). The probe writes them next to its results as items.jsonl; pass that file:
  python scripts/paper_stats_rev_text.py /path/to/items.jsonl   -> paper/stats_rev_text.json

Covers: a task-length heuristic, a text router (TF-IDF + logistic regression, five-fold cross-validated and
leave-one-domain-out), relation-validity checks on the task texts (position-dependent options in multiple-choice
questions, order-dependent financial questions, feasibility of the gold slot after each scheduling
transformation), and the escalation share of patient vignettes.
"""
import collections
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dh.probe import _mcq_parts, _planning_order, _planning_time  # noqa: E402
from dh.scorers import _calendar  # noqa: E402

SMALL = {"Qwen3-8B": "data/more_qwen3_8b", "Phi-4": "data/more_phi4"}
STRONG = {"Haiku 5.5": "claude-haiku-5-5", "GPT-6.1 Sol": "gpt-6.1-sol", "Opus 5.5": "claude-opus-5-5"}
DOMAINS = ["medicine", "science", "sql", "finance", "planning", "math", "law"]
EXTRA = ["sc1", "sc2", "mr1", "mr2"]

items = {}
for l in open(sys.argv[1]):
    x = json.loads(l)
    items[(x["domain"], str(x["id"]))] = x


def agree(r, a):
    c = r["cluster"]
    return None if a not in c else float(c[a] >= 0 and c[a] == c.get("base", -1))


def frac(r, arms):
    v = [agree(r, a) for a in arms]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else 0.0


def auroc(scores, labels):
    pos, neg = collections.Counter(), collections.Counter()
    for s, y in zip(scores, labels):
        (pos if y else neg)[s] += 1
    npos, nneg = sum(pos.values()), sum(neg.values())
    wins, below = 0.0, 0
    for v in sorted(set(pos) | set(neg)):
        wins += pos[v] * (below + 0.5 * neg[v])
        below += neg[v]
    return wins / (npos * nneg)


def keep_fractions(scores, target):
    n, m = len(scores), target * len(scores)
    w, done = [1.0] * n, 0.0
    for v in sorted(set(scores)):
        idx = [i for i, s in enumerate(scores) if s == v]
        if done + len(idx) <= m + 1e-9:
            for i in idx:
                w[i] = 0.0
            done += len(idx)
        else:
            for i in idx:
                w[i] = 1.0 - (m - done) / len(idx)
            break
    return w


def matched(rows, st, scores, target):
    w = keep_fractions(scores, target)
    acc = sum(wi * r["correct"]["base"] + (1 - wi) * s for wi, r, s in zip(w, rows, st)) / len(rows)
    wrong = [i for i, r in enumerate(rows) if not r["correct"]["base"]]
    return round(acc, 4), round(sum(w[i] for i in wrong) / len(wrong), 4)


out = {}
# ---------------- relation validity on the task texts
POS = re.compile(r"\b(all of the above|none of the above|all of these|none of these|both of the above|neither of the above|"
                 r"both [a-d]|[a-d] and [a-d]|options? [a-d]|choices? [a-d]|above|below)\b", re.I)
v = {}
for d in ("medicine", "science"):
    xs = [x for x in items.values() if x["domain"] == d]
    v[d] = {"n": len(xs), "position_dependent_options": sum(
        1 for x in xs if (p := _mcq_parts(x["prompt"])) and any(POS.search(o) for o in p[1]))}
ORD = re.compile(r"\b(first row|last row|top row|bottom row|previous row|next row|row above|row below|preceding row|"
                 r"following row|first line|last line)\b", re.I)
fin = [x for x in items.values() if x["domain"] == "finance"]
v["finance"] = {"n": len(fin), "order_dependent_questions": sum(
    1 for x in fin if ORD.search((re.search(r"Question: (.*)", x["prompt"]) or re.search(r"(.*)$", x["prompt"])).group(1)))}


def hm(t):
    return int(t.split(":")[0]) * 60 + int(t.split(":")[1])


def feasible(prompt, slot):
    """Is the slot inside the work hours, on an allowed day, and free in every participant's calendar?"""
    d, s, e = slot
    m = re.search(r"work hours of (\d+:\d+) to (\d+:\d+) on (.*?)\. ", prompt)
    days = re.findall(r"Monday|Tuesday|Wednesday|Thursday|Friday", m.group(3))
    ok = hm(m.group(1)) <= s and e <= hm(m.group(2)) and d in days
    for line in prompt.split("existing schedules")[1].split("\n"):
        for seg in re.split(r",\s*(?=(?:Monday|Tuesday|Wednesday|Thursday|Friday))", line):
            dm = re.search(r"Monday|Tuesday|Wednesday|Thursday|Friday", seg)
            if dm and dm.group(0) == d:
                ok &= all(not (hm(a) < e and s < hm(b)) for a, b in re.findall(r"(\d+:\d+) to (\d+:\d+)", seg))
    return ok


W = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
pl = [x for x in items.values() if x["domain"] == "planning"]
c = collections.Counter()
for x in pl:
    g = _calendar(x["gold"])
    c["original"] += feasible(x["prompt"], g)
    c["T1_time_shift"] += feasible(_planning_time(x["prompt"])[0], (g[0], g[1] + 60, g[2] + 60))
    shifted = "Friday" not in x["prompt"]
    c["T2_order_dayshift"] += feasible(_planning_order(x["prompt"])[0], (W[W.index(g[0]) + 1], g[1], g[2]) if shifted else g)
    c["T2_day_shift_applied"] += shifted
v["planning"] = {"n": len(pl), "gold_feasible": dict(c)}
out["validity"] = v

# ---------------- task length heuristic and text routers
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from scipy.sparse import hstack, csr_matrix  # noqa: E402

for sname, sdir in SMALL.items():
    rows = []
    for d in DOMAINS:
        rows += [json.loads(l) for l in (ROOT / sdir / f"{d}.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if (r["domain"], str(r["id"])) in items]
    n = len(rows)
    labels = [r["correct"]["base"] >= .5 for r in rows]
    y = np.array([int(l) for l in labels])
    texts = [items[(r["domain"], str(r["id"]))]["prompt"] for r in rows]
    target = sum(frac(r, EXTRA) < 1 for r in rows) / n
    S = {"n": n}
    length = [-len(t) for t in texts]  # shorter tasks kept first
    S["task_length"] = {"auroc": round(auroc(length, labels), 4)}
    dom = csr_matrix(np.array([[float(r["domain"] == d) for d in DOMAINS] for r in rows]))
    strata = np.array([f"{r['domain']}{int(l)}" for r, l in zip(rows, labels)])
    preds = {}
    for name, use_dom in [("text_router", True)]:
        pred = np.zeros(n)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(n), strata):
            vec = TfidfVectorizer(min_df=2, max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
            Xtr = hstack([vec.fit_transform([texts[i] for i in tr]), dom[tr]]).tocsr()
            Xte = hstack([vec.transform([texts[i] for i in te]), dom[te]]).tocsr()
            m = LogisticRegression(max_iter=3000, C=1.0).fit(Xtr, y[tr])
            pred[te] = m.predict_proba(Xte)[:, 1]
        preds[name] = list(pred)
        S[name] = {"auroc": round(auroc(list(pred), labels), 4)}
    # leave one domain out: no labels from the target domain
    pred = np.zeros(n)
    for d in DOMAINS:
        te = np.array([r["domain"] == d for r in rows])
        vec = TfidfVectorizer(min_df=2, max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
        Xtr = vec.fit_transform([t for t, k in zip(texts, te) if not k])
        Xte = vec.transform([t for t, k in zip(texts, te) if k])
        m = LogisticRegression(max_iter=3000).fit(Xtr, y[~te])
        pred[te] = m.predict_proba(Xte)[:, 1]
    preds["text_router_lodo"] = list(pred)
    S["text_router_lodo"] = {"auroc": round(auroc(list(pred), labels), 4)}
    for tname, tag in STRONG.items():
        sm = {}
        for l in (ROOT / "data/heldout_strong" / f"{tag}__cot.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                sm[(r["domain"], str(r["id"]))] = r["score"]
        st = [sm[(r["domain"], str(r["id"]))] for r in rows]
        S["task_length"][tname] = matched(rows, st, length, target)
        for k, p in preds.items():
            S[k][tname] = matched(rows, st, p, target)
        S.setdefault("ours", {})[tname] = matched(rows, st, [frac(r, EXTRA) for r in rows], target)
    # privacy: patient vignettes (every MedQA task) that leave the premises
    med = [r for r in rows if r["domain"] == "medicine"]
    S["medicine_escalated"] = sum(frac(r, EXTRA) < 1 for r in med) / len(med)
    out[sname] = S

(ROOT / "paper/stats_rev_text.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1)[:3000])
