"""Helpers shared by the revision statistics scripts (loading stored rows, agreement, AUROC, bootstrap,
Clopper-Pearson bounds, matched-escalation metrics)."""
import collections
import hashlib
import json
import math
import random
import sys
from pathlib import Path

from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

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


