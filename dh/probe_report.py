"""Compare the second looks collected by dh.probe.

  python -m dh.probe_report --results probe

For every domain and pooled: accuracy of each arm, how well each agreement signal separates the
base answer's errors from its correct answers (AUROC; 0.5 = useless), how often the signal says
"fine" on a wrong answer, and the accuracy of three-way votes built from different arms.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def auroc(scores, labels):
    """P(score of a correct item > score of a wrong item), ties count half."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def agree(row, arm):
    c = row["cluster"]
    if arm not in c:
        return None
    return float(c[arm] >= 0 and c[arm] == c.get("base", -1))


def vote(row, arms):
    """Answer cluster with the most votes among the arms (ties go to the earliest arm). Returns correctness."""
    c = row["cluster"]
    present = [a for a in arms if a in c and c[a] >= 0]
    if not present:
        return 0.0
    counts = collections.Counter(c[a] for a in present)
    best = max(counts.values())
    pick = next(a for a in present if counts[c[a]] == best)
    return row["correct"][pick]


SIGNALS = {
    "same prompt x2 (SC)": lambda r: _sum(r, ["sc1", "sc2"]),
    "transformed x2 (MR)": lambda r: _sum(r, ["mr1", "mr2"]),
    "other route (ALT)": lambda r: agree(r, "alt"),
    "MR1 + ALT": lambda r: _sum(r, ["mr1", "alt"]),
    "MR x2 + ALT": lambda r: _sum(r, ["mr1", "mr2", "alt"]),
    "SC x2 + MR x2 + ALT": lambda r: _sum(r, ["sc1", "sc2", "mr1", "mr2", "alt"]),
    "self-check verdict": lambda r: r.get("selfcheck"),
    "P(yes), no reasoning": lambda r: r.get("ptrue"),
}
VOTES = {
    "base alone": ["base"],
    "base + SC x2": ["base", "sc1", "sc2"],
    "base + MR x2": ["base", "mr1", "mr2"],
    "base + MR1 + ALT": ["base", "mr1", "alt"],
    "base + MR x2 + ALT + SC1": ["base", "mr1", "mr2", "alt", "sc1"],
    "base + SC x2 + MR x2": ["base", "sc1", "sc2", "mr1", "mr2"],
}


def _sum(row, arms):
    vals = [agree(row, a) for a in arms]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def table(rows, title):
    n = len(rows)
    lines = [f"\n== {title}  (n={n}) =="]
    arms = ["base", "sc1", "sc2", "mr1", "mr2", "alt"]
    acc = {a: [r["correct"][a] for r in rows if a in r["correct"]] for a in arms}
    lines.append("accuracy by arm:   " + "  ".join(f"{a} {sum(v) / len(v):.2f}" for a, v in acc.items() if v))
    lines.append("agrees with base:  " + "  ".join(
        f"{a} {sum(x for x in (agree(r, a) for r in rows) if x is not None) / max(1, sum(agree(r, a) is not None for r in rows)):.2f}"
        for a in arms[1:] if any(agree(r, a) is not None for r in rows)))
    y = [r["correct"]["base"] for r in rows]
    lines.append(f"{'signal':<24}{'AUROC':>7}{'wrong but fully agreed':>24}{'right but flagged':>19}")
    for name, fn in SIGNALS.items():
        pairs = [(fn(r), yy) for r, yy in zip(rows, y) if fn(r) is not None]
        if len(pairs) < 5:
            continue
        s, yy = zip(*pairs)
        a = auroc(s, yy)
        top = max(s) if name != "P(yes), no reasoning" else 0.5
        full = (lambda v: v >= top) if name != "P(yes), no reasoning" else (lambda v: v >= 0.5)
        wrong = [v for v, c in pairs if not c]
        right = [v for v, c in pairs if c]
        miss = sum(full(v) for v in wrong) / len(wrong) if wrong else float("nan")
        false_alarm = sum(not full(v) for v in right) / len(right) if right else float("nan")
        lines.append(f"{name:<24}{(f'{a:.3f}' if a is not None else 'n/a'):>7}{miss:>24.2f}{false_alarm:>19.2f}")
    lines.append("votes:  " + "  ".join(f"[{k}] {sum(vote(r, v) for r in rows) / n:.3f}" for k, v in VOTES.items()))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="probe")
    a = ap.parse_args(argv)
    allrows = []
    for p in sorted(Path(a.results).glob("*.jsonl")):
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        rows = [r for r in rows if "base" in r.get("correct", {})]
        if rows:
            print(table(rows, p.stem))
            allrows += rows
    if allrows:
        print(table(allrows, "ALL DOMAINS"))


if __name__ == "__main__":
    main()
