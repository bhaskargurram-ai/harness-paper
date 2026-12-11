"""Aggregate results/ into one table: accuracy with 95% bootstrap CI, tokens, cost,
and a paired McNemar test of each condition against the harness (Holm-corrected
across domains)."""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def bootstrap_ci(xs, b=2000, seed=0):
    if not xs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(b))
    return means[int(0.025 * b)], means[int(0.975 * b)]


def mcnemar_p(a: dict, b: dict) -> float:
    """Exact two-sided McNemar on paired 0/1 scores keyed by item id."""
    ids = a.keys() & b.keys()
    n01 = sum(1 for i in ids if a[i] < 0.5 <= b[i])
    n10 = sum(1 for i in ids if b[i] < 0.5 <= a[i])
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    p = 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n
    return min(1.0, p)


def holm(pvals: dict) -> dict:
    keys = sorted(pvals, key=pvals.get)
    m, out, running = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args(argv)
    cells = defaultdict(dict)  # (domain, model, cond) -> id -> row
    for f in Path(a.results).glob("*/*.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            cond = r["condition"] + (f"-k{r['k']}" if r.get("k") else "") + (
                "" if r["ablation"] == "none" else f"-{r['ablation']}")
            cells[(r["domain"], r["model"], cond)][r["id"]] = r

    pv = {}
    for (d, m, c), rows in cells.items():
        h = cells.get((d, m, "harness"))
        if h and c != "harness":
            pv[(d, m, c)] = mcnemar_p({i: r["score"] for i, r in h.items()}, {i: r["score"] for i, r in rows.items()})
    padj = {}
    for (m, c) in {(m, c) for (_, m, c) in pv}:
        padj.update(holm({k: v for k, v in pv.items() if k[1] == m and k[2] == c}))

    print("| Domain | Model | Condition | n | Accuracy | 95% CI | Out tokens/item | $/item | p vs harness (Holm) |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for (d, m, c) in sorted(cells):
        rows = list(cells[(d, m, c)].values())
        xs = [r["score"] for r in rows]
        lo, hi = bootstrap_ci(xs)
        tok = sum(r["output_tokens"] for r in rows) / len(rows)
        usd = sum(r["cost_usd"] for r in rows) / len(rows)
        p = padj.get((d, m, c))
        print(f"| {d} | {m} | {c} | {len(rows)} | {sum(xs) / len(xs):.3f} | {lo:.3f}-{hi:.3f} | {tok:.0f} | "
              f"{usd:.4f} | {'' if p is None else f'{p:.3g}'} |")


if __name__ == "__main__":
    main()
