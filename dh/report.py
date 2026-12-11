"""Compact health report for a results folder: one line per (domain, model, condition)
with the numbers needed to spot a broken run, plus spend so far and a cost projection.

  python -m dh.report --results results_smoke --out smoke_report.md
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    cells = defaultdict(list)
    for f in sorted(Path(a.results).glob("*/*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                cells[(r["domain"], r["model"].split(":")[-1].split("@")[0], r["condition"])].append(r)

    out = ["| domain | model | cond | n | acc | empty | score_err | check_pass | attempts | escalated | "
           "in_tok | out_tok | calls | $/item | sec/item |", "|" + " --- |" * 15]
    mean = lambda rows, k: sum((r.get(k) or 0) for r in rows) / len(rows)  # noqa: E731
    total = 0.0
    per = {}
    for (d, m, c), rows in sorted(cells.items()):
        n = len(rows)
        ver = [r["verified"] for r in rows if r.get("verified") is not None]
        total += sum(r["cost_usd"] for r in rows)
        per.setdefault((m, c), []).extend(r["cost_usd"] for r in rows)
        out.append(f"| {d} | {m} | {c} | {n} | {mean(rows, 'score'):.2f} | "
                   f"{sum(1 for r in rows if not (r.get('answer') or '').strip())} | "
                   f"{sum(1 for r in rows if r.get('score_error'))} | "
                   f"{'' if not ver else f'{sum(ver) / len(ver):.2f}'} | {mean(rows, 'attempts'):.2f} | "
                   f"{sum(1 for r in rows if r.get('escalated'))} | {mean(rows, 'input_tokens'):.0f} | "
                   f"{mean(rows, 'output_tokens'):.0f} | {mean(rows, 'calls'):.1f} | {mean(rows, 'cost_usd'):.4f} | "
                   f"{mean(rows, 'seconds'):.0f} |")
    out.append(f"\nSpent so far: ${total:.2f}\n")
    out.append("Mean $/item by model and condition (all domains):")
    avg = {k: sum(v) / len(v) for k, v in per.items()}
    for (m, c), v in sorted(avg.items()):
        out.append(f"- {m} {c}: ${v:.4f}")
    errs = sorted({(d, m, c, r["score_error"][:160]) for (d, m, c), rows in cells.items()
                   for r in rows if r.get("score_error")})
    if errs:
        out.append("\nScoring errors (first of each kind):")
        out += [f"- {d} {m} {c}: {e}" for d, m, c, e in errs[:20]]
    text = "\n".join(out)
    print(text)
    if a.out:
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
