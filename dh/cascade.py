"""Agreement-gated cascade, evaluated offline.

The small model answers each task several times (the original prompt, repeats of it, and
transformed versions mapped back; collected by dh.probe). If the answers agree, the small
model's answer is kept. If they do not, the task goes to the strong model, whose answers come
from an ordinary dh.run results file. Because the strong model answers the task fresh, both
models are run once on every item and any gate can be scored afterwards by joining on item id.

  python -m dh.cascade --small probe --strong results/*/anthropic_claude-haiku-5-5__cot.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import random
from pathlib import Path

from .probe_report import _sum, vote

EXTRA = ["sc1", "sc2", "mr1", "mr2"]
GATES = {
    "all 5 agree": lambda r: _sum(r, EXTRA) == 1,
    "at least 4 of 5 agree": lambda r: (_sum(r, EXTRA) or 0) >= 0.75,
    "3 agree (same prompt)": lambda r: _sum(r, ["sc1", "sc2"]) == 1,
    "3 agree (transformed)": lambda r: _sum(r, ["mr1", "mr2"]) == 1,
    "self-verdict says correct": lambda r: r.get("selfcheck") == 1,
}


def join(small_dir: str, strong_files: list[str]):
    strong = {}
    for p in strong_files:
        for l in Path(p).read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                strong[(r["domain"], str(r["id"]))] = r
    pairs = []
    for p in sorted(glob.glob(str(Path(small_dir) / "*.jsonl"))):
        for l in Path(p).read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                s = strong.get((r["domain"], str(r["id"])))
                if s is not None and "base" in r.get("correct", {}):
                    pairs.append((r, s))
    return pairs


def evaluate(pairs, gate) -> dict:
    """Accuracy of the cascade, the share of items sent to the strong model, and the accuracy
    random escalation would reach at that same share."""
    n = len(pairs)
    sent = [not gate(r) for r, _ in pairs]
    rate = sum(sent) / n
    small = sum(r["correct"]["base"] for r, _ in pairs) / n
    strong = sum(s["score"] for _, s in pairs) / n
    acc = sum(s["score"] if e else r["correct"]["base"] for (r, s), e in zip(pairs, sent)) / n
    return {"n": n, "escalated": rate, "accuracy": acc, "random_same_rate": (1 - rate) * small + rate * strong,
            "small_alone": small, "strong_alone": strong,
            "kept_accuracy": (sum(r["correct"]["base"] for (r, _), e in zip(pairs, sent) if not e)
                              / max(1, n - sum(sent)))}


def interval(pairs, gate, key="accuracy", reps=2000, seed=0):
    rng = random.Random(seed)
    vals = sorted(evaluate(rng.choices(pairs, k=len(pairs)), gate)[key] for _ in range(reps))
    return vals[int(0.025 * reps)], vals[int(0.975 * reps)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", required=True, help="folder of dh.probe results for the small model")
    ap.add_argument("--strong", required=True, nargs="+", help="dh.run result files for the strong model")
    a = ap.parse_args(argv)
    pairs = join(a.small, a.strong)
    if not pairs:
        raise SystemExit("no items in common")
    base = evaluate(pairs, lambda r: True)
    print(f"items in common: {len(pairs)}")
    print(f"small model alone {base['small_alone']:.3f}   small model, vote of 5 "
          f"{sum(vote(r, ['base'] + EXTRA) for r, _ in pairs) / len(pairs):.3f}   strong model alone "
          f"{base['strong_alone']:.3f}   best possible "
          f"{sum(max(r['correct']['base'], s['score']) for r, s in pairs) / len(pairs):.3f}")
    print(f"{'gate':<28}{'sent to strong':>15}{'accuracy':>10}{'95% range':>16}{'random, same share':>20}{'kept answers right':>20}")
    for name, gate in GATES.items():
        e = evaluate(pairs, gate)
        lo, hi = interval(pairs, gate)
        print(f"{name:<28}{e['escalated']:>15.2f}{e['accuracy']:>10.3f}{f'{lo:.3f}-{hi:.3f}':>16}"
              f"{e['random_same_rate']:>20.3f}{e['kept_accuracy']:>20.3f}")
    print("\nby domain, gate 'all 5 agree':")
    for d in sorted({r["domain"] for r, _ in pairs}):
        e = evaluate([p for p in pairs if p[0]["domain"] == d], GATES["all 5 agree"])
        print(f"  {d:<10} n={e['n']:<4} small {e['small_alone']:.2f}  strong {e['strong_alone']:.2f}  "
              f"cascade {e['accuracy']:.2f}  sent {e['escalated']:.2f}")


if __name__ == "__main__":
    main()
