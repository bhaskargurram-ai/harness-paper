"""Pre-check before any paid run: every dataset loads, every scorer runs, every model answers.

  python -m dh.preflight --models anthropic:claude-haiku-5-5 openai:gpt-6.1-sol

Costs a fraction of a cent (one short call per model). Exits non-zero if anything fails.
"""
from __future__ import annotations

import argparse
import sys
import traceback

from .cards import load_card
from .datasets import DOMAINS, load
from .models import make_model
from .scorers import score


def check_domain(d: str, n: int) -> str:
    items = load(d, n)
    assert items, "no items loaded"
    load_card(d)
    ids = [it.id for it in items]
    assert len(set(ids)) == len(ids), "duplicate item ids"
    note = ""
    if d == "code":
        # The reference solutions must pass the hidden tests, or the scorer is broken.
        he = [it for it in items if not it.id.startswith("Mbpp/")][:3]
        mb = [it for it in items if it.id.startswith("Mbpp/")][:3]
        got = [score(it, it.meta["canonical"])["score"] for it in he + mb]
        assert all(g == 1.0 for g in got), f"reference solutions fail hidden tests: {got}"
        assert score(items[0], "def nothing():\n    pass")["score"] == 0.0, "wrong code scored as correct"
        note = "reference solutions pass hidden tests"
    elif d == "ifeval":
        s = score(items[0], "ok")
        assert "score" in s
        note = "constraint checker runs"
    else:
        got = [score(it, it.gold)["score"] for it in items[:5]]
        assert all(g == 1.0 for g in got), f"gold answers do not score 1.0: {got}"
        assert score(items[0], "zzz-not-an-answer")["score"] == 0.0, "nonsense scored as correct"
        note = "gold scores 1.0, nonsense scores 0.0"
    return f"{len(items)} items, {note}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--domains", nargs="*", default=DOMAINS)
    a = ap.parse_args(argv)
    failed = []
    for d in a.domains:
        try:
            print(f"OK   {d:9s} {check_domain(d, a.n)}", flush=True)
        except Exception:  # noqa: BLE001 - report every failure, then exit non-zero
            failed.append(d)
            print(f"FAIL {d}\n{traceback.format_exc()}", flush=True)
    for spec in a.models:
        try:
            r = make_model(spec).chat("You are a connection test.",
                                      [{"role": "user", "content": "Reply with the single word OK."}], 2000)
            assert r.text.strip(), "empty reply"
            print(f"OK   {spec} replied {r.text.strip()[:20]!r} ({r.input_tokens} in, {r.output_tokens} out)", flush=True)
            # One full harness item with a real tool call, so a broken tool loop shows up here for cents.
            from .datasets import Item
            from .harness import Harness, Options
            res = Harness(make_model(spec), load_card("finance"), Options(use_verifier=False, use_planner=False,
                                                                     strategy="plan_act")).run(
                Item("pre", "finance", "Revenue was 1234567 in 2020 and 2345678 in 2021. "
                     "What was the percent change in revenue? Compute it with the python tool, not in your head.", "90.0", {}, {}))
            used = sum(1 for t in res.trace if t["step"] == "tool")
            assert used, "the model did not call the python tool"
            assert score(Item("pre", "finance", "", "90.0", {}, {}), res.answer)["score"] == 1.0, \
                f"tool loop gave {res.answer!r}, expected about 90.0"
            print(f"OK   {spec} tool loop: {used} tool call(s), answer {res.answer!r}", flush=True)
        except Exception:  # noqa: BLE001
            failed.append(spec)
            print(f"FAIL {spec}\n{traceback.format_exc()}", flush=True)
    if failed:
        print(f"\nPRE-CHECK FAILED: {', '.join(failed)}. Do not start paid runs; paste this output in the thread.")
        sys.exit(1)
    print("\nPRE-CHECK PASSED: safe to run the next cell.")


if __name__ == "__main__":
    main()
