"""Re-score saved answers with the current scorers, without calling any model.

    python -m dh.rescore --results <dir> [--domains planning finance]

Use after a scorer fix so results already paid for stay usable. Rewrites each file in place.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

from .datasets import DOMAINS, load
from .harness import extract_answer
from .scorers import score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--domains", nargs="*", default=list(DOMAINS))
    ap.add_argument("--reextract", action="store_true",
                    help="also re-read the answer from the saved final reply (needs runs made with --keep-trace)")
    a = ap.parse_args()
    for d in a.domains:
        files = sorted(glob.glob(os.path.join(a.results, d, "*.jsonl")))
        if not files:
            continue
        items = {it.id: it for it in load(d, 300)}
        for f in files:
            rows = [json.loads(line) for line in open(f) if line.strip()]
            changed = 0
            for r in rows:
                it = items.get(r["id"])
                if it is None:
                    continue
                if a.reextract and r.get("condition") in ("plain", "cot", "react", "harness", "self_refine"):
                    final = [t.get("text") for t in r.get("trace", [])
                             if t.get("step") in ("plain", "cot", "act") or str(t.get("step", "")).startswith("refine")]
                    if final:
                        r["answer"] = extract_answer(final[-1], d)
                try:
                    s = score(it, r.get("answer", ""))
                    r.pop("score_error", None)
                except Exception as e:  # noqa: BLE001
                    s = {"score": 0.0, "score_error": repr(e)[:300]}
                changed += s["score"] != r.get("score")
                r.update(s)
            tmp = f + ".tmp"
            with open(tmp, "w") as out:
                out.writelines(json.dumps(r) + "\n" for r in rows)
            os.replace(tmp, f)
            acc = sum(r["score"] for r in rows) / max(1, len(rows))
            print(f"{f}: {len(rows)} rows, {changed} scores changed, accuracy {acc:.3f}", flush=True)


if __name__ == "__main__":
    main()
