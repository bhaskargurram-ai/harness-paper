"""Run one (domain, model, condition) cell and append results to JSONL. Resumable.

Examples:
  python -m dh.run --domain math --model anthropic:claude-haiku-5-5 --condition harness --n 50
  python -m dh.run --domain math --model anthropic:claude-haiku-5-5 --condition harness --ablation plan_act
  python -m dh.run --domain sql --model vllm:Qwen/Qwen3-8B@http://POD:8000/v1 --condition sc --k 4
  python -m dh.run --domain finance --model anthropic:claude-haiku-5-5 --condition hybrid \
      --strong anthropic:claude-opus-5-5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from . import baselines
from .cards import load_card
from .datasets import DOMAINS, load
from .harness import Harness, Options
from .models import make_model
from .scorers import score

ABLATIONS = {
    "none": Options(),
    "no_card": Options(use_card=False),
    "no_tools": Options(use_tools=False),
    "no_verifier": Options(use_verifier=False),
    "no_retry": Options(retry_budget=0),
    "always_loop": Options(always_loop=True),
    "budget0": Options(retry_budget=0),
    "budget1": Options(retry_budget=1),
    "budget2": Options(retry_budget=2),
    "budget3": Options(retry_budget=3),
    "plan_act": Options(strategy="plan_act"),   # the first design: plan, then tools, then check
}
CONDITIONS = ["plain", "cot", "sc", "react", "self_refine", "harness", "hybrid"]


def out_path(out: Path, domain, model, condition, ablation, k) -> Path:
    tag = condition + (f"-k{k}" if condition == "sc" else "") + ("" if ablation == "none" else f"-{ablation}")
    safe = model.replace("/", "_").replace(":", "_").split("@")[0]
    return out / domain / f"{safe}__{tag}.jsonl"


def matched_k(out: Path, domain: str, model: str) -> int:
    """k so that k CoT samples spend about the same output tokens as one harness run."""
    def mean_out(cond):
        p = out_path(out, domain, model, cond, "none", None)
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
        if not rows:
            raise SystemExit(f"--k auto needs {p}; run --condition {cond} first or pass --k N")
        return sum(r["output_tokens"] for r in rows) / len(rows)
    try:
        base = mean_out("cot")
    except SystemExit:  # frontier models skip CoT; their plain answers already reason
        base = mean_out("plain")
    return max(2, min(10, round(mean_out("harness") / max(1.0, base))))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=DOMAINS + ["fresh", "fresh_easy"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--condition", required=True, choices=CONDITIONS)
    ap.add_argument("--ablation", default="none", choices=list(ABLATIONS))
    ap.add_argument("--strong", help="strong model spec for --condition hybrid")
    ap.add_argument("--k", default="auto",
                    help="samples for self-consistency; 'auto' matches the harness's output tokens "
                         "(needs this model's harness and cot results for the domain)")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--skip", type=int, default=0, help="leave out the first SKIP items (the development set)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ramp", type=float, default=0,
                    help="seconds over which the workers start, so the request rate rises gradually "
                         "(providers answer a sudden burst with 429 even under the per-minute limits)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--keep-trace", action="store_true")
    a = ap.parse_args(argv)

    if a.condition == "sc":
        a.k = matched_k(Path(a.out), a.domain, a.model) if a.k == "auto" else int(a.k)
        print(f"self-consistency k = {a.k}", file=sys.stderr)
    path = out_path(Path(a.out), a.domain, a.model, a.condition, a.ablation, a.k)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in path.read_text().splitlines() if l.strip()} if path.exists() else set()
    n = a.n if a.n > 0 else None  # --n 0: every item
    items = load(a.domain, n, skip=a.skip) if a.skip else load(a.domain, n)
    items = [it for it in items if it.id not in done]
    print(f"{path}: {len(done)} done, {len(items)} to run", file=sys.stderr)

    card = load_card("planning" if a.domain.startswith("fresh") else a.domain)  # fresh items are scheduling tasks
    model = make_model(a.model)
    strong = make_model(a.strong) if a.strong else None
    opts = ABLATIONS[a.ablation]

    def solve(item):  # runs in worker threads: model and tool calls only
        if a.condition == "harness":
            return Harness(model, card, opts).run(item)
        if a.condition == "hybrid":
            return baselines.hybrid(model, strong, card, item, opts)
        if a.condition == "sc":
            return baselines.self_consistency(model, card, item, a.k)
        return getattr(baselines, a.condition)(model, card, item)

    def to_row(item, res):  # runs in the main thread: some scorers (math-verify) need it
        try:
            s = score(item, res.answer)
        except Exception as e:  # noqa: BLE001 - keep the paid-for answer; flag the scoring error
            s = {"score": 0.0, "score_error": repr(e)[:300]}
        row = {"id": item.id, "domain": a.domain, "model": a.model, "condition": a.condition,
               "ablation": a.ablation, "k": a.k if a.condition == "sc" else None, "answer": res.answer,
               **s, "verified": res.verified, "attempts": res.attempts,
               "escalated": any(st.get("escalated") for st in res.trace), **asdict(res.usage)}
        if a.keep_trace:
            row["trace"] = res.trace
        return row

    with ThreadPoolExecutor(a.workers) as pool, path.open("a") as f:
        def start(i, it):  # only the first batch is staggered; later items start as workers free up
            if a.ramp and i < a.workers:
                time.sleep(a.ramp * i / a.workers)
            return solve(it)
        futs = {pool.submit(start, i, it): it for i, it in enumerate(items)}
        for i, fut in enumerate(as_completed(futs), 1):
            item = futs[fut]
            try:
                res = fut.result()
            except Exception:  # noqa: BLE001 - log and keep going; the item reruns next time
                print(f"failed {item.id}:\n{traceback.format_exc()}", file=sys.stderr)
                continue
            f.write(json.dumps(to_row(item, res)) + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"  {i}/{len(items)}", file=sys.stderr)


if __name__ == "__main__":
    main()
