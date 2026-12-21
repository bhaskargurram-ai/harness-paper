"""Independent validity probe for the model-written restatements (second-round review).

A hosted judge (Claude Opus 5.5) reads each sampled original question and its restatement and says whether the
restatement asks the same question, so that the correct answer is unchanged. This separates an invalid restatement
from genuine sensitivity of the small model to presentation.

Sample (seed 7): every restatement whose answering arm disagreed with a correct base answer (a relation
"violation"), plus a random draw of the remaining restatements, stratified by small model and domain, up to N in
total. Each row carries its sampling weight, so shares can be estimated for all restatements.

  python scripts/restatement_probe.py --out <dir> [--n 400] [--workers 16]     # needs ANTHROPIC_API_KEY
"""
import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def agree(r, a):
    """1.0 if arm a's answer is in the base answer's equivalence cluster (as in scripts/stats_common.py)."""
    c = r["cluster"]
    if a not in c:
        return None
    return float(c[a] >= 0 and c[a] == c.get("base", -1))

MODELS = {"Qwen3-8B": "data/more_qwen3_8b", "Phi-4": "data/more_phi4"}
ARMS = {"math": ["mr1", "mr2"], "sql": ["mr2"]}  # restated[i] is answered by ARMS[domain][i]
JUDGE = "claude-opus-5-5"
SYSTEM = ("You check rewritten task statements. A rewrite is valid only if it asks exactly the same question as the "
          "original: the same quantities, conditions, constraints, and requested output, so that the correct answer "
          "is unchanged. Wording, order, and formatting may differ. Dropping, adding, or changing any number, "
          "condition, unit, or what is asked makes it invalid.")
PROMPT = ("Original:\n<<<\n{src}\n>>>\n\nRewrite:\n<<<\n{txt}\n>>>\n\nIs the rewrite valid? Answer with one JSON "
          "object and nothing else: {{\"valid\": true or false, \"problem\": \"empty if valid, else one sentence\"}}")


def population():
    pop = []
    for m, folder in MODELS.items():
        for d, arms in ARMS.items():
            for line in (ROOT / folder / f"{d}.jsonl").read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                for i, arm in enumerate(arms):
                    rs = (r.get("restated") or [])
                    if i >= len(rs) or not rs[i].get("text"):
                        continue
                    base_ok = r["correct"]["base"] >= 0.5
                    a = agree(r, arm)
                    pop.append({"model": m, "domain": d, "id": str(r["id"]), "arm": arm,
                                "source": rs[i]["source"], "text": rs[i]["text"],
                                "base_correct": base_ok, "arm_correct": r["correct"].get(arm, 0) >= 0.5,
                                "agrees_with_base": a,
                                "stratum": "violation" if (base_ok and a == 0.0) else "other"})
    return pop


def sample(pop, n, seed=7):
    rng = random.Random(seed)
    viol = [p for p in pop if p["stratum"] == "violation"]
    rest = [p for p in pop if p["stratum"] == "other"]
    k = max(0, n - len(viol))
    groups = {}
    for p in rest:
        groups.setdefault((p["model"], p["domain"]), []).append(p)
    take = []
    for g, items in sorted(groups.items()):
        q = round(k * len(items) / len(rest))
        take += [dict(x, weight=len(items) / max(1, q)) for x in rng.sample(items, min(q, len(items)))]
    return [dict(v, weight=1.0) for v in viol] + take


def judge(client, row):
    msg = client.messages.create(model=JUDGE, max_tokens=4000, system=SYSTEM,
                                 output_config={"effort": "low"},
                                 messages=[{"role": "user", "content": PROMPT.format(src=row["source"], txt=row["text"])}])
    text = "".join(b.text for b in msg.content if b.type == "text")
    m = re.search(r"\{.*\}", text, re.S)
    try:
        v = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        v = {}
    u = msg.usage
    return dict(row, valid=v.get("valid"), problem=v.get("problem", ""), raw=text[:500],
                in_tokens=u.input_tokens, out_tokens=u.output_tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pop = population()
    rows = sample(pop, a.n)
    (out / "population.json").write_text(json.dumps(
        {f"{m}|{d}|{s}": sum(1 for p in pop if (p["model"], p["domain"], p["stratum"]) == (m, d, s))
         for m in MODELS for d in ARMS for s in ("violation", "other")}, indent=1))
    print(len(pop), "restatements;", len(rows), "sampled;",
          sum(r["stratum"] == "violation" for r in rows), "violations")
    if a.dry:
        return
    f = out / "judgements.jsonl"
    done = set()
    if f.exists():
        done = {(j["model"], j["domain"], j["id"], j["arm"]) for j in map(json.loads, f.read_text().splitlines())
                if j.get("valid") is not None}
    todo = [r for r in rows if (r["model"], r["domain"], r["id"], r["arm"]) not in done]
    import anthropic
    client = anthropic.Anthropic(max_retries=8)
    with open(f, "a") as fh, ThreadPoolExecutor(a.workers) as ex:
        for i, res in enumerate(ex.map(lambda r: judge(client, r), todo), 1):
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            if i % 20 == 0:
                print(f"{i}/{len(todo)} items", flush=True)
    print("done", len(todo))


if __name__ == "__main__":
    main()
