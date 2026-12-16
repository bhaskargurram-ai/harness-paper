"""Numbers for the baselines added in the revision, from data/more_* (two more plain repeats, P(True),
stated confidence, logged restatements).
  python scripts/paper_stats_more.py   -> paper/stats_more.json
"""
import collections, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dh.cascade import join, evaluate
from dh.probe_report import _sum, vote

ROOT = Path(__file__).resolve().parents[1]
SMALL = {"Qwen3-8B": "data/more_qwen3_8b", "Phi-4": "data/more_phi4"}
STRONG = {"Haiku 5.5": "claude-haiku-5-5", "GPT-6.1 Sol": "gpt-6.1-sol", "Opus 5.5": "claude-opus-5-5"}
DOMAINS = ["medicine", "science", "sql", "finance", "planning", "math", "law"]
SETS = {"plain3": ["sc1", "sc2"], "plain5": ["sc1", "sc2", "sc3", "sc4"], "mixed5": ["sc1", "sc2", "mr1", "mr2"],
        "transformed3": ["mr1", "mr2"], "all7": ["sc1", "sc2", "sc3", "sc4", "mr1", "mr2"]}
REPS = 1000


def auroc(scores, labels):
    pos, neg = collections.Counter(), collections.Counter()
    for sc, y in zip(scores, labels):
        (pos if y else neg)[sc] += 1
    npos, nneg = sum(pos.values()), sum(neg.values())
    if not npos or not nneg:
        return 0.5
    wins, below = 0.0, 0
    for v in sorted(set(pos) | set(neg)):
        wins += pos[v] * (below + 0.5 * neg[v])
        below += neg[v]
    return wins / (npos * nneg)


def boot(items, fn, seed=0):
    rng = random.Random(seed)
    v = sorted(fn(rng.choices(items, k=len(items))) for _ in range(REPS))
    return [round(v[int(.025 * REPS)], 4), round(v[int(.975 * REPS) - 1], 4)]


def sig(r, k):
    if k in SETS:
        return _sum(r, SETS[k]) or 0.0
    v = r.get(k)  # ptrue, stated
    return -1.0 if v is None else v  # no base answer or no reading: least confident


def au(rows, k):
    return auroc([sig(r, k) for r in rows], [r["correct"]["base"] for r in rows])


def top_gate(pairs, k, rate):
    """Escalate the tasks with the lowest signal until the share escalated is `rate` (ties split at random
    in expectation). Returns expected cascade accuracy."""
    n = len(pairs)
    need = rate * n
    groups = collections.defaultdict(list)
    for r, s in pairs:
        groups[sig(r, k)].append((r, s))
    acc = 0.0
    for v in sorted(groups):
        g = groups[v]
        f = max(0.0, min(1.0, need / len(g)))
        need -= f * len(g)
        acc += sum(f * s["score"] + (1 - f) * r["correct"]["base"] for r, s in g)
    return acc / n


out = {}
for sname, sdir in SMALL.items():
    if not list((ROOT / sdir).glob("*.jsonl")):
        continue
    S = {"cascade": {}}
    for tname, tfile in STRONG.items():
        pairs = join(str(ROOT / sdir), [str(ROOT / "data/heldout_strong" / f"{tfile}__cot.jsonl")])
        c = {}
        for k in SETS:
            g = lambda r, k=k: sig(r, k) == 1
            x = evaluate(pairs, g)
            c[k] = {"escalated": x["escalated"], "accuracy": x["accuracy"], "kept_acc": x["kept_accuracy"],
                    "random": x["random_same_rate"], "ci": boot(pairs, lambda ps, g=g: evaluate(ps, g)["accuracy"])}
        mixed = lambda r: sig(r, "mixed5") == 1
        rate = evaluate(pairs, mixed)["escalated"]
        c["at_mixed5_rate"] = {k: top_gate(pairs, k, rate) for k in ["plain5", "plain3", "ptrue", "stated", "mixed5"]}
        c["mixed5_minus"] = {k: boot(pairs, lambda ps, k=k: (lambda rt: top_gate(ps, "mixed5", rt) - top_gate(ps, k, rt))(
            evaluate(ps, mixed)["escalated"])) for k in ["plain5", "ptrue", "stated"]}
        plain = lambda r: sig(r, "plain5") == 1
        c["mixed5_minus_plain5_own_rates"] = boot(pairs, lambda ps: evaluate(ps, mixed)["accuracy"] - evaluate(ps, plain)["accuracy"])
        S["cascade"][tname] = c
    rows = [r for r, _ in pairs]
    n = len(rows)
    wrong = [r for r in rows if not r["correct"]["base"]]
    S["n"] = n
    S["auroc"] = {k: [round(au(rows, k), 4)] + boot(rows, lambda rs, k=k: au(rs, k)) for k in list(SETS) + ["ptrue", "stated"]}
    S["auroc_diff"] = {f"{a}-{b}": [round(au(rows, a) - au(rows, b), 4)] + boot(rows, lambda rs, a=a, b=b: au(rs, a) - au(rs, b))
                       for a, b in [("mixed5", "plain5"), ("mixed5", "ptrue"), ("mixed5", "stated"), ("all7", "mixed5")]}
    S["gate"] = {k: {"kept": sum(sig(r, k) == 1 for r in rows) / n,
                     "kept_acc": sum(r["correct"]["base"] for r in rows if sig(r, k) == 1) / max(1, sum(sig(r, k) == 1 for r in rows)),
                     "wrong_kept": sum(sig(r, k) == 1 for r in wrong) / len(wrong)} for k in SETS}
    S["wrong_kept_diff_mixed5_plain5"] = boot(rows, lambda rs: (lambda w: (sum(sig(r, "mixed5") == 1 for r in w) - sum(sig(r, "plain5") == 1 for r in w)) / max(1, len(w)))(
        [r for r in rs if not r["correct"]["base"]]))
    S["vote"] = {"base": sum(r["correct"]["base"] for r in rows) / n,
                 "plain5": sum(vote(r, ["base", "sc1", "sc2", "sc3", "sc4"]) for r in rows) / n,
                 "mixed5": sum(vote(r, ["base", "sc1", "sc2", "mr1", "mr2"]) for r in rows) / n}
    S["missing"] = {k: sum(1 for r in rows if r.get(k) is None) / n for k in ["ptrue", "stated"]}
    S["tokens"] = {k: sum(r["out_tokens"].get(k, 0) for r in rows) / n for k in ["base", "sc1", "sc2", "sc3", "sc4", "mr1", "mr2"]}
    S["restated"] = {}
    for d in ["math", "sql"]:
        dr = [r for r in rows if r["domain"] == d]
        calls = [x for r in dr for x in r.get("restated", [])]
        S["restated"][d] = {"calls_per_task": len(calls) / len(dr), "out_tokens_per_task": sum(x["out_tokens"] for x in calls) / len(dr),
                            "empty": sum(1 for x in calls if not x["text"]) / max(1, len(calls)),
                            "seconds_per_call": sum(x["seconds"] for x in calls) / max(1, len(calls))}
    S["restated_tokens_per_task_all"] = sum(x["out_tokens"] for r in rows for x in r.get("restated", [])) / n
    sec = sorted(v for r in rows for v in r.get("seconds", {}).values())
    S["answer_seconds_under_load"] = {"median": sec[len(sec) // 2], "p90": sec[int(.9 * len(sec))]}
    S["by_domain"] = {d: {k: {"kept": sum(sig(r, k) == 1 for r in rows if r["domain"] == d) / sum(1 for r in rows if r["domain"] == d),
                              "auroc": round(au([r for r in rows if r["domain"] == d], k), 3)}
                          for k in ["plain5", "mixed5"]} for d in DOMAINS}
    out[sname] = S

(ROOT / "paper/stats_more.json").write_text(json.dumps(out, indent=1))
for sname, S in out.items():
    print("=====", sname, S["n"])
    print(" auroc", S["auroc"])
    print(" diff", S["auroc_diff"])
    print(" gate", {k: {a: round(b, 3) for a, b in v.items()} for k, v in S["gate"].items()}, "wrong-kept diff mixed-plain", S["wrong_kept_diff_mixed5_plain5"])
    print(" vote", {k: round(v, 3) for k, v in S["vote"].items()}, "missing", S["missing"])
    print(" tokens", {k: round(v) for k, v in S["tokens"].items()}, "restated", S["restated"], round(S["restated_tokens_per_task_all"], 1), S["answer_seconds_under_load"])
    for t, c in S["cascade"].items():
        print(" --", t, {k: (round(c[k]["escalated"], 3), round(c[k]["accuracy"], 3)) for k in SETS})
        print("    at mixed5 rate", {k: round(v, 3) for k, v in c["at_mixed5_rate"].items()}, "mixed5 minus", c["mixed5_minus"], "own rates", c["mixed5_minus_plain5_own_rates"])
    print(" by domain", S["by_domain"])
