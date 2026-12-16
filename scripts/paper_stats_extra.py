"""Extra numbers for the revision, all from the committed result rows (no model calls).
  python scripts/paper_stats_extra.py   -> paper/stats_extra.json
Covers: every gate as a cascade, gates at matched escalation, majority vote of the small model alone,
results without empty base answers, paired intervals and McNemar tests, the two terms of the gain,
total cost per task, agreement of each additional answer with the base answer, and per-domain counts.
"""
import json, math, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dh.cascade import join, evaluate, EXTRA
from dh.probe_report import _sum, vote, agree
import collections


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

ROOT = Path(__file__).resolve().parents[1]
SMALL = {"Qwen3-8B": "data/heldout_qwen3_8b", "Phi-4": "data/heldout_phi4"}
STRONG = {"Haiku 5.5": "claude-haiku-5-5", "GPT-6.1 Sol": "gpt-6.1-sol", "Opus 5.5": "claude-opus-5-5"}
DOMAINS = ["medicine", "science", "sql", "finance", "planning", "math", "law"]
GATES = {"self_verdict": lambda r: r.get("selfcheck") == 1,
         "repeats": lambda r: _sum(r, ["sc1", "sc2"]) == 1,
         "transformed": lambda r: _sum(r, ["mr1", "mr2"]) == 1,
         "combined": lambda r: _sum(r, EXTRA) == 1}
# Measured rental cost of the whole held-out run of each small model on one L40S, in US dollars,
# including the self-verdict calls and server start-up (so an upper bound for the gate itself).
LOCAL_RUN_USD = {"Qwen3-8B": 5.0, "Phi-4": 1.2}
REPS = 2000


def boot(items, fn, seed=0):
    rng = random.Random(seed)
    v = sorted(fn(rng.choices(items, k=len(items))) for _ in range(REPS))
    return [round(v[int(.025 * REPS)], 4), round(v[int(.975 * REPS) - 1], 4)]


def mcnemar(b, c):  # exact two-sided binomial test on the discordant pairs
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def matched(pairs, gate, target):
    """Expected accuracy when the gate's escalations are topped up with uniformly random
    escalations of kept tasks until the share escalated equals target (None if already above)."""
    n = len(pairs)
    kept = [(r, s) for r, s in pairs if gate(r)]
    sent = [(r, s) for r, s in pairs if not gate(r)]
    if len(sent) / n > target + 1e-9 or not kept:
        return None
    f = (target * n - len(sent)) / len(kept)
    acc = sum(s["score"] for _, s in sent) + sum(f * s["score"] + (1 - f) * r["correct"]["base"] for r, s in kept)
    return acc / n


def empty(r):
    a = r["answers"].get("base")
    return a is None or str(a).strip() == ""


out = {}
for sname, sdir in SMALL.items():
    S = {"cascade": {}, "domains": {}}
    for tname, tfile in STRONG.items():
        pairs = join(str(ROOT / sdir), [str(ROOT / "data/heldout_strong" / f"{tfile}__cot.jsonl")])
        n = len(pairs)
        comb = GATES["combined"]
        e = evaluate(pairs, comb)
        target = e["escalated"]
        c = {"gates": {}}
        for g, fn in GATES.items():
            x = evaluate(pairs, fn)
            wrong = [r for r, _ in pairs if not r["correct"]["base"]]
            c["gates"][g] = {"escalated": x["escalated"], "accuracy": x["accuracy"],
                             "ci": boot(pairs, lambda ps, fn=fn: evaluate(ps, fn)["accuracy"]),
                             "random": x["random_same_rate"], "kept_acc": x["kept_accuracy"],
                             "wrong_kept": sum(fn(r) for r in wrong) / len(wrong),
                             "matched_to_combined": matched(pairs, fn, target),
                             "gain_ci": boot(pairs, lambda ps, fn=fn: (lambda y: y["accuracy"] - y["random_same_rate"])(evaluate(ps, fn)))}
        for g in ["self_verdict", "repeats", "transformed"]:
            fn = GATES[g]
            c["gates"][g]["combined_minus_matched_ci"] = boot(
                pairs, lambda ps, fn=fn: (lambda m: evaluate(ps, comb)["accuracy"] - m if m is not None else 0.0)(
                    matched(ps, fn, evaluate(ps, comb)["escalated"])))
        # cascade against the strong model alone, paired
        casc = [s["score"] if not comb(r) else r["correct"]["base"] for r, s in pairs]
        strong = [s["score"] for _, s in pairs]
        b = sum(1 for a, t in zip(casc, strong) if a >= .5 and t < .5)
        cc = sum(1 for a, t in zip(casc, strong) if a < .5 and t >= .5)
        c["vs_strong"] = {"diff": sum(casc) / n - sum(strong) / n, "cascade_only_right": b, "strong_only_right": cc,
                          "mcnemar_p": round(mcnemar(b, cc), 4),
                          "ci": boot(pairs, lambda ps: (lambda y: y["accuracy"] - y["strong_alone"])(evaluate(ps, comb)))}
        c["strong_ci"] = boot(pairs, lambda ps: sum(s["score"] for _, s in ps) / len(ps))
        # the two terms of the gain over random escalation (Eq. 4)
        kappa = 1 - e["escalated"]
        esc = [(r, s) for r, s in pairs if not comb(r)]
        a_esc = sum(s["score"] for _, s in esc) / len(esc)
        c["gain_terms"] = {"kappa": kappa, "pi": e["kept_accuracy"], "a_esc": a_esc,
                           "term_kept": kappa * (e["kept_accuracy"] - e["small_alone"]),
                           "term_escalated": (1 - kappa) * (a_esc - e["strong_alone"])}
        # cost per task in US dollars
        strong_all = sum(s.get("cost_usd", 0) for _, s in pairs) / n
        strong_sent = sum(s.get("cost_usd", 0) for r, s in pairs if not comb(r)) / n
        local = LOCAL_RUN_USD[sname] / n
        c["cost"] = {"strong_alone": strong_all, "cascade_strong_part": strong_sent, "local": local,
                     "cascade_total": strong_sent + local, "total_vs_strong": (strong_sent + local) / strong_all,
                     "break_even_local": strong_all - strong_sent,
                     "strong_seconds_mean": sum(s.get("seconds", 0) for _, s in pairs) / n}
        c["domains"] = {}
        for d in DOMAINS:
            dp = [p for p in pairs if p[0]["domain"] == d]
            x = evaluate(dp, comb)
            c["domains"][d] = {"strong": x["strong_alone"], "cascade": x["accuracy"], "random": x["random_same_rate"],
                               "diff_to_strong": x["accuracy"] - x["strong_alone"]}
        S["cascade"][tname] = c
    rows = [r for r, _ in pairs]
    n = len(rows)
    S["n"] = n
    S["base_acc"] = sum(r["correct"]["base"] for r in rows) / n
    S["vote5"] = sum(vote(r, ["base"] + EXTRA) for r in rows) / n
    S["vote3_repeats"] = sum(vote(r, ["base", "sc1", "sc2"]) for r in rows) / n
    S["vote5_ci"] = boot(rows, lambda rs: sum(vote(r, ["base"] + EXTRA) for r in rs) / len(rs))
    S["tokens"] = {k: sum(r["out_tokens"].get(k, 0) for r in rows) / n for k in ["base"] + EXTRA + ["selfcheck"]}
    S["tokens"]["five_answers"] = sum(S["tokens"][k] for k in ["base"] + EXTRA)
    S["tokens"]["three_answers"] = sum(S["tokens"][k] for k in ["base", "sc1", "sc2"])
    # without the tasks whose base answer is empty
    ne = [r for r in rows if not empty(r)]
    S["empty_base"] = n - len(ne)
    S["empty_by_domain"] = {d: sum(1 for r in rows if r["domain"] == d and empty(r)) for d in DOMAINS}
    S["nonempty"] = {"n": len(ne), "base_acc": sum(r["correct"]["base"] for r in ne) / len(ne), "auroc": {}, "wrong_kept": {}}
    SIG = {"repeats": lambda r: _sum(r, ["sc1", "sc2"]), "transformed": lambda r: _sum(r, ["mr1", "mr2"]),
           "combined": lambda r: _sum(r, EXTRA), "self_verdict": lambda r: r.get("selfcheck")}

    def au(rs, k):
        pr = [(SIG[k](r), r["correct"]["base"]) for r in rs]
        pr = [(a, y) for a, y in pr if a is not None]
        return auroc([a for a, _ in pr], [y for _, y in pr])
    wrong = [r for r in ne if not r["correct"]["base"]]
    for k in SIG:
        S["nonempty"]["auroc"][k] = [round(au(ne, k), 4)] + boot(ne, lambda rs, k=k: au(rs, k))
        S["nonempty"]["wrong_kept"][k] = sum(GATES[k](r) for r in wrong) / len(wrong)
    S["nonempty"]["auroc_diff"] = {f"{a}-{b}": [round(au(ne, a) - au(ne, b), 4)] + boot(ne, lambda rs, a=a, b=b: au(rs, a) - au(rs, b))
                                   for a, b in [("transformed", "repeats"), ("combined", "repeats")]}
    # a gate that only checks that the base answer exists
    S["exists_gate_auroc"] = round(auroc([0 if empty(r) else 1 for r in rows], [r["correct"]["base"] for r in rows]), 4)
    # agreement of each additional answer with the base answer, and its accuracy, by domain
    S["arms"] = {}
    for d in DOMAINS + ["all"]:
        dr = [r for r in rows if d == "all" or r["domain"] == d]
        S["arms"][d] = {a: {"agrees": sum((agree(r, a) or 0) for r in dr) / len(dr),
                            "accuracy": sum(r["correct"].get(a, 0) for r in dr) / len(dr),
                            "missing": sum(1 for r in dr if str(r["answers"].get(a) or "").strip() == "") / len(dr)}
                        for a in EXTRA}
    for d in DOMAINS:
        dr = [r for r in rows if r["domain"] == d]
        kept = [r for r in dr if GATES["combined"](r)]
        k_ok = sum(1 for r in kept if r["correct"]["base"])
        S["domains"][d] = {"n": len(dr), "kept": len(kept), "kept_correct": k_ok, "kept_acc_wilson": wilson(k_ok, len(kept))}
    out[sname] = S

(ROOT / "paper/stats_extra.json").write_text(json.dumps(out, indent=1))
print("wrote paper/stats_extra.json")
