"""Numbers and figures for the paper, from the committed result rows.
  python scripts/paper_stats.py   -> paper/stats.json, paper/figs/*.pdf
"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dh.cascade import join, evaluate, EXTRA
from dh.probe_report import _sum, vote
import collections


def auroc(scores, labels):  # signals take few distinct values, so count by value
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
SIG = {"repeats": lambda r: _sum(r, ["sc1", "sc2"]), "transformed": lambda r: _sum(r, ["mr1", "mr2"]),
       "combined": lambda r: _sum(r, EXTRA), "self_verdict": lambda r: r.get("selfcheck")}
REPS = 1000


def boot(rows, fn, seed=0):
    rng = random.Random(seed)
    v = sorted(fn(rng.choices(rows, k=len(rows))) for _ in range(REPS))
    return [round(v[int(.025 * REPS)], 4), round(v[int(.975 * REPS)], 4)]


def au(rows, sig):
    pairs = [(SIG[sig](r), r["correct"]["base"]) for r in rows]
    pairs = [(s, y) for s, y in pairs if s is not None]
    return auroc([s for s, _ in pairs], [y for _, y in pairs])


def gate_k(k):  # keep the small answer when at least k of the 4 extra answers match the base answer
    return lambda r: round((_sum(r, EXTRA) or 0) * 4) >= k


out = {}
for sname, sdir in SMALL.items():
    pairs_any = join(str(ROOT / sdir), [str(ROOT / "data/heldout_strong" / f"{STRONG['Opus 5.5']}__cot.jsonl")])
    rows = [r for r, _ in pairs_any]
    n = len(rows)
    agreed = [r for r in rows if _sum(r, EXTRA) == 1]
    wrong = [r for r in rows if not r["correct"]["base"]]
    s = {"n": n, "base_acc": sum(r["correct"]["base"] for r in rows) / n,
         "vote5": sum(vote(r, ["base"] + EXTRA) for r in rows) / n,
         "agreed_share": len(agreed) / n, "kept_acc": sum(r["correct"]["base"] for r in agreed) / len(agreed),
         "rest_acc": sum(r["correct"]["base"] for r in rows if _sum(r, EXTRA) != 1) / (n - len(agreed)),
         "wrong_passed_gate": sum(_sum(r, EXTRA) == 1 for r in wrong) / len(wrong),
         "wrong_passed_self": sum(r.get("selfcheck") == 1 for r in wrong) / len(wrong),
         "out_tokens_per_item": sum(sum(r["out_tokens"].get(k, 0) for k in ["base"] + EXTRA) for r in rows) / n,
         "auroc": {k: [round(au(rows, k), 4)] + boot(rows, lambda rs, k=k: au(rs, k)) for k in SIG},
         "auroc_diff": {f"{a}-{b}": [round(au(rows, a) - au(rows, b), 4)] + boot(rows, lambda rs, a=a, b=b: au(rs, a) - au(rs, b))
                        for a, b in [("transformed", "repeats"), ("combined", "repeats"), ("combined", "self_verdict")]},
         "risk_coverage": {}, "cascade": {}, "domains": {}}
    for sig in ["repeats", "transformed", "combined"]:
        levels = sorted({SIG[sig](r) for r in rows if SIG[sig](r) is not None}, reverse=True)
        pts = []
        for t in levels:
            kept = [r for r in rows if (SIG[sig](r) or 0) >= t]
            pts.append([len(kept) / n, sum(r["correct"]["base"] for r in kept) / len(kept)])
        s["risk_coverage"][sig] = pts
    kept = [r for r in rows if r.get("selfcheck") == 1]
    s["risk_coverage"]["self_verdict"] = [[len(kept) / n, sum(r["correct"]["base"] for r in kept) / len(kept)]]
    for d in DOMAINS:
        dr = [r for r in rows if r["domain"] == d]
        da = [r for r in dr if _sum(r, EXTRA) == 1]
        s["domains"][d] = {"n": len(dr), "base_acc": sum(r["correct"]["base"] for r in dr) / len(dr),
                           "agreed_share": len(da) / len(dr), "kept_acc": sum(r["correct"]["base"] for r in da) / max(1, len(da))}
    for tname, tfile in STRONG.items():
        pairs = join(str(ROOT / sdir), [str(ROOT / "data/heldout_strong" / f"{tfile}__cot.jsonl")])
        g = gate_k(4)
        e = evaluate(pairs, g)
        cost_all = sum(t.get("cost_usd", 0) for _, t in pairs)
        cost_sent = sum(t.get("cost_usd", 0) for r, t in pairs if not g(r))
        c = {"strong_alone": e["strong_alone"], "accuracy": e["accuracy"], "sent": e["escalated"],
             "random": e["random_same_rate"], "ci": boot(pairs, lambda ps: evaluate(ps, g)["accuracy"]),
             "gain_over_random_ci": boot(pairs, lambda ps: (lambda x: x["accuracy"] - x["random_same_rate"])(evaluate(ps, g))),
             "gap_to_strong_ci": boot(pairs, lambda ps: (lambda x: x["accuracy"] - x["strong_alone"])(evaluate(ps, g))),
             "self_gate": evaluate(pairs, lambda r: r.get("selfcheck") == 1),
             "strong_cost_per_item": cost_all / len(pairs), "strong_spend_share": cost_sent / cost_all,
             "curve": [[evaluate(pairs, gate_k(k))["escalated"], evaluate(pairs, gate_k(k))["accuracy"]] for k in [0, 1, 2, 3, 4]] + [[1.0, e["strong_alone"]]],
             "domains": {d: (lambda x: {"strong": x["strong_alone"], "cascade": x["accuracy"], "sent": x["escalated"]})(
                 evaluate([p for p in pairs if p[0]["domain"] == d], g)) for d in DOMAINS}}
        s["cascade"][tname] = c
    out[sname] = s

(ROOT / "paper").mkdir(exist_ok=True)
(ROOT / "paper/stats.json").write_text(json.dumps(out, indent=1))

# ------------------------------------------------------------------ figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.edgecolor": "#888888", "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "legend.frameon": False, "lines.linewidth": 1.6, "lines.markersize": 5})
C = {"Haiku 5.5": "#2a78d6", "GPT-6.1 Sol": "#d9622b", "Opus 5.5": "#2e9d73"}
MK = {"Haiku 5.5": "o", "GPT-6.1 Sol": "s", "Opus 5.5": "^"}

fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5), sharey=True)
for ax, (sname, s) in zip(axes, out.items()):
    for tname, c in s["cascade"].items():
        xs, ys = zip(*c["curve"])
        ax.plot(xs, ys, color=C[tname], marker=MK[tname], label=f"{tname}, gated")
        ax.plot([0, 1], [s["base_acc"], c["strong_alone"]], color=C[tname], ls=(0, (4, 3)), lw=1.0, label=f"{tname}, random")
    ax.set_xlabel(f"Share of tasks sent to the strong model ({sname})")
    ax.set_xlim(-0.02, 1.02)
axes[0].set_ylabel("Accuracy")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=8, columnspacing=1.2, handlelength=2.4)
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(ROOT / "paper/figs/cascade_curve.pdf", bbox_inches="tight", pad_inches=0.02)

S = {"repeats": ("#d9622b", "s", "Repeats only"), "transformed": ("#2e9d73", "^", "Transformed only"), "combined": ("#2a78d6", "o", "Combined (ours)")}
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3), sharey=True)
for ax, (sname, s) in zip(axes, out.items()):
    for sig, (col, mk, lab) in S.items():
        xs, ys = zip(*s["risk_coverage"][sig])
        ax.plot(xs, ys, color=col, marker=mk, label=lab)
    x, y = s["risk_coverage"]["self_verdict"][0]
    ax.plot([x], [y], color="#7a5ad6", marker="D", ls="none", markersize=6, label="Self-verdict")
    ax.axhline(s["base_acc"], color="#888888", lw=0.8, ls=(0, (2, 2)))
    ax.annotate("all tasks", (0.41, s["base_acc"]), xytext=(0, 3), textcoords="offset points", fontsize=7.5, color="#444444")
    ax.set_xlabel(f"Share of tasks kept ({sname})")
    ax.set_xlim(0.4, 1.02)
axes[0].set_ylabel("Accuracy of kept answers")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=8)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(ROOT / "paper/figs/risk_coverage.pdf", bbox_inches="tight", pad_inches=0.02)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("cascade", "domains", "risk_coverage")} for k, v in out.items()}, indent=1))
for k, v in out.items():
    for t, c in v["cascade"].items():
        print(k, t, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in c.items() if kk not in ("domains", "self_gate")}, "self", round(c["self_gate"]["accuracy"], 3), round(c["self_gate"]["escalated"], 3))
