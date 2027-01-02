"""Tables for the new tasks, the second prompt, and the gates over three runs.
python scripts/make_jss_tables_new.py   (reads paper/stats_review6.json, writes paper/jss/tables/r6_*.tex)"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / "paper/stats_review6.json").read_text())
B4 = json.loads((ROOT / "paper/stats_review4.json").read_text())["B_configs"]
FIRST = {"Qwen3-8B": "Qwen3-8B (T=0.6)", "Phi-4": "Phi-4 (T=1.0)"}
OUT = ROOT / "paper/jss/tables"
MODELS = ["Qwen3-8B", "Phi-4", "Gemma-3-12B"]
HOSTED = ["Haiku 5.5", "GPT-6.1 Sol", "Opus 5.5"]
DOMAINS = {"medicine": "Medicine", "sql": "Database", "finance": "Finance", "planning": "Planning", "math": "Mathematics"}


def ci(v):
    return "[" + ", ".join(f"{x:.1f}" for x in v) + "]"


def row(label, r, rq3=None):
    d = [f"{r['cascade'][h]['difference']:.1f}" if h in r["cascade"] else "--" for h in HOSTED]
    q = f"{rq3['difference']:.1f} {ci(rq3['ci'])}" if rq3 else "--"
    return (f"{label} & {r['n']:,} & {r['accuracy']:.1f} & {r['kept']:.1f} & {r['kept_error']:.1f} {ci(r['kept_error_ci'])} & "
            f"{r['wrong_kept']:.1f} & {' & '.join(d)} & {q} \\\\").replace("-", "$-$").replace("$-$$-$", "--")


def main():
    rows = []
    for m in MODELS:
        block = []
        a, b, c = (S[k].get(m) for k in ("A_new_tasks", "B_easy_scheduling", "C_second_prompt"))
        if a:
            block.append(row("Earlier tasks, same five domains", a["earlier_same_domains"], a.get("rq3_earlier_same_domains")))
            block.append(row("New tasks", a["new"], a.get("rq3")))
        if c:
            block.append(row("First prompt, all domains", c["first"], {"difference": B4[FIRST[m]]["wrong_kept_diff_points"], "ci": B4[FIRST[m]]["wrong_kept_diff_ci95_points"]}))
            block.append(row("Second prompt, all domains", c["second"], c.get("rq3")))
        if b:
            block.append(row("New scheduling tasks, easier", b))
        if block:
            rows.append(f"\\multicolumn{{10}}{{@{{}}l}}{{\\emph{{{m}}}}} \\\\\n" + "\n".join(block))
    (OUT / "r6_new.tex").write_text("\n\\addlinespace\n".join(rows) + "\n")

    lines = []
    have = [m for m in MODELS if m in S["A_new_tasks"]]
    for d, name in DOMAINS.items():
        cells = []
        for m in MODELS:
            r = S["A_new_tasks"].get(m, {}).get("per_domain", {}).get(d)
            cells.append(f"{r['accuracy']:.1f} & {r['kept']:.1f} & {r['kept_error']:.1f} {ci(r['kept_error_ci'])}" if r else "-- & -- & --")
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    (OUT / "r6_domains.tex").write_text("\n".join(lines) + "\n")

    sig = {k: k for m in S["D_gates_three_runs"].values() for k in m["signals"] if k != "second method"}  # not in all domains
    lines = []
    for k in sig:
        cells = []
        for m in MODELS[:2]:
            v = S["D_gates_three_runs"].get(m, {}).get("signals", {}).get(k)
            if not v:
                cells.append("-- & -- & --")
                continue
            au = sum(v["auroc_per_run"]) / len(v["auroc_per_run"])
            diff = "--" if k == "all five answers" else f"{v['minus_ours']:.1f} {ci(v['minus_ours_ci'])}".replace("-", "$-$")
            cells.append(f"{v['wrong_kept']:.1f} & {diff} & {au:.2f}")
        name = "Our gate" if k == "all five answers" else k[0].upper() + k[1:]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    (OUT / "r6_gates.tex").write_text("\n".join(lines) + "\n")
    print("models with new tasks:", have)


if __name__ == "__main__":
    main()
