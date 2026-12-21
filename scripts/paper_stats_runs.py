"""Numbers for the IST revision from the runs added in review (RunPod, December 2026).
  python scripts/paper_stats_runs.py   -> paper/stats_runs.json

Runs live in data/runs/<name>/<domain>.jsonl (task texts are never stored there). Covers:
  A. run-to-run variation of the gate (seeds) for each small model;
  B. the temperature sweep, with the equal-cost three-answer comparison (two repeats against two transformed)
     and the error kinds of Section 3.5;
  C. four more small models: the gate against one-call confidence and the three-answer arms, with cascades;
  D. fresh scheduling tasks (no contamination possible): the gate's detection of wrong answers;
  E. extra baselines on the main runs: five-call confidence, per-answer confidence, a CARGO-style
     prompt-variation gate (neutral rewordings), and a Yue-style chain-of-thought/program-of-thought gate;
  F. single-user latency.
Missing runs are skipped, so the script can be rerun as results arrive.
"""
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from stats_common import (DOMAINS, STRONG, EXTRA, agree, auroc, boot, empty, frac, load_strong,  # noqa: E402
                          matched_metrics, mean_or)

RUNS = Path(os.environ.get("RUNS_DIR", ROOT / "data/runs"))
MAIN = {"Qwen3-8B": "data/more_qwen3_8b", "Phi-4": "data/more_phi4"}
SEEDS = {"Qwen3-8B": ["qwen_seed2", "qwen_seed3"], "Phi-4": ["phi_seed2", "phi_seed3"],
         "Llama-3.2-3B": ["llama3b_seed2", "llama3b_seed3"], "Llama-3.1-8B": ["llama8b_seed2", "llama8b_seed3"],
         "Gemma-3-12B": ["gemma12b_seed2", "gemma12b_seed3"], "Qwen3-30B-A3B": ["qwen30b_seed2", "qwen30b_seed3"]}
TEMPS = {"Phi-4": {"0.3": "phi_t03", "0.6": "phi_t06", "1.0 (default)": "MAIN"},
         "Qwen3-8B": {"0.6 (default)": "MAIN", "1.0": "qwen_t10"}}
NEW = {"Llama-3.2-3B": "llama3b", "Llama-3.1-8B": "llama8b", "Gemma-3-12B": "gemma12b",
       "Qwen3-30B-A3B": "qwen30b"}
REV = {"Qwen3-8B": "qwen_rev", "Phi-4": "phi_rev"}
FRESH_FULL = {"Qwen3-8B": "qwen_fresh", "Phi-4": "phi_fresh"}
MIN_ROWS = int(os.environ.get("RUNS_MIN_ROWS", "1200"))  # lower only to test on partial runs
STRONG_ROWS = {t: load_strong(tag) for t, tag in STRONG.items()}


def read(folder, domains=DOMAINS):
    p = Path(folder) if Path(folder).is_absolute() else ROOT / folder
    rows = []
    for d in domains:
        f = p / f"{d}.jsonl"
        if f.exists():
            rows += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return rows


def heldout(folder):
    rows = [r for r in read(folder) if not str(r["id"]).startswith("fresh_")]
    return rows if len(rows) >= MIN_ROWS else None  # an unfinished run is not reported


def fresh(folder):
    rows = read(folder, ["fresh"])
    return rows if len(rows) >= 150 else None


def ours(r):
    return frac(r, EXTRA)


def gate_summary(rows, with_cascade=True):
    """Coverage, kept accuracy, wrong kept, AUROC and (on held-out tasks) cascade accuracy, all under unanimity."""
    n = len(rows)
    kept = [r for r in rows if ours(r) == 1]
    wrong = [r for r in rows if not r["correct"]["base"]]
    lab = [bool(r["correct"]["base"]) for r in rows]
    out = {"n": n, "acc_alone": round(sum(r["correct"]["base"] for r in rows) / n, 4),
           "kept": round(len(kept) / n, 4),
           "kept_acc": round(sum(r["correct"]["base"] for r in kept) / max(1, len(kept)), 4),
           "wrong_kept": round(sum(1 for r in wrong if ours(r) == 1) / max(1, len(wrong)), 4),
           "auroc": round(auroc([ours(r) for r in rows], lab), 4),
           "auroc_two_repeats": round(auroc([frac(r, ["sc1", "sc2"]) for r in rows], lab), 4),
           "auroc_two_transformed": round(auroc([frac(r, ["mr1", "mr2"]) for r in rows], lab), 4),
           "empty": sum(1 for r in rows if empty(r))}
    if with_cascade:
        out["cascade"] = {}
        for t, sm in STRONG_ROWS.items():
            st = [sm[(r["domain"], str(r["id"]))]["score"] for r in rows]
            out["cascade"][t] = round(sum(r["correct"]["base"] if ours(r) == 1 else s
                                          for r, s in zip(rows, st)) / n, 4)
    return out


def error_kinds(rows):
    """Sampling / presentation / systematic errors (Section 3.5) and the selectivity of the transformations."""
    E = [r for r in rows if not r["correct"]["base"]]
    C = [r for r in rows if r["correct"]["base"]]
    R = lambda r: frac(r, ["sc1", "sc2"]) == 1  # noqa: E731
    T = lambda r: frac(r, ["mr1", "mr2"]) == 1  # noqa: E731
    eR, cR = [r for r in E if R(r)], [r for r in C if R(r)]
    pTE = sum(T(r) for r in eR) / max(1, len(eR))
    pTC = sum(T(r) for r in cR) / max(1, len(cR))
    return {"sampling": round(1 - len(eR) / max(1, len(E)), 4),
            "presentation": round(sum(not T(r) for r in eR) / max(1, len(E)), 4),
            "systematic": round(sum(T(r) for r in eR) / max(1, len(E)), 4),
            "P(R|E)": round(len(eR) / max(1, len(E)), 4), "P(T|R,E)": round(pTE, 4), "P(T|R,C)": round(pTC, 4),
            "lambda_T": round((1 - pTE) / (1 - pTC), 3) if pTC < 1 else None}


def three_answer(rows):
    """Equal-cost comparison of two repeats and two transformed versions at matched escalation (Opus 5.5)."""
    sm = STRONG_ROWS["Opus 5.5"]
    st = [sm[(r["domain"], str(r["id"]))]["score"] for r in rows]
    target = sum(1 for r in rows if ours(r) < 1) / len(rows)
    out = {"target_escalation": round(target, 4)}
    for name, arms in (("two_repeats", ["sc1", "sc2"]), ("two_transformed", ["mr1", "mr2"]), ("ours", EXTRA)):
        acc, wk = matched_metrics(rows, st, lambda r, a=arms: frac(r, a), target)
        out[name] = {"cascade_opus": round(acc, 4), "wrong_kept": round(wk, 4)}
    pairs = list(zip(rows, st))
    out["transformed_minus_repeats_ci"] = boot(
        pairs, lambda ps: matched_metrics([p[0] for p in ps], [p[1] for p in ps], lambda r: frac(r, ["mr1", "mr2"]), target)[0]
        - matched_metrics([p[0] for p in ps], [p[1] for p in ps], lambda r: frac(r, ["sc1", "sc2"]), target)[0], reps=500)
    lab = [bool(r["correct"]["base"]) for r in rows]
    out["auroc_diff_ci"] = boot(list(zip(rows, lab)), lambda ps: auroc([frac(p[0], ["mr1", "mr2"]) for p in ps], [p[1] for p in ps])
                                - auroc([frac(p[0], ["sc1", "sc2"]) for p in ps], [p[1] for p in ps]), reps=500)
    return out


def conf_compare(rows):
    """For runs that also asked the one-call confidences: AUROC and matched-escalation results against ours."""
    lab = [bool(r["correct"]["base"]) for r in rows]
    target = sum(1 for r in rows if ours(r) < 1) / len(rows)
    sig = {"stated": lambda r: -1 if r.get("stated") is None else r["stated"],
           "ptrue": lambda r: -1 if r.get("ptrue") is None else r["ptrue"],
           "self_verdict": lambda r: -1 if r.get("selfcheck") is None else r["selfcheck"],
           "two_repeats": lambda r: frac(r, ["sc1", "sc2"]),
           "two_transformed": lambda r: frac(r, ["mr1", "mr2"]),
           "ours": ours}
    out = {"target_escalation": round(target, 4)}
    for g, fn in sig.items():
        out[g] = {"auroc": round(auroc([fn(r) for r in rows], lab), 4)}
        if all((r["domain"], str(r["id"])) in STRONG_ROWS["Opus 5.5"] for r in rows):
            for t, sm in STRONG_ROWS.items():
                st = [sm[(r["domain"], str(r["id"]))]["score"] for r in rows]
                acc, wk = matched_metrics(rows, st, fn, target)
                out[g][t] = {"cascade": round(acc, 4), "wrong_kept": round(wk, 4)}
        else:
            acc, wk = matched_metrics(rows, [1.0] * len(rows), fn, target)
            out[g]["wrong_kept"] = round(wk, 4)
    return out


def msd(v):
    return {"mean": round(statistics.mean(v), 4), "sd": round(statistics.stdev(v), 4) if len(v) > 1 else None,
            "values": [round(x, 4) for x in v]}


S = {}

# A. seeds
S["seeds"] = {}
for m, names in SEEDS.items():
    first = MAIN[m] if m in MAIN else RUNS / NEW[m]
    runs = [("main", heldout(first))] + [(nm, heldout(RUNS / nm)) for nm in names]
    runs = [(nm, r) for nm, r in runs if r]
    if len(runs) < 2:
        continue
    # a run cut off by its time limit is compared with the others on the tasks they share
    common = set.intersection(*[{(r["domain"], str(r["id"])) for r in rr} for _, rr in runs])
    runs = [(nm, [r for r in rr if (r["domain"], str(r["id"])) in common]) for nm, rr in runs]
    summ = {nm: gate_summary(r) for nm, r in runs}
    for nm, r in runs:  # selectivity of the transformations, per run (pooled rows of Table tab:models)
        summ[nm]["lambda_T"] = error_kinds(r)["lambda_T"]
    agg = {k: msd([s[k] for s in summ.values()]) for k in ("acc_alone", "kept", "kept_acc", "wrong_kept", "auroc")}
    agg["cascade"] = {t: msd([s["cascade"][t] for s in summ.values()]) for t in STRONG}
    S["seeds"][m] = {"runs": summ, "across_runs": agg}

# B. temperatures
S["temperature"] = {}
for m, temps in TEMPS.items():
    res, got = {}, {}
    for t, nm in temps.items():
        rows = heldout(MAIN[m]) if nm == "MAIN" else [r for r in read(RUNS / nm) if not str(r["id"]).startswith("fresh_")]
        if rows and len(rows) >= int(os.environ.get("RUNS_MIN_PAIRED", "600")):
            got[t] = rows
    if got:  # a run cut off by its time limit is compared with the others on the tasks they share
        common = set.intersection(*[{(r["domain"], str(r["id"])) for r in rr} for rr in got.values()])
        for t, rr in got.items():
            rows = [r for r in rr if (r["domain"], str(r["id"])) in common]
            res[t] = {"gate": gate_summary(rows), "error_kinds": error_kinds(rows), "equal_cost": three_answer(rows)}
    if len(res) > 1:
        S["temperature"][m] = res

# C. more small models
S["new_models"] = {}
for m, nm in NEW.items():
    # a run cut off by its time budget still gives a sample spread over all domains (the job visits them in
    # turn); it is reported with its n
    rows = [r for r in read(RUNS / nm) if not str(r["id"]).startswith("fresh_")]
    if len(rows) >= int(os.environ.get("RUNS_MIN_PAIRED", "600")):
        S["new_models"][m] = {"gate": gate_summary(rows), "error_kinds": error_kinds(rows),
                              "compare": conf_compare(rows), "equal_cost": three_answer(rows)}
for m in MAIN:  # the same comparison for the two main models, from the stored rows
    rows = heldout(MAIN[m])
    S["new_models"].setdefault("_main_" + m, {"gate": gate_summary(rows), "error_kinds": error_kinds(rows)})

# D. fresh tasks: every run that has them
S["fresh"] = {}
for nm in sorted(p.name for p in RUNS.iterdir() if p.is_dir()) if RUNS.exists() else []:
    rows = fresh(RUNS / nm)
    if rows:
        S["fresh"][nm] = {"gate": gate_summary(rows, with_cascade=False)}
        if any(r.get("selfcheck") is not None or r.get("ptrue") is not None for r in rows):
            S["fresh"][nm]["compare"] = conf_compare(rows)
for m in MAIN:  # the held-out NATURAL PLAN tasks of the main runs, for comparison
    rows = [r for r in heldout(MAIN[m]) if r["domain"] == "planning"]
    S["fresh"]["_naturalplan_" + m] = {"gate": gate_summary(rows, with_cascade=False)}

# E. extra baselines on the main runs
S["extra_baselines"] = {}
for m, nm in REV.items():
    # the extra arms are paired with the stored main rows, so a large unfinished run is still a valid
    # paired sample; the job visits the domains in turn, and n is reported with the results
    rev = [r for r in read(RUNS / nm) if not str(r["id"]).startswith("fresh_")]
    if len(rev) < int(os.environ.get("RUNS_MIN_PAIRED", "600")):
        continue
    base = {(r["domain"], str(r["id"])): r for r in heldout(MAIN[m])}
    rows = []
    for x in rev:
        b = base[(x["domain"], str(x["id"]))]
        r = dict(b)
        for k in ("nx1", "nx2", "alt"):
            if k in x["cluster"]:
                r["cluster"] = dict(r["cluster"])
                # the pod clustered all arms together; agreement with the base answer is what the gate needs
                r["cluster"][k] = 0 if x["cluster"][k] == x["cluster"]["base"] and x["cluster"][k] >= 0 else -9
                r["cluster"]["base"] = 0 if r["cluster"]["base"] >= 0 else r["cluster"]["base"]
        r["_rev"] = x
        rows.append(r)

    def sv5(r):
        v = [r.get("selfcheck")] + list(r["_rev"].get("selfcheck_more", []))
        return mean_or(v, -1.0)

    def st5(r):
        v = [r.get("stated")] + [x for x in r["_rev"].get("stated_more", [])]
        return mean_or(v, -1.0)

    def pt_ans(r):
        co = r["_rev"].get("conf_other", {})
        return mean_or([r.get("ptrue")] + [co.get(k, {}).get("ptrue") for k in EXTRA], -1.0)

    def st_ans(r):
        co = r["_rev"].get("conf_other", {})
        return mean_or([r.get("stated")] + [co.get(k, {}).get("stated") for k in EXTRA], -1.0)

    def agree_base(r, k):
        return 1.0 if r["cluster"].get(k) == 0 and r["cluster"].get("base", -1) == 0 else 0.0

    sig = {"self_verdict_x4": sv5, "stated_x5": st5, "ptrue_per_answer": pt_ans, "stated_per_answer": st_ans,
           "ptrue_per_answer_x_agreement": lambda r: 5 * ours(r) + max(pt_ans(r), 0.0),  # P(True) only breaks ties in agreement
           "cargo_neutral": lambda r: (frac(r, ["sc1", "sc2"]) * 2 + agree_base(r, "nx1") + agree_base(r, "nx2")) / 4,
           "neutral_only": lambda r: (agree_base(r, "nx1") + agree_base(r, "nx2")) / 2,
           "two_transformed": lambda r: frac(r, ["mr1", "mr2"]),
           "two_repeats": lambda r: frac(r, ["sc1", "sc2"]),
           "ours": ours}
    lab = [bool(r["correct"]["base"]) for r in rows]
    target = sum(1 for r in rows if ours(r) < 1) / len(rows)
    E = {"n": len(rows), "target_escalation": round(target, 4)}
    pairs_by_t = {}
    for t, sm in STRONG_ROWS.items():
        pairs_by_t[t] = [sm[(r["domain"], str(r["id"]))]["score"] for r in rows]
    for g, fn in sig.items():
        sc = [fn(r) for r in rows]
        E[g] = {"auroc": round(auroc(sc, lab), 4),
                "auroc_ci": boot(list(zip(sc, lab)), lambda ps: auroc([p[0] for p in ps], [p[1] for p in ps]), reps=1000)}
        for t, st in pairs_by_t.items():
            acc, wk = matched_metrics(rows, st, fn, target)
            E[g][t] = {"cascade": round(acc, 4), "wrong_kept": round(wk, 4)}
            if g != "ours":
                pr = list(zip(rows, st))
                E[g][t]["ours_minus_ci"] = boot(pr, lambda ps, fn=fn: matched_metrics([p[0] for p in ps], [p[1] for p in ps], ours, target)[0]
                                                - matched_metrics([p[0] for p in ps], [p[1] for p in ps], fn, target)[0], reps=500)
    # neutral rewordings versus transformations as the added pair (selectivity, Section 3.5)
    Er = [r for r in rows if not r["correct"]["base"] and frac(r, ["sc1", "sc2"]) == 1]
    Cr = [r for r in rows if r["correct"]["base"] and frac(r, ["sc1", "sc2"]) == 1]
    nx = lambda r: agree_base(r, "nx1") * agree_base(r, "nx2") == 1  # noqa: E731
    tr = lambda r: frac(r, ["mr1", "mr2"]) == 1  # noqa: E731
    E["selectivity"] = {
        "lambda_neutral": round((1 - sum(map(nx, Er)) / len(Er)) / max(1e-9, 1 - sum(map(nx, Cr)) / len(Cr)), 3),
        "lambda_T": round((1 - sum(map(tr, Er)) / len(Er)) / max(1e-9, 1 - sum(map(tr, Cr)) / len(Cr)), 3)}
    # Yue-style: program-of-thought (or free answer for multiple choice) against the base answer, on its domains
    sub = [r for r in rows if "alt" in r["_rev"]["cluster"]]
    if sub:
        lab_s = [bool(r["correct"]["base"]) for r in sub]
        tgt = sum(1 for r in sub if ours(r) < 1) / len(sub)
        Y = {"n": len(sub), "domains": sorted({r["domain"] for r in sub}), "target_escalation": round(tgt, 4),
             "alt_answered": round(sum(1 for r in sub if str(r["_rev"]["answers"].get("alt") or "").strip()) / len(sub), 4),
             "alt_accuracy": round(sum(r["_rev"]["correct"].get("alt", 0) for r in sub) / len(sub), 4)}
        ysig = {"yue_cot_pot": lambda r: agree_base(r, "alt"),
                "yue_plus_repeats": lambda r: (frac(r, ["sc1", "sc2"]) * 2 + agree_base(r, "alt")) / 3,
                "two_repeats": lambda r: frac(r, ["sc1", "sc2"]),
                "ours": ours}
        for g, fn in ysig.items():
            Y[g] = {"auroc": round(auroc([fn(r) for r in sub], lab_s), 4)}
            for t, sm in STRONG_ROWS.items():
                st = [sm[(r["domain"], str(r["id"]))]["score"] for r in sub]
                acc, wk = matched_metrics(sub, st, fn, tgt)
                Y[g][t] = {"cascade": round(acc, 4), "wrong_kept": round(wk, 4)}
        E["yue_subset"] = Y
    S["extra_baselines"][m] = E

# F. single-user latency
S["latency"] = {}
for nm in sorted(p.name for p in RUNS.iterdir() if p.is_dir()) if RUNS.exists() else []:
    f = RUNS / nm / "latency.jsonl"
    if f.exists():
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        w = sorted(r["wall"] for r in rows if r.get("wall") is not None)
        if w:
            S["latency"][nm] = {"n": len(w), "median": round(statistics.median(w), 1),
                                "p90": round(w[int(0.9 * (len(w) - 1))], 1), "max": round(max(w), 1),
                                "by_domain": {d: round(statistics.median([r["wall"] for r in rows if r["domain"] == d]), 1)
                                              for d in sorted({r["domain"] for r in rows})}}

(ROOT / "paper/stats_runs.json").write_text(json.dumps(S, indent=1))
print(json.dumps({k: list(v) for k, v in S.items()}, indent=1))
