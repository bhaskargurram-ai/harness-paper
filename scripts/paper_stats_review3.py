"""Numbers for the second-revision runs that need new model outputs (notebooks 10, 12, 16, 20, 21).
  python scripts/paper_stats_review3.py   -> paper/stats_review3.json

  R6b  code domain (HumanEval+ / MBPP+ after the first 100 items): the gate, the model's own unit tests,
       four repeats, semantic entropy and P(True); kept, kept accuracy, wrong kept, AUROC; cascades with the
       three hosted models (data/hosted_review), plain and at matched escalation
  R6c  the 200 fresh scheduling tasks: hosted accuracy and the gate's cascade with each hosted model
  R7b  verifier baselines: cross-model local verifier (data/runs/verify_*_by_*) and Claude Haiku 5.5 as a hosted
       verifier (data/review_runs/rv-api2/review_runs/verify_*_by_haiku): AUROC, and wrong kept and cascade
       accuracy at the gate's escalation share, with the verifier's own cost
  R7d  Qwen3-8B with reasoning switched off (data/runs/qwen_nothink)
  R3   dev-only selection: the agreement threshold and the empty-answer rule chosen on the development split
       (data/runs/dev_*) and applied unchanged to the held-out split
"""
import collections
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from stats_common import DOMAINS, EXTRA, auroc, entropy_score, frac  # noqa: E402

REPS = 2000
HOSTED = {"Haiku 5.5": "claude-haiku-5-5", "GPT-6.1 Sol": "gpt-6.1-sol", "Opus 5.5": "claude-opus-5-5"}
PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-opus-5-5": (4.00, 20.00), "gpt-6.1-sol": (2.00, 10.00)}
MAIN = {"Qwen3-8B": "data/more_qwen3_8b", "Phi-4": "data/more_phi4"}
L40S_USD_H = 1.09
rng0 = random.Random(0)


def jl(p):
    p = ROOT / p
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def read(folder, domains=DOMAINS):
    rows = []
    for d in domains:
        rows += jl(f"{folder}/{d}.jsonl")
    return [r for r in rows if not str(r["id"]).startswith("fresh_")]


def key(r):
    return (r["domain"], str(r["id"]))


def hosted_rows(path_fn):
    out = {}
    for name, tag in HOSTED.items():
        out[name] = {key(r): r for r in path_fn(tag)}
    return out


HREV = hosted_rows(lambda t: jl(f"data/hosted_review/{t}__cot.jsonl"))
HMAIN = hosted_rows(lambda t: jl(f"data/heldout_strong/{t}__cot.jsonl"))


def boot_ci(fn, n, reps=REPS, seed=0):
    rng = np.random.default_rng(seed)
    v = np.sort([fn(rng.integers(0, n, n)) for _ in range(reps)])
    return [round(float(v[int(.025 * reps)]), 4), round(float(v[int(.975 * reps) - 1]), 4)]


def keep_weights(s, m):
    order = np.argsort(s, kind="stable")
    ss = s[order]
    vals, start, counts = np.unique(ss, return_index=True, return_counts=True)
    cum = np.cumsum(counts)
    w = np.ones(len(s))
    j = np.searchsorted(cum, m - 1e-9)
    if j >= len(vals):
        return np.zeros(len(s))
    below = cum[j] - counts[j]
    w[order[:below]] = 0.0
    w[order[below:cum[j]]] = 1.0 - (m - below) / counts[j]
    return w


def matched(score, corr, strong, share):
    """Cascade accuracy and share of wrong answers kept when the lowest-scoring `share` is escalated."""
    w = keep_weights(score, share * len(score))
    wrong = corr < .5
    return float(np.mean(w * corr + (1 - w) * strong)), float(w[wrong].sum() / max(1, wrong.sum()))


def describe(score, corr, keep=None):
    lab = [bool(c >= .5) for c in corr]
    out = {"auroc": round(auroc(list(score), lab), 4),
           "auroc_ci": boot_ci(lambda i: auroc(list(score[i]), [lab[j] for j in i]), len(score))}
    if keep is not None:
        wrong = corr < .5
        out.update({"kept": round(float(keep.mean()), 4),
                    "kept_acc": round(float(corr[keep].mean()) if keep.any() else 0.0, 4),
                    "wrong_kept": round(float(keep[wrong].mean()) if wrong.any() else 0.0, 4)})
    return out


def gate_block(rows, hosted, extra_scores=None):
    """The gate (base agrees with two repeats and both transformed versions), plus other scores at the
    gate's own escalation share, with cascades against each hosted model."""
    corr = np.array([r["correct"]["base"] for r in rows], float)
    gscore = np.array([frac(r, EXTRA) for r in rows])
    keep = gscore >= 1 - 1e-9
    share = float(1 - keep.mean())
    out = {"n": len(rows), "base_acc": round(float(corr.mean()), 4), "escalated": round(share, 4)}
    st = {h: np.array([hosted[h][key(r)]["score"] for r in rows], float) for h in hosted if
          all(key(r) in hosted[h] for r in rows)}
    out["hosted_acc"] = {h: round(float(v.mean()), 4) for h, v in st.items()}
    scores = {"gate": gscore}
    scores.update(extra_scores or {})
    out["scores"] = {}
    for nm, s in scores.items():
        k = keep if nm == "gate" else None
        d = describe(s, corr, k)
        for h, v in st.items():
            if nm == "gate":
                d[f"cascade_{h}"] = round(float(np.mean(np.where(keep, corr, v))), 4)
                d[f"cascade_{h}_ci"] = boot_ci(lambda i: float(np.mean(np.where(keep[i], corr[i], v[i]))), len(rows))
            macc, mwk = matched(s, corr, v, share)
            d[f"matched_cascade_{h}"] = round(macc, 4)
            if h == "Opus 5.5":
                d["matched_wrong_kept"] = round(mwk, 4)
        out["scores"][nm] = d
    return out


R = {"reps": REPS}

# ------------------------------------------------------------------ R6b code
R["R6b_code"] = {}
for model, folder in {"Qwen3-8B": "data/runs/code_qwen", "Phi-4": "data/runs/code_phi"}.items():
    rows = jl(f"{folder}/code.jsonl")
    if not rows:
        continue
    extra = {"self_tests": np.array([float(r.get("selftest") or 0.0) for r in rows]),
             "four_repeats": np.array([frac(r, ["sc1", "sc2", "sc3", "sc4"]) for r in rows]),
             "semantic_entropy": np.array([entropy_score(r, ["sc1", "sc2", "sc3", "sc4"]) for r in rows]),
             "ptrue": np.array([float(r.get("ptrue") or 0.0) for r in rows])}
    b = gate_block(rows, HREV, extra)
    b["by_source"] = {src: round(float(np.mean([r["correct"]["base"] for r in rows if r["id"].startswith(src)])), 4)
                      for src in ("HumanEval", "Mbpp")}
    b["n_by_source"] = dict(collections.Counter(r["id"].split("/")[0] for r in rows))
    R["R6b_code"][model] = b

# ------------------------------------------------------------------ R6c fresh tasks
R["R6c_fresh"] = {"hosted_acc": {h: round(float(np.mean([r["score"] for k, r in HREV[h].items() if k[0] == "fresh"])), 4)
                                 for h in HOSTED},
                  "hosted_n": {h: sum(k[0] == "fresh" for k in HREV[h]) for h in HOSTED},
                  "hosted_usd": {h: round(sum(r.get("cost_usd") or 0 for k, r in HREV[h].items() if k[0] == "fresh"), 4)
                                 for h in HOSTED}, "models": {}}
for model, folder in {"Qwen3-8B": "data/runs/qwen_fresh", "Phi-4": "data/runs/phi_fresh"}.items():
    rows = jl(f"{folder}/fresh.jsonl")
    if rows:
        R["R6c_fresh"]["models"][model] = gate_block(rows, HREV)

# ------------------------------------------------------------------ R7b verifiers and R7d non-reasoning
VER = {"Qwen3-8B": {"local (Phi-4)": "data/runs/verify_qwen_by_phi",
                    "hosted (Haiku 5.5)": "data/review_runs/rv-api2/review_runs/verify_qwen_by_haiku"},
       "Phi-4": {"local (Qwen3-8B)": "data/runs/verify_phi_by_qwen",
                 "hosted (Haiku 5.5)": "data/review_runs/rv-api2/review_runs/verify_phi_by_haiku"}}
R["R7b_verifier"] = {}
for model, vers in VER.items():
    rows = read(MAIN[model])
    corr = np.array([r["correct"]["base"] for r in rows], float)
    gscore = np.array([frac(r, EXTRA) for r in rows])
    share = float(np.mean(gscore < 1 - 1e-9))
    opus = np.array([HMAIN["Opus 5.5"][key(r)]["score"] for r in rows], float)
    m = {"n": len(rows), "gate_escalated": round(share, 4)}
    gacc, gwk = matched(gscore, corr, opus, share)
    m["gate"] = {"auroc": round(auroc(list(gscore), [c >= .5 for c in corr]), 4),
                 "matched_cascade_Opus 5.5": round(gacc, 4), "matched_wrong_kept": round(gwk, 4)}
    for vname, folder in vers.items():
        vr = {key(r): r for r in read(folder)}
        have = [i for i, r in enumerate(rows) if key(r) in vr]
        sub = [rows[i] for i in have]
        c = corr[have]
        for field in ("vptrue", "verdict"):
            s = np.array([float(vr[key(r)].get(field) if vr[key(r)].get(field) is not None else 0.0) for r in sub])
            d = describe(s, c)
            acc, wk = matched(s, c, opus[have], share)
            d.update({"matched_cascade_Opus 5.5": round(acc, 4), "matched_wrong_kept": round(wk, 4)})
            if field == "verdict":
                keep = s >= .5
                d.update({"kept": round(float(keep.mean()), 4), "kept_acc": round(float(c[keep].mean()), 4),
                          "wrong_kept": round(float(keep[c < .5].mean()), 4)})
            m.setdefault(vname, {"n": len(sub)})[field] = d
        toks = sum(vr[key(r)].get("out_tokens") or 0 for r in sub)
        m[vname]["out_tokens_per_task"] = round(toks / max(1, len(sub)), 1)
        if "Haiku" in vname:
            # every task and the stored answer go to the provider; output tokens priced, input tokens estimated
            # from the hosted-only run's input tokens per task (task text) plus the answer's output tokens
            inp = sum((HMAIN["Haiku 5.5"][key(r)].get("input_tokens") or 0) + (r["out_tokens"].get("base") or 0)
                      for r in sub)
            pi, po = PRICE["claude-haiku-5-5"]
            m[vname]["usd_per_1000"] = round((inp * pi + toks * po) / 1e6 / len(sub) * 1000, 3)
            m[vname]["sent_to_provider"] = 1.0
        else:
            m[vname]["sent_to_provider"] = 0.0
    R["R7b_verifier"][model] = m

nt = read("data/runs/qwen_nothink")
if nt:
    q = {key(r): r for r in read(MAIN["Qwen3-8B"])}
    R["R7d_nothink"] = {"no_reasoning": gate_block(nt, HMAIN),
                        "reasoning": gate_block([q[key(r)] for r in nt if key(r) in q], HMAIN),
                        "out_tokens_base_mean": {
                            "no_reasoning": round(float(np.mean([r["out_tokens"].get("base") or 0 for r in nt])), 1),
                            "reasoning": round(float(np.mean([q[key(r)]["out_tokens"].get("base") or 0 for r in nt if key(r) in q])), 1)}}

# ------------------------------------------------------------------ R3 dev-only selection
THRESH = [1.0, 0.75, 0.5, 0.25]


def apply(rows, th, empty_escalate):
    corr = np.array([r["correct"]["base"] for r in rows], float)
    s = np.array([frac(r, EXTRA) for r in rows])
    keep = s >= th - 1e-9
    if empty_escalate:
        keep &= np.array([str(r["answers"].get("base") or "").strip() != "" for r in rows])
    return corr, keep


R["R3_dev_selection"] = {}
for model, dev in {"Qwen3-8B": "data/runs/dev_qwen", "Phi-4": "data/runs/dev_phi"}.items():
    drows = read(dev)
    if len(drows) < 600:
        continue
    hrows = read(MAIN[model])
    opus = np.array([HMAIN["Opus 5.5"][key(r)]["score"] for r in hrows], float)
    cand = {}
    for th in THRESH:
        for ee in (False, True):
            c, k = apply(drows, th, ee)
            cand[(th, ee)] = {"kept": float(k.mean()), "kept_err": float(1 - c[k].mean()) if k.any() else 0.0}
    ok = [kk for kk, v in cand.items() if v["kept_err"] <= 0.10]
    pick = max(ok, key=lambda kk: cand[kk]["kept"]) if ok else min(cand, key=lambda kk: cand[kk]["kept_err"])
    c, k = apply(hrows, *pick)
    R["R3_dev_selection"][model] = {
        "dev_n": len(drows), "candidates": {f"th={a},empty_escalate={b}": {x: round(y, 4) for x, y in v.items()}
                                           for (a, b), v in cand.items()},
        "picked": {"threshold": pick[0], "empty_escalate": pick[1]},
        "dev": {x: round(y, 4) for x, y in cand[pick].items()},
        "heldout": {"n": len(hrows), "kept": round(float(k.mean()), 4), "kept_err": round(float(1 - c[k].mean()), 4),
                    "wrong_kept": round(float(k[c < .5].mean()), 4),
                    "cascade_Opus 5.5": round(float(np.mean(np.where(k, c, opus))), 4)},
        "same_as_reported_gate": bool(pick[0] == 1.0)}

out = ROOT / "paper/stats_review3.json"
out.write_text(json.dumps(R, indent=1))
print("wrote", out)
