"""LaTeX tables for the second review round, from paper/stats_review2.json.
  python scripts/make_ist_tables_review2.py   -> paper/ist/tables/r2_*.tex
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / "paper/stats_review2.json").read_text())
OUT = ROOT / "paper/ist/tables"
MODELS = ["Qwen3-8B", "Phi-4"]
HOSTED = ["Haiku 5.5", "GPT-6.1 Sol", "Opus 5.5"]


def pc(x, d=1):
    return f"{100 * x:.{d}f}"


def ci(v, d=1):
    return f"[{100 * v[0]:.{d}f}, {100 * v[1]:.{d}f}]"


def write(name, body):
    (OUT / f"r2_{name}.tex").write_text(body.strip() + "\n")


# ---------------------------------------------------------------- R4 grid
lines = []
for tname, rr in [("none", r) for r in range(1, 5)] + [("T1", 0), ("T2", 0), ("T1+T2", 0), ("T1", 2), ("T2", 2)] + \
        [("T1+T2", r) for r in range(1, 5)]:
    cells = []
    for m in MODELS:
        g = next(x for x in S["R4_grid"][m]["grid"] if x["repeats"] == rr and x["transforms"] == tname)
        mark = r"$\star$" if g["pareto"] else ""
        cells.append(f"{g['gpu_hours_per_1000']:.2f} & {g['auroc']:.3f} & {pc(g['wrong_kept'])} & "
                     f"{pc(g['matched_wrong_kept'])} & {pc(g['cascade_Opus 5.5'])}{mark}")
    label = {"none": "--", "T1": "$T_1$", "T2": "$T_2$", "T1+T2": "$T_1,T_2$"}[tname]
    row = f"{rr} & {label} & {1 + rr + (2 if tname == 'T1+T2' else 1 if tname != 'none' else 0)} & " + " & ".join(cells) + r" \\"
    if rr == 2 and tname == "T1+T2":
        row = row  # reported design, marked with a star (no shading)
    lines.append(row)
write("grid", r"""
\begin{table*}[t]
\centering\scriptsize
\caption{Repeats $\times$ transformations (stored outputs, no new calls). $r$: further repeats of the unchanged task;
$T$: transformed versions; calls include the base answer. GPU-h: local GPU-hours per 1{,}000 tasks on one L40S,
from measured output tokens including rewriting calls. WK: wrong answers kept under unanimity; WK$_m$: at the full
gate's escalation share (Qwen3-8B 35.0\%, Phi-4 54.2\%); Casc.: cascade accuracy with Claude Opus 5.5 at the gate's own
unanimity point. $\star$: on the Pareto frontier of GPU-hours against cascade accuracy. Shaded: the five-call design.}
\label{tab:grid}
\begin{tabular}{@{}rlrrrrrrrrrrr@{}}
\toprule
& & & \multicolumn{5}{c}{Qwen3-8B} & \multicolumn{5}{c}{Phi-4}\\
$r$ & $T$ & calls & GPU-h & AUROC & WK & WK$_m$ & Casc. & GPU-h & AUROC & WK & WK$_m$ & Casc.\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

# ---------------------------------------------------------------- R2 dependence
D = S["R2_dependence"]
rows = []
for c, v in D["configs"].items():
    sp = D["within_config_split"].get(c, {})
    win = lambda t: "$T$" if t else "$R'$"  # noqa: E731
    dl = v.get("dlambda_ci95")
    dl_txt = f"[{dl[0]:.2f}, {dl[1]:.2f}]" if dl else "--"
    rows.append(f"{c} & {v['lambda_T']:.2f} & {v["lambda_R'"]:.2f} & {dl_txt} & {pc(v['m_T'])} & {pc(v["m_R'"])} & "
                f"{pc(v["k_R'"])} & {win(v['prop1_T_wins'])} & {win(v['prop2_T_wins'])} & "
                f"{win(v['actual_T_wins_rank_rule'])} ({100 * v['wrong_kept_diff_rank_rule']:+.1f}) & "
                f"{pc(sp.get('prop1', float('nan')), 0)} & {pc(sp.get('prop2', float('nan')), 0)}" + r" \\")
lo = D.get("leave_one_config_out", {})
lo_txt = (f"Leave one configuration out: {lo['correct']} of {lo['n']} correct, 95\\% CI {ci(lo['cp95'], 0)}."
          if "correct" in lo else "Leave-one-configuration-out needs four repeats for at least three configurations "
          "(runs 11--15 add them); it is reported when those runs are in.")
write("dependence", r"""
\begin{table*}[t]
\centering\scriptsize
\caption{The error-dependence decision rule. $\lambda$: selectivity of the transformed pair ($T$) and of two further
repeats ($R'$) after the first two repeats agree (Eq.~\ref{eq:selectivity}); $m$: extra escalation each pair causes;
$k_{R'}$: error rate of the $R'$ gate's kept set; CI: bootstrap over tasks within domain (2{,}000 resamples).
Predictions of Proposition~\ref{prop:equal} ($\lambda_T>\lambda_{R'}$)
and Proposition~\ref{prop:matched} (Eq.~\ref{eq:matched}), and the observed winner at matched escalation under the
gate's rank-by-agreement rule (difference in wrong answers kept, points; negative favours $T$). Split: share of 500
random half splits in which the rule estimated on one half predicts the winner on the other half. """ + lo_txt + r"""
The extra repeats exist only for the first run of each configuration, so every row uses that run (for the added models
it differs from the three-run means of Table~\ref{tab:models}). Qwen3-8B at temperature 1.0 is excluded: its extra
repeats covered only 832 of the 1{,}288 tasks within the time limit.}
\label{tab:dependence-oos}
\begin{tabular}{@{}lrrcrrrccccc@{}}
\toprule
Configuration & $\lambda_T$ & $\lambda_{R'}$ & 95\% CI of $\lambda_T-\lambda_{R'}$ & $m_T$ & $m_{R'}$ & $k_{R'}$ & Prop.~1 & Prop.~2 & Observed & Split P1 & Split P2\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

# ---------------------------------------------------------------- R3 selection
rows = []
names = {">=3of5": r"$\geq$3 of 5", ">=3of5+empty_rule": r"$\geq$3 of 5, empty rule", ">=4of5": r"$\geq$4 of 5",
         ">=4of5+empty_rule": r"$\geq$4 of 5, empty rule", ">=5of5": "5 of 5 (reported gate)", ">=5of5+empty_rule": "5 of 5, empty rule (sensitivity)"}
for k, lab in names.items():
    cells = []
    for m in MODELS:
        v = S["R3_selection"][m]["options_full_data"][k]
        cells.append(f"{pc(v['kept'])} & {pc(v['kept_err'])} & {pc(v['wrong_kept'])} & {pc(v['cascade_opus'])}")
    rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
cells = []
for m in MODELS:
    v = S["R3_selection"][m]["selection_aware"]
    cells.append(f"{pc(v['kept'])} & {pc(v['kept_err'])} & {pc(v['wrong_kept'])} & {pc(v['cascade_opus'])}")
rows.append(r"\midrule Selected on a random half, tested on the other (500 splits) & " + " & ".join(cells) + r" \\")
sel = "; ".join(f"{m}: reported gate chosen in {pc(S['R3_selection'][m]['selected_share'].get('>=5of5', 0), 0)}\\%, "
                f"unanimity with the empty rule in {pc(S['R3_selection'][m]['selected_share'].get('>=5of5+empty_rule', 0), 0)}\\%"
                for m in MODELS)
write("selection", r"""
\begin{table*}[t]
\centering\scriptsize
\caption{Choices made after held-out results were seen, and a selection-aware estimate. Rows: agreement threshold
(base answer plus agreeing additional answers) with and without the rule that an empty SQL result agrees with nothing.
Kept err.: error among kept answers; WK: wrong answers kept; Casc.: cascade accuracy with Claude Opus 5.5. The last row
selects, on a random half of the held-out tasks, the option with the most coverage whose kept error is at most 10\%,
and evaluates it on the other half (""" + sel + r""").}
\label{tab:selection}
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
& \multicolumn{4}{c}{Qwen3-8B} & \multicolumn{4}{c}{Phi-4}\\
Rule & Kept & Kept err. & WK & Casc. & Kept & Kept err. & WK & Casc.\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

# ---------------------------------------------------------------- R5a two-level bootstrap
rows = []
for m, v in S["R5a_two_level"]["models"].items():
    p = v["point_mean_over_runs"]
    c = v["ci"]
    rows.append(f"{m} & {len(v['runs'])} & {pc(p['kept'])} $\\pm$ {pc(p['kept_sd'])} & {pc(p['wrong_kept'])} $\\pm$ {pc(p['wrong_kept_sd'])} & "
                f"{ci(c['wrong_kept'])} & {ci(c['cascade_Opus 5.5'])} & {ci(c['diff_cascade|two repeats|Opus 5.5'])} & "
                f"{ci(c['diff_cascade|two transformed|Opus 5.5'])}" + r" \\")
write("twolevel", r"""
\begin{table*}[t]
\centering\scriptsize
\caption{Run-to-run variation and two-level bootstrap intervals (outer: tasks resampled within domain; inner: one run
drawn per task; $B=2{,}000$). Mean $\pm$ SD over runs; intervals in points. Last two columns: cascade accuracy of the
gate minus the equal-cost three-answer gates (two repeats; two transformed versions) at matched escalation with Claude
Opus 5.5. Every small model has three runs; runs 2 and 3 of every model are in the replication package.}
\label{tab:twolevel}
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
Small model & Runs & Kept (\%) & Wrong kept (\%) & Wrong kept CI & Cascade (Opus) CI & $-$ two repeats & $-$ two transformed\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

# ---------------------------------------------------------------- Holm / BH over the gate family
F = S["R5a_single_run_family"]
gates = list(F["by_model"]["Qwen3-8B"].keys())
gates = [g.split("|")[0] for g in gates if g.endswith("|Opus 5.5")]
rows = []
for g in gates:
    cells = []
    for m in MODELS:
        v = F["by_model"][m].get(f"{g}|Opus 5.5")
        if v is None:
            cells.append("& & &")
            continue
        sig = r"$^\dagger$" if v["holm"] < 0.05 else ""
        cells.append(f"{100 * v['diff']:+.1f} & {ci(v['ci'])} & {v['p']:.3f} & {v['holm']:.3f}{sig}")
    rows.append(f"{g} & " + " & ".join(cells) + r" \\")
write("holm", r"""
\begin{table*}[t]
\centering\scriptsize
\caption{Cascade accuracy of the gate minus each alternative at matched escalation with Claude Opus 5.5 (points),
with bootstrap $p$-values and Holm adjustment over the whole family of """ + str(F["size"]) + r""" comparisons
(gates $\times$ small models $\times$ hosted models; Benjamini--Hochberg values are in the replication package).
$^\dagger$: Holm-adjusted $p<0.05$.}
\label{tab:holm}
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
& \multicolumn{4}{c}{Qwen3-8B} & \multicolumn{4}{c}{Phi-4}\\
Alternative gate & Diff. & 95\% CI & $p$ & Holm & Diff. & 95\% CI & $p$ & Holm\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

# ---------------------------------------------------------------- R6a non-saturated pool
N = S["R6a_nonsaturated"]
rows = []
for m in MODELS:
    v = N["models"][m]
    o = v["ours_minus_opus_cascade"]
    rows.append(f"{m} & {v['n']} & {pc(v['kept'])} & {pc(v['kept_acc'])} & {pc(v['wrong_kept'])} & {v['auroc']:.3f} & "
                + " & ".join(f"{pc(v['cascade_' + t])}/{pc(v['strong_' + t])}" for t in HOSTED)
                + f" & {ci(o['four repeats']['ci'])} & {ci(o['semantic entropy (same five answers)']['ci'])}" + r" \\")
write("nonsat", r"""
\begin{table*}[t]
\centering\scriptsize
\caption{Headline metrics on the non-saturated pool: the domains where Claude Opus 5.5 alone scores below 0.95
(""" + ", ".join(N["pool"]) + r"""; excluded: """ + ", ".join(N["saturated"]) + r"""). Cascade/strong-alone accuracy per
hosted model (pooled). Last two columns: cascade accuracy of the gate minus four repeats and minus semantic entropy over
the same five answers, at matched escalation with Opus 5.5 (95\% CI, points).}
\label{tab:nonsat}
\begin{tabular}{@{}lrrrrrrrrrr@{}}
\toprule
Small model & $n$ & Kept & Kept acc. & Wrong kept & AUROC & Haiku 5.5 & GPT-6.1 Sol & Opus 5.5 & $-$ four repeats & $-$ sem. entropy\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

# ---------------------------------------------------------------- R7a cost scenarios
C = S["R7a_cost"]
hw = list(C["hardware_usd_per_hour"].keys())
rows = []
for h in hw:
    cells = []
    for m in MODELS:
        for t in HOSTED:
            cells.append(f"{C['models'][m]['by_hosted'][t][h]['ratio_to_hosted']:.2f}")
    rows.append(h.replace("$", r"\$") + " & " + " & ".join(cells) + r" \\")
rows.append(r"\midrule Break-even GPU price (\$/h) & " + " & ".join(
    f"{C['models'][m]['by_hosted'][t]['break_even_gpu_usd_per_hour']:.2f}" for m in MODELS for t in HOSTED) + r" \\")
rows.append(r"Hosted only (\$ per 1{,}000 tasks) & " + " & ".join(
    f"{C['models'][m]['by_hosted'][t]['hosted_only_usd_per_1000']:.2f}" for m in MODELS for t in HOSTED) + r" \\")
write("cost", r"""
\begin{table*}[t]
\centering\scriptsize
\caption{Cost scenarios: total cascade cost (local GPU time plus hosted calls for escalated tasks) divided by the cost
of calling the hosted model on every task; below 1 the cascade is cheaper. GPU-hours per 1{,}000 tasks: Qwen3-8B
""" + f"{C['models']['Qwen3-8B']['gpu_hours_per_1000']:.2f}, Phi-4 {C['models']['Phi-4']['gpu_hours_per_1000']:.2f}" + r""".
Rented prices are RunPod Secure Cloud on-demand rates after its September 2026 change. Break-even: the GPU price at
which the cascade costs the same as the hosted model alone. Fig.~\ref{fig:breakeven} varies hosted prices by $\pm$50\%.}
\label{tab:cost-scenarios}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
& \multicolumn{3}{c}{Qwen3-8B cascade} & \multicolumn{3}{c}{Phi-4 cascade}\\
Local hardware & Haiku 5.5 & GPT-6.1 Sol & Opus 5.5 & Haiku 5.5 & GPT-6.1 Sol & Opus 5.5\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

# ---------------------------------------------------------------- R7c leakage
L = S["R7c_leakage"]
doms = ["medicine", "science", "sql", "finance", "planning", "math", "law"]
rows = []
for d in doms:
    cells = []
    for m in MODELS:
        v = L["models"][m]["by_domain"][d]
        cells.append(f"{pc(v['escalated'])} & {pc(v['token_share_sent'])}" + (f" & {pc(v['rubric_share_sent'])}" if L["entities_available"] else ""))
    rows.append(f"{d} & " + " & ".join(cells) + r" \\")
cells = []
for m in MODELS:
    v = L["models"][m]
    c = f"{pc(v['escalated_share'])} & {pc(v['token_share_sent'])}"
    if L["entities_available"]:
        c += f" & {v['rubric_enrichment']:.2f} [{v['rubric_enrichment_ci'][0]:.2f}, {v['rubric_enrichment_ci'][1]:.2f}]"
    cells.append(c)
rows.append(r"\midrule All & " + " & ".join(cells) + r" \\")
ent_cols = "r" if L["entities_available"] else ""
ent_head = " & Sensitive" if L["entities_available"] else ""
tok = {m: L["models"][m] for m in MODELS}
write("leakage", r"""
\begin{table}[t]
\centering\scriptsize
\caption{What leaves the premises (\%). Escalated: share of tasks sent to the hosted model; Tokens: share of the
hosted-only input tokens that the cascade sends (hosted only: """ + f"{tok['Qwen3-8B']['hosted_only_tokens_per_1000'] / 1000:.0f}k" + r"""
input tokens per 1{,}000 tasks; Qwen3-8B cascade """ + f"{tok['Qwen3-8B']['cascade_tokens_per_1000'] / 1000:.0f}k" + r""",
Phi-4 cascade """ + f"{tok['Phi-4']['cascade_tokens_per_1000'] / 1000:.0f}k" + r""")."""
      + (r" Sensitive: share of the per-domain rubric entities sent; All row: enrichment ratio (share of entities sent over share of tasks sent) with a bootstrap 95\% CI." if L["entities_available"]
         else r" Sensitive-entity counts are not available for this run.") + r"""}
\label{tab:leakage}
\begin{tabular}{@{}lrr""" + ent_cols + "rr" + ent_cols + r"""@{}}
\toprule
& \multicolumn{""" + str(2 + bool(ent_cols)) + r"""}{c}{Qwen3-8B} & \multicolumn{""" + str(2 + bool(ent_cols)) + r"""}{c}{Phi-4}\\
Domain & Escalated & Tokens""" + ent_head + " & Escalated & Tokens" + ent_head + r"""\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- R10 risk control
R10 = S["R10_risk"]
rows = []
for a in ("0.05", "0.1", "0.15"):
    cells = []
    for m in MODELS:
        v = R10[m][a]
        cells.append(f"{pc(v['ltt_pooled_kept'])}/{pc(v['ltt_pooled_err'])}/{pc(v['ltt_pooled_viol'], 0)} & "
                     f"{pc(v['ltt_domain_kept'])}/{pc(v['ltt_domain_err'])}/{pc(v['ltt_domain_viol_mean_domain'], 0)} & "
                     f"{pc(v['conformal_kept'])}/{pc(v['conformal_err'])}/{pc(v['conformal_viol'], 0)}")
    rows.append(f"{a} & " + " & ".join(cells) + r" \\")
write("risk", r"""
\begin{table*}[t]
\centering\scriptsize
\caption{Risk control on the seven-answer score, calibrated on a random half and tested on the other (300 splits).
Each cell: kept share / error among kept answers / share of splits whose test-half kept error exceeds $\alpha$ (\%).
LTT: learn-then-test with a Clopper--Pearson bound, fixed-sequence from strict to lenient, $\delta=0.1$, pooled or per
domain (violation averaged over domains). Conformal: conformal selection with Benjamini--Hochberg at level $\alpha$,
which controls the expected kept error (false-discovery rate), not its tail.}
\label{tab:risk2}
\begin{tabular}{@{}rrrrrrr@{}}
\toprule
& \multicolumn{3}{c}{Qwen3-8B} & \multicolumn{3}{c}{Phi-4}\\
$\alpha$ & LTT pooled & LTT per domain & Conformal & LTT pooled & LTT per domain & Conformal\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")
print("wrote", sorted(p.name for p in OUT.glob("r2_*.tex")))
