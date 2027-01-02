"""Tables of the referee round. python scripts/make_jss_tables.py  (reads paper/stats_review4.json)"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / "paper/stats_review4.json").read_text())
C, B = S["C_error_kinds_four_repeats"], S["B_configs"]
rows = []
for c, v in C.items():
    n = v["wrong"]
    pc = lambda k: f"{100 * v[k] / n:.1f}"
    b = B[c]
    name = c.replace(", partial", f", {b['n']} tasks") if "partial" in c else c
    name = name.replace("(T=", r"(temp.\ ")
    p = v["mcnemar_p"]
    rows.append(f"{name} & {n} & {pc('removed_by_first_two_repeats')} & {pc('of_those_also_removed_by_further_repeats')} & "
                f"{pc('removed_only_by_transformations')} & {pc('removed_only_by_further_repeats')} & {pc('survive_everything')} & "
                f"{'$<$0.001' if p < .001 else f'{p:.2f}'} & {b['wrong_kept_diff_points']:.1f} "
                f"[{b['wrong_kept_diff_ci95_points'][0]:.1f}, {b['wrong_kept_diff_ci95_points'][1]:.1f}] \\\\")
(ROOT / "paper/jss/tables/r4_error_kinds.tex").write_text("\n".join(rows) + "\n")
print("\n".join(rows))
