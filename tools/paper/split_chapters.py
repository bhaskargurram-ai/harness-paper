"""Copy a one-file paper into the chapters/ layout that humanize-ml-paper's check_paper.py reads. Usage: split_chapters.py main.tex outdir"""
import re, sys, os
s = open(sys.argv[1]).read(); out = sys.argv[2]; os.makedirs(out + "/chapters", exist_ok=True)
a, b = s.index(r"\begin{abstract}"), s.index(r"\end{abstract}")
body = s[s.index(r"\section{Introduction}"):s.index(r"\section*{CRediT")]
parts = re.split(r"(?=\\section\{)", body)
names = {"Introduction": "1_introduction", "Background": "2_preliminary", "The agreement": "3_methodology",
         "Study design": "4_experiments_design", "Results": "5_experiments", "Discussion": "6_experiments_discussion",
         "Threats": "7_experiments_threats", "Ethical": "8_conclusion_ethics", "Conclusion": "9_conclusion"}
files = [("0_abstract", s[a + 16:b])]
for p in parts:
    if p.strip():
        t = re.match(r"\\section\{([^}]*)\}", p)[1]
        files.append((next(v for k, v in names.items() if t.startswith(k)), p))
for n, t in files:
    open(f"{out}/chapters/{n}.tex", "w").write(t)
open(out + "/main.tex", "w").write("\\documentclass{article}\\begin{document}\n" + "\n".join(f"\\input{{chapters/{n}}}" for n, _ in files) + "\n\\end{document}\n")
