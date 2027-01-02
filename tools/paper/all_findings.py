"""Print every paper-sharpener self-check finding, not only the blocking ones. Usage: all_findings.py TOOLS_DIR main.tex"""
import sys, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, sys.argv[1])
import run
order = {"free": 0, "lookup": 1, "rework": 2}
fs = run.scan([sys.argv[2]], stage="submission")
for f in sorted(fs, key=lambda x: (not x.get("blocks"), x["line"])):
    print(f"{'BLOCK' if f.get('blocks') else 'note '} line {f['line']:4d} [{f.get('cost')}] {f['rule']}: {f['text'][:260]}")
print(len(fs), "findings")
