"""Claude answers for the new tasks (items 300 to 500 of five benchmarks, and the 200 easier scheduling tasks), run on a
RunPod pod. Stops when the cost recorded in the rows passes BUDGET dollars."""
import glob
import json
import os
import subprocess
import sys
import time

OUT = sys.argv[1]
BUDGET = float(os.environ.get("BUDGET", "17"))
SETS = [(d, 500, 300) for d in ("medicine", "sql", "finance", "planning", "math")] + [("fresh_easy", 200, 0)]


def cost():
    return sum(json.loads(l).get("cost_usd") or 0 for f in glob.glob(f"{OUT}/*/*.jsonl") for l in open(f) if l.endswith("\n"))


for attempt in range(3):
    for model in ("anthropic:claude-haiku-5-5", "anthropic:claude-opus-5-5"):
        procs = [subprocess.Popen([sys.executable, "-m", "dh.run", "--domain", d, "--model", model, "--condition", "cot", "--n",
                                   str(n), "--skip", str(s), "--out", OUT, "--workers", "6"]) for d, n, s in SETS]
        while any(p.poll() is None for p in procs):
            time.sleep(5)
            if cost() > BUDGET:
                for p in procs:
                    p.kill()
                sys.exit(f"budget reached: {cost():.2f}")
        print(time.strftime("%H:%M"), model, f"cost so far {cost():.2f}", flush=True)
