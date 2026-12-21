"""Run review notebooks headless on a RunPod pod.

The pod's start command clones this repository and calls

    python scripts/runpod_runner.py 10_gpu_qwen8b_code_nothink_verifier [more notebooks ...]

It installs what the notebooks need, downloads BIRD, serves /workspace/domainharness on port 8000 (so the
results can be fetched through the pod's proxy address), converts each notebook's job cells to plain Python and
runs the notebooks one after another (GPU) or side by side (API and CPU). It writes status.json as it goes and
results.zip at the end, and stops the pod 30 minutes after finishing.
Keys come from the pod's environment: HF_TOKEN, ANTHROPIC_API_KEY, OPENAI_API_KEY.
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "/workspace/domainharness"
RES = f"{BASE}/review_runs"
LOGS = f"{BASE}/logs"
STATUS = f"{BASE}/status.json"


def sh(cmd, **kw):
    print("+", cmd, flush=True)
    return subprocess.run(cmd, shell=True, **kw)


def status(**kw):
    s = json.load(open(STATUS)) if os.path.exists(STATUS) else {}
    s.update(kw, updated=time.strftime("%Y-%m-%d %H:%M:%S"))
    rows = {}
    for d in sorted(glob.glob(f"{RES}/**/", recursive=True)):
        n = sum(1 for f in glob.glob(d + "*.jsonl") if not f.endswith("items.jsonl") for _ in open(f))
        if n:
            rows[d.replace(RES + "/", "")] = n
    s["rows"] = rows
    json.dump(s, open(STATUS, "w"), indent=1)


def setup(notebooks):
    os.makedirs(RES, exist_ok=True); os.makedirs(LOGS, exist_ok=True)
    # serve results first, so progress is visible while installing
    subprocess.Popen([sys.executable, "-m", "http.server", "8000", "--directory", BASE],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    status(stage="installing", notebooks=notebooks, done=False)
    gpu = any(n.startswith("1") for n in notebooks)
    pkgs = '-e . math-verify sympy evalplus' + (' "vllm==0.34.0"' if gpu else "")
    sh(f"pip install -q {pkgs}", cwd=ROOT, check=True)
    if any(n.startswith("22") for n in notebooks):
        sh("pip install -q presidio-analyzer spacy && python -m spacy download en_core_web_lg", check=True)
    # results from an earlier pod, committed under data/review_runs/<pod>/review_runs, so finished items are skipped
    seed = f"{ROOT}/data/review_runs/{os.environ.get('POD_NAME', '')}/review_runs"
    if os.environ.get("POD_NAME") and os.path.isdir(seed):
        shutil.copytree(seed, RES, dirs_exist_ok=True)
    os.environ["DH_CACHE"] = f"{BASE}/cache"
    os.environ["BIRD_DIR"] = bird = f"{BASE}/bird_minidev"
    if not os.path.exists(bird + "/mini_dev_sqlite.json"):
        sh("wget -q -O /tmp/minidev.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip", check=True)
        zipfile.ZipFile("/tmp/minidev.zip").extractall("/tmp/minidev")
        os.makedirs(bird, exist_ok=True)
        shutil.copy(glob.glob("/tmp/minidev/**/mini_dev_sqlite.json", recursive=True)[0], bird)
        shutil.copytree(glob.glob("/tmp/minidev/**/dev_databases", recursive=True)[0], bird + "/dev_databases",
                        dirs_exist_ok=True)


def to_python(nb_name):
    """The notebook's cells after Setup, as a plain Python script (IPython lines converted, Colab paths replaced)."""
    nb = json.load(open(f"{ROOT}/notebooks/{nb_name}.ipynb"))
    out = ["import os, subprocess, json, time, glob, sys",
           f"BASE = {BASE!r}; RES = {RES!r}",
           "def clear_output(wait=False): pass"]
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        title = src.splitlines()[0] if src else ""
        if "Setup (run every session)" in title or "Zip this notebook" in title or "Progress of every" in title:
            continue
        # CELL_FILTER keeps only the job cells whose title contains it (to split one notebook over two pods)
        cf = os.environ.get("CELL_FILTER")
        if cf and ("cap " in title) and cf not in title:
            continue
        lines = []
        for line in src.splitlines():
            if line.strip().startswith("from IPython.display import"):
                continue
            m = re.match(r"^(\s*)!(.*)$", line)
            if m:
                ind, cmd = m.groups()
                line = f'{ind}subprocess.run(f"""{cmd}""", shell=True)'
            elif line.strip().startswith("%"):
                continue
            lines.append(line.replace("/content/logs", LOGS).replace("/content/", "/workspace/"))
        out.append(f"print('=== {nb_name}: ' + {title!r}, flush=True)")
        out.append("\n".join(lines))
    return "\n\n".join(out) + "\n"


def main(notebooks):
    os.chdir(ROOT)
    setup(notebooks)
    status(stage="running")
    gpu = [n for n in notebooks if n.startswith("1")]
    other = [n for n in notebooks if not n.startswith("1")]
    procs = []
    for n in other:  # API and CPU notebooks run side by side
        path = f"/tmp/{n}.py"; open(path, "w").write(to_python(n))
        procs.append((n, subprocess.Popen([sys.executable, path], cwd=ROOT, stdout=open(f"{LOGS}/{n}.log", "a"),
                                          stderr=subprocess.STDOUT)))
    results = {}
    for n in gpu:  # GPU notebooks share the one GPU, so they run in turn
        path = f"/tmp/{n}.py"; open(path, "w").write(to_python(n))
        status(stage=f"running {n}")
        r = subprocess.run([sys.executable, path], cwd=ROOT, stdout=open(f"{LOGS}/{n}.log", "a"),
                           stderr=subprocess.STDOUT)
        results[n] = r.returncode
    while any(p.poll() is None for _, p in procs):
        status(stage="running API/CPU notebooks"); time.sleep(60)
    results.update({n: p.returncode for n, p in procs})
    shutil.make_archive(f"{BASE}/results", "zip", BASE, "review_runs")
    shutil.make_archive(f"{BASE}/logs", "zip", BASE, "logs")
    status(stage="finished", done=True, returncodes=results)
    # stop (not terminate) the pod after 30 idle minutes, so a forgotten pod does not keep billing GPU time;
    # /workspace is a volume, so the results survive the stop
    time.sleep(30 * 60)
    pod = os.environ.get("RUNPOD_POD_ID")
    if pod:
        sh(f"runpodctl stop pod {pod}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--print":
        print(to_python(sys.argv[2]))
    else:
        main(sys.argv[1:])
