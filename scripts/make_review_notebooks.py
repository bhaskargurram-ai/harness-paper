"""Writes the Colab notebooks for the second review round (notebooks/1x_gpu_*, 2x_api_*).
  python scripts/make_review_notebooks.py

Every notebook is resumable (finished items are skipped), writes straight to Google Drive, and has a time
cap per job so that all of them finish within about 6 hours when run side by side.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRANCH = "claude/review-gap-experiments"
SEVEN = "medicine science sql finance planning math law"
GATE_DOMAINS = SEVEN + " fresh"


def nb(cells):
    out = []
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            c.update(outputs=[], execution_count=None)
        out.append(c)
    return {"cells": out, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5}


SETUP = r'''
# @title Setup (run every session): Drive, repo, packages, keys, BIRD
import os, subprocess, json, time, glob
from google.colab import drive, userdata
drive.mount("/content/drive")
BASE = "/content/drive/MyDrive/domainharness"
RES = f"{BASE}/review_runs"; os.makedirs(RES, exist_ok=True)
if not os.path.exists("/content/harness-paper"):
    !git clone -q -b __BRANCH__ https://github.com/bhaskargurram-ai/harness-paper /content/harness-paper
else:
    !git -C /content/harness-paper pull -q
%cd /content/harness-paper
!git log --oneline -1
!pip install -q __PIP__
for k in __KEYS__:
    try: os.environ[k] = userdata.get(k)
    except Exception: print("missing Colab secret:", k)
os.environ["DH_CACHE"] = f"{BASE}/cache"
os.environ["BIRD_DIR"] = f"{BASE}/bird_minidev"
if not os.path.exists(os.environ["BIRD_DIR"] + "/mini_dev_sqlite.json"):
    !wget -q -O /content/minidev.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip
    import zipfile, shutil
    zipfile.ZipFile("/content/minidev.zip").extractall("/content/minidev")
    os.makedirs(os.environ["BIRD_DIR"], exist_ok=True)
    shutil.copy(glob.glob("/content/minidev/**/mini_dev_sqlite.json", recursive=True)[0], os.environ["BIRD_DIR"])
    shutil.copytree(glob.glob("/content/minidev/**/dev_databases", recursive=True)[0],
                    os.environ["BIRD_DIR"] + "/dev_databases", dirs_exist_ok=True)
print("BIRD:", os.listdir(os.environ["BIRD_DIR"]))
'''

GPU_CHECK = r'''
# @title GPU check: stop if the memory is below what this notebook needs
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mem = int(subprocess.run("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits", shell=True,
                         capture_output=True, text=True).stdout.split()[0])
assert mem >= __MINMEM__ * 1000, f"this notebook needs a GPU with at least __MINMEM__ GB (got {mem} MB): change the runtime type"
'''

SERVE = r'''
# @title vLLM server helper and job runner
import urllib.request
os.makedirs("/content/logs", exist_ok=True)
SRV = {"proc": None, "model": None}
def serve(model, ctx):
    if SRV["model"] == model:
        return
    if SRV["proc"]:
        SRV["proc"].kill(); time.sleep(20)
    log = open(f"/content/logs/vllm_{model.split('/')[-1]}.log", "w")
    SRV["proc"] = subprocess.Popen(["python", "-m", "vllm.entrypoints.openai.api_server", "--model", model,
                                    "--max-model-len", str(ctx), "--port", "8001", "--gpu-memory-utilization", "0.92",
                                    "--max-num-seqs", "128"], stdout=log, stderr=subprocess.STDOUT)
    for _ in range(180):
        try:
            urllib.request.urlopen("http://localhost:8001/v1/models"); break
        except Exception:
            time.sleep(10)
    else:
        print(open(log.name).read()[-3000:]); raise RuntimeError("vLLM did not start")
    SRV["model"] = model
    print("serving", model)

def job(name, model, ctx, max_tokens, minutes, args, temp=None, think=True, domains=None, lo=100, hi=300):
    """One probe job, written to Drive under review_runs/<name>; resumes where it stopped."""
    serve(model, ctx)
    env = dict(os.environ, DH_PROBE_MAX_TOKENS=str(max_tokens), DH_THINK="1" if think else "0")
    env.pop("DH_TEMPERATURE", None)
    if temp is not None:
        env["DH_TEMPERATURE"] = str(temp)
    dom = f"--domains {domains}" if domains else ""
    cmd = (f"python -m dh.probe --model 'vllm:{model}@http://localhost:8001/v1' --out '{RES}/{name}' "
           f"--lo {lo} --hi {hi} --workers 100 --no-text --minutes {minutes} {dom} {args}")
    print(time.strftime("%H:%M"), "start", name); t0 = time.time()
    with open(f"/content/logs/{name}.log", "a") as log:
        subprocess.run(cmd, shell=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    n = sum(1 for f in glob.glob(f"{RES}/{name}/*.jsonl") if not f.endswith("items.jsonl") for l in open(f) if l.strip())
    print(time.strftime("%H:%M"), "done", name, f"{n} rows, {(time.time()-t0)/60:.0f} min")
    !tail -3 /content/logs/{name}.log
'''

PROGRESS = r'''
# @title Progress of every review run in Drive (safe to run any time, from any notebook)
for d in sorted(glob.glob(f"{RES}/*/")):
    n = sum(1 for f in glob.glob(d + "*.jsonl") if not f.endswith("items.jsonl") for l in open(f) if l.strip())
    print(f"{os.path.basename(d[:-1]):<28} {n:>5} rows")
'''

ZIP = r'''
# @title Zip this notebook's results (upload the zip to the project thread, or leave it in Drive)
import shutil
shutil.make_archive(f"{BASE}/__ZIPNAME__", "zip", RES, base_dir=None)
print("wrote", f"{BASE}/__ZIPNAME__.zip")
'''


def gpu_notebook(fname, title, intro, minmem, jobs):
    cells = [("markdown", f"# {title}\n\n{intro}\n\nRuntime: **GPU with at least {minmem} GB** (Runtime > Change runtime type). "
              "Colab secrets needed: `HF_TOKEN` (gated Llama and Gemma weights need their licence accepted on Hugging Face). "
              "Everything is written to `MyDrive/domainharness/review_runs/` and every job resumes if the session drops: "
              "rerun Setup, then the job cell."),
             ("code", SETUP.replace("__BRANCH__", BRANCH)
              .replace("__PIP__", '-e . "vllm==0.34.0" math-verify sympy evalplus')
              .replace("__KEYS__", '["HF_TOKEN"]')),
             ("code", GPU_CHECK.replace("__MINMEM__", str(minmem))),
             ("code", SERVE)]
    for title_j, code in jobs:
        cells.append(("code", f"# @title {title_j}\n{code}"))
    cells += [("code", PROGRESS), ("code", ZIP.replace("__ZIPNAME__", fname.replace(".ipynb", "")))]
    (ROOT / "notebooks" / fname).write_text(json.dumps(nb(cells), indent=1))


Q8, PHI = "Qwen/Qwen3-8B", "microsoft/phi-4"
gpu_notebook(
    "10_gpu_qwen8b_code_nothink_verifier.ipynb", "10 · GPU A: Qwen3-8B code domain, non-reasoning run, local verifier",
    "Review items **R6b** (SE-native code tasks: HumanEval+ and MBPP+, items after the first 100), **R7d** "
    "(Qwen3-8B with reasoning switched off) and **R7b, local** (Qwen3-8B judges Phi-4's stored base answers, so no "
    "data leaves the premises). About 4.5 hours on an A100.", 40,
    [("R6b: code domain, Qwen3-8B (base, 4 repeats, 2 transformed, self-tests, self-verdict, P(True)); cap 150 min",
      f'job("code_qwen", "{Q8}", 32768, 8000, 150, "--mode full", domains="code", lo=100, hi=0)'),
     ("R7d: Qwen3-8B without reasoning, five answers per task, held-out and fresh tasks; cap 60 min",
      f'job("qwen_nothink", "{Q8}", 32768, 2000, 60, "--mode gate", think=False, domains="{GATE_DOMAINS}")'),
     ("R7b (local): Qwen3-8B's verdict on Phi-4's stored base answers; cap 60 min",
      f'job("verify_phi_by_qwen", "{Q8}", 32768, 8000, 60, "--verify data/more_phi4", domains="{SEVEN}")')])
gpu_notebook(
    "11_gpu_qwen8b_third_run.ipynb", "11 · GPU B: Qwen3-8B third run and two more repeats at temperature 1.0",
    "Review items **R5b** (a third independent run for Qwen3-8B, held-out and fresh tasks) and **R2** (two more "
    "repeats on the temperature-1.0 run, so the repeats' selectivity can be estimated there). About 5 hours on an A100.", 40,
    [("R5b: Qwen3-8B third run (five answers per task); cap 240 min",
      f'job("qwen_seed3", "{Q8}", 32768, 8000, 240, "--mode gate", domains="{GATE_DOMAINS}")'),
     ("R2: two more repeats for the temperature-1.0 run; cap 60 min",
      f'job("qwen_t10_more", "{Q8}", 32768, 8000, 60, "--more data/runs/qwen_t10", temp=1.0, domains="{SEVEN}")')])
gpu_notebook(
    "12_gpu_phi4_code_verifier_temps.ipynb", "12 · GPU C: Phi-4 code domain, local verifier, temperature repeats",
    "Review items **R6b** (Phi-4 on the code tasks), **R7b, local** (Phi-4 judges Qwen3-8B's stored base answers) and "
    "**R2** (two more repeats on the temperature 0.3 and 0.6 runs). About 3.5 hours on an A100.", 40,
    [("R6b: code domain, Phi-4; cap 90 min",
      f'job("code_phi", "{PHI}", 16384, 4000, 90, "--mode full", domains="code", lo=100, hi=0)'),
     ("R7b (local): Phi-4's verdict on Qwen3-8B's stored base answers; cap 45 min",
      f'job("verify_qwen_by_phi", "{PHI}", 16384, 4000, 45, "--verify data/more_qwen3_8b", domains="{SEVEN}")'),
     ("R2: two more repeats for the temperature 0.3 and 0.6 runs; cap 40 min each",
      f'job("phi_t03_more", "{PHI}", 16384, 4000, 40, "--more data/runs/phi_t03", temp=0.3, domains="{SEVEN}")\n'
      f'job("phi_t06_more", "{PHI}", 16384, 4000, 40, "--more data/runs/phi_t06", temp=0.6, domains="{SEVEN}")')])
gpu_notebook(
    "16_gpu_dev_split.ipynb", "16 · GPU G: development-split outputs for the threshold check",
    "Review item **R3, step 2**: the agreement threshold and the empty-result rule are chosen on the development "
    "split alone (the first 100 items of each domain after the seeded shuffle; first 20 per LegalBench task) and then "
    "applied once to the held-out tasks. This runs the five-answer gate for both main small models on those 700 "
    "development tasks at their native temperatures. About 2.5 hours on an A100.", 40,
    [("R3: Qwen3-8B on the development split (five answers per task); cap 150 min",
      f'job("dev_qwen", "{Q8}", 32768, 8000, 150, "--mode gate", domains="{SEVEN}", lo=0, hi=100)'),
     ("R3: Phi-4 on the development split (five answers per task); cap 45 min",
      f'job("dev_phi", "{PHI}", 16384, 4000, 45, "--mode gate", domains="{SEVEN}", lo=0, hi=100)')])
for fname, title, model, short, mem, ctx, mt, cap, hrs in [
        ("13_gpu_llama_runs.ipynb", "13 · GPU D: Llama-3.2-3B and Llama-3.1-8B, runs 2 and 3", None, None, 24, 16384, 4000, 50, "about 5 hours on an L4, 3 on an A100"),
        ("14_gpu_gemma12b_runs.ipynb", "14 · GPU E: Gemma-3-12B, runs 2 and 3", "google/gemma-3-12b-it", "gemma12b", 40, 16384, 4000, 100, "about 4 hours on an A100"),
        ("15_gpu_qwen30b_runs.ipynb", "15 · GPU F: Qwen3-30B-A3B, runs 2 and 3", "Qwen/Qwen3-30B-A3B", "qwen30b", 80, 32768, 8000, 120, "about 5 hours on an H100 or A100 80GB")]:
    models = ([("meta-llama/Llama-3.2-3B-Instruct", "llama3b"), ("meta-llama/Llama-3.1-8B-Instruct", "llama8b")]
              if model is None else [(model, short)])
    jobs = []
    for m, s in models:
        jobs.append((f"R5b: {s} runs 2 and 3 (five answers per task); cap {cap} min each",
                     f'job("{s}_seed2", "{m}", {ctx}, {mt}, {cap}, "--mode gate", domains="{GATE_DOMAINS}")\n'
                     f'job("{s}_seed3", "{m}", {ctx}, {mt}, {cap}, "--mode gate", domains="{GATE_DOMAINS}")'))
        jobs.append((f"R2: two more repeats on {s}'s first run (for its repeat selectivity); cap {cap // 2} min",
                     f'job("{s}_more", "{m}", {ctx}, {mt}, {cap // 2}, "--more data/runs/{s}", domains="{SEVEN}")'))
    gpu_notebook(fname, title, "Review items **R5b** (at least three runs for every model behind a headline claim) "
                 f"and **R2** (repeat selectivity for every model). Time: {hrs}.", mem, jobs)

# ---------------------------------------------------------------- API and CPU notebooks
API_SETUP = SETUP.replace("__BRANCH__", BRANCH).replace("__PIP__", "-e . evalplus math-verify sympy") \
    .replace("__KEYS__", '["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "HF_TOKEN"]')
PARALLEL = r'''
# @title Start every job in parallel (returns at once; the next cell shows progress)
os.makedirs("/content/logs", exist_ok=True)
procs = {}
for name, cmd in JOBS.items():
    procs[name] = subprocess.Popen(cmd, shell=True, stdout=open(f"/content/logs/{name}.log", "a"), stderr=subprocess.STDOUT)
    print("started", name)
'''
WATCH = r'''
# @title Progress (updates every 60 s until every job finishes; safe to interrupt and rerun)
from IPython.display import clear_output
while True:
    clear_output(wait=True)
    for name, p in procs.items():
        print(f"{name:<32} {'running' if p.poll() is None else 'finished'}")
        !tail -1 /content/logs/{name}.log
    for d in sorted(glob.glob(f"{RES}/**/", recursive=True)):
        n = sum(1 for f in glob.glob(d + "*.jsonl") if not f.endswith("items.jsonl") for l in open(f) if l.strip())
        if n: print(f"  {d.replace(RES, '')[:60]:<60} {n:>5} rows")
    if all(p.poll() is not None for p in procs.values()): break
    time.sleep(60)
'''


def api_notebook(fname, title, intro, jobs_code, extra=None):
    cells = [("markdown", f"# {title}\n\n{intro}\n\nRuntime: **CPU** is enough. Colab secrets: `ANTHROPIC_API_KEY`, "
              "`OPENAI_API_KEY`, `HF_TOKEN`. Results go to `MyDrive/domainharness/review_runs/`; reruns skip finished items."),
             ("code", API_SETUP),
             ("code", "# @title Pre-check. Stop if it prints PRE-CHECK FAILED.\n"
                      "!python -m dh.preflight --models anthropic:claude-haiku-5-5 anthropic:claude-opus-5-5 openai:gpt-6.1-sol"),
             ("code", jobs_code), ("code", PARALLEL), ("code", WATCH)]
    cells += extra or []
    cells.append(("code", ZIP.replace("__ZIPNAME__", fname.replace(".ipynb", ""))))
    (ROOT / "notebooks" / fname).write_text(json.dumps(nb(cells), indent=1))


api_notebook(
    "20_api_hosted_fresh_and_code.ipynb", "20 · API A: hosted answers on the fresh tasks and the code tasks",
    "Review items **R6c** (the three hosted models answer the 200 fresh scheduling tasks: 600 calls) and **R6b** "
    "(hosted answers for the code tasks after the first 100, so cascade accuracy can be computed: about 1,600 calls). "
    "About 30 to 60 minutes.",
    r'''
# @title Jobs (model -> parallel calls; lower the numbers if the log shows many rate-limit waits)
MODELS = {"anthropic:claude-haiku-5-5": 32, "anthropic:claude-opus-5-5": 24, "openai:gpt-6.1-sol": 16}
JOBS = {}
for m, w in MODELS.items():
    short = m.split(":")[1]
    JOBS[f"fresh_{short}"] = (f"python -m dh.run --domain fresh --model {m} --condition cot --n 300 --skip 100 "
                              f"--out '{RES}/hosted' --workers {w} --ramp 60")
    JOBS[f"code_{short}"] = (f"python -m dh.run --domain code --model {m} --condition cot --n 0 --skip 100 "
                             f"--out '{RES}/hosted' --workers {w} --ramp 60")
''')
api_notebook(
    "21_api_hosted_verifier.ipynb", "21 · API B: hosted-verifier baseline",
    "Review item **R7b** (hosted): Claude Haiku 5.5 receives each task and the small model's stored base answer and "
    "returns a correct/incorrect verdict and P(yes). 2,576 verdicts (1,288 tasks x 2 small models). Every task reaches "
    "the provider, which is the point of the comparison. About 30 to 45 minutes.",
    r'''
# @title Jobs
HAIKU = "anthropic:claude-haiku-5-5"
JOBS = {
    "verify_qwen_by_haiku": f"python -m dh.probe --model {HAIKU} --verify data/more_qwen3_8b --out '{RES}/verify_qwen_by_haiku' "
                            "--lo 100 --hi 300 --workers 48 --no-text --domains __SEVEN__",
    "verify_phi_by_haiku": f"python -m dh.probe --model {HAIKU} --verify data/more_phi4 --out '{RES}/verify_phi_by_haiku' "
                           "--lo 100 --hi 300 --workers 48 --no-text --domains __SEVEN__",
}
'''.replace("__SEVEN__", SEVEN))
api_notebook(
    "22_cpu_leakage_entities.ipynb", "22 · CPU: sensitive entities in the task texts (leakage proxy)",
    "Review item **R7c**: counts personal and sensitive entities in every held-out task text (Presidio and spaCy, plus "
    "a per-domain rubric), so the leakage of each system can be measured as entities sent to the provider. No API "
    "calls. About 20 minutes. When it finishes, the file `review_runs/leakage/entities.jsonl` is all that is needed.",
    r'''
# @title Install the detectors
!pip install -q presidio-analyzer spacy
!python -m spacy download -q en_core_web_lg
JOBS = {"leakage": f"python scripts/leakage_entities.py --out '{RES}/leakage/entities.jsonl'"}
''')
print("notebooks written")
