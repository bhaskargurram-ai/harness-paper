"""Runs on a RunPod pod: the jobs of spark/jobs_part3.txt named in CHAINS, one model server at a time.

CHAINS: chains separated by spaces, jobs of a chain separated by commas. Jobs of a chain run one after another (a
"_more" job needs the rows of its base job); chains of the same model run side by side on one server.
"""
import glob
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

W = "/workspace"
PUB, RES = f"{W}/pub", f"{W}/res"
ALL = "medicine science sql finance planning math law"
WORKERS = int(os.environ.get("WORKERS", "300"))
SEQS = os.environ.get("MAX_SEQS", "256")
GPUS = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.split("GPU ")) - 1
DEADLINE = time.time() + 3600 * float(os.environ.get("MAXH", "3")) - 600


def jobs():
    out = {}
    for line in open("spark/jobs_part3.txt"):
        if line.startswith("#") or "|" not in line:
            continue
        _, name, model, ctx, mt, temp, doms, lo, hi, total, sets, args = [x.strip() for x in line.split("|")]
        out[name] = dict(name=name, model=model, ctx=ctx, mt=mt, temp=temp, doms=ALL if doms == "ALL" else doms, lo=lo,
                         hi=hi, total=int(total), sets=[] if sets == "-" else sets.split(), args=args.replace("OUT/", RES + "/"))
    return out


def rows(name):
    return sum(sum(1 for _ in open(p)) for p in glob.glob(f"{RES}/{name}/*.jsonl") if not p.endswith("items.jsonl"))


def up():
    try:
        urllib.request.urlopen("http://localhost:8001/v1/models", timeout=10)
        return True
    except Exception:
        return False


def run(job):
    if os.path.isdir(f"data/part3/{job['name']}"):  # rows of an unfinished earlier run
        subprocess.run(["cp", "-rn", f"data/part3/{job['name']}", f"{RES}/"])
    env = dict(os.environ, DH_PROBE_MAX_TOKENS=job["mt"], DH_THINK="1", **dict(s.split("=", 1) for s in job["sets"]))
    if job["temp"] != "-":
        env["DH_TEMPERATURE"] = job["temp"]
    for _ in range(4):
        left = (DEADLINE - time.time()) / 60
        if rows(job["name"]) >= job["total"] or left < 2 or not up():
            break
        cmd = [sys.executable, "-m", "dh.probe", "--model", f"vllm:{job['model']}@http://localhost:8001/v1", "--out",
               f"{RES}/{job['name']}", "--lo", job["lo"], "--hi", job["hi"], "--workers", str(WORKERS), "--no-text",
               "--minutes", f"{left:.0f}", "--domains", *job["doms"].split(), *job["args"].split()]
        with open(f"{PUB}/{job['name']}.log", "a") as f:
            subprocess.run(cmd, env=env, stdout=f, stderr=f)
    print(time.strftime("%H:%M"), job["name"], rows(job["name"]), "of", job["total"], flush=True)


def main():
    table = jobs()
    chains = [[table[n] for n in c.split(",")] for c in os.environ["CHAINS"].split()]
    for model in dict.fromkeys(c[0]["model"] for c in chains):
        log = open(f"{PUB}/vllm_{model.split('/')[-1]}.log", "a")
        srv = subprocess.Popen([sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model, "--port", "8001",
                                "--max-model-len", next(c[0]["ctx"] for c in chains if c[0]["model"] == model),
                                "--gpu-memory-utilization", "0.92", "--tensor-parallel-size", str(GPUS), "--max-num-seqs", SEQS], stdout=log, stderr=log)
        t = time.time()
        while not up() and srv.poll() is None and time.time() - t < 1800:
            time.sleep(5)
        print(time.strftime("%H:%M"), model, "up" if up() else "FAILED", f"after {time.time() - t:.0f}s", flush=True)
        ths = [threading.Thread(target=lambda c=c: [run(j) for j in c]) for c in chains if c[0]["model"] == model]
        for th in ths:
            th.start()
            time.sleep(1)
        for th in ths:
            th.join()
        srv.terminate()
        srv.wait()
        time.sleep(15)
    json.dump({n: rows(n) for c in os.environ["CHAINS"].split() for n in c.split(",")}, open(f"{PUB}/done.json", "w"))


main()
