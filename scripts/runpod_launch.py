"""Launch, watch, fetch and stop the review-round pods on RunPod.

    python scripts/runpod_launch.py launch [pod ...]   # start pods (all by default); prints their proxy hosts
    python scripts/runpod_launch.py status             # stage and row counts of every pod
    python scripts/runpod_launch.py fetch              # download finished results into data/review_runs/<pod>/
    python scripts/runpod_launch.py reap               # fetch finished pods, then terminate them
    python scripts/runpod_launch.py stop|terminate [pod ...]

Needs RUNPOD_API_KEY; the pods get HF_TOKEN, OPENAI_API_KEY and ANTHROPIC_API_KEY (taken from DH_ANTHROPIC_API_KEY
when that is set) from this environment.
Pod ids are kept in data/review_runs/pods.json.
"""
import json
import os
import sys
import time
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = f"{ROOT}/data/review_runs/pods.json"
BRANCH = os.environ.get("DH_BRANCH", "claude/review-gap-experiments")
REPO = "https://github.com/bhaskargurram-ai/harness-paper"
IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"
A100 = ["NVIDIA A100 80GB PCIe", "NVIDIA A100-SXM4-80GB", "NVIDIA H100 80GB HBM3", "NVIDIA H100 PCIe"]
L40S = ["NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation", "NVIDIA L40", "NVIDIA A40"] + A100
# the L4 reports 23,034 MiB, below the 24 GB check in notebook 13, so it is left out
REF = ["NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation", "NVIDIA L40", "NVIDIA A100 80GB PCIe", "NVIDIA A100-SXM4-80GB",
       "NVIDIA RTX A6000", "NVIDIA A40"]
SMALL = ["NVIDIA A40", "NVIDIA RTX A5000", "NVIDIA GeForce RTX 4090"] + L40S

# pod name -> (notebooks, GPU types in order of preference)
PODS = {
    "rv-qwen-code": (["10_gpu_qwen8b_code_nothink_verifier"], A100),
    "rv-qwen-seed3": (["11_gpu_qwen8b_third_run"], A100),
    "rv-phi": (["12_gpu_phi4_code_verifier_temps"], L40S),
    "rv-llama": (["13_gpu_llama_runs"], SMALL),
    "rv-gemma": (["14_gpu_gemma12b_runs"], L40S),
    "rv-qwen30b": (["15_gpu_qwen30b_runs"], A100),
    "rv-dev": (["16_gpu_dev_split"], A100),
    "rv-api": (["20_api_hosted_fresh_and_code", "21_api_hosted_verifier", "22_cpu_leakage_entities"],
               ["NVIDIA RTX A4000", "NVIDIA RTX A5000", "NVIDIA L4"] + L40S),
    # notebook 13 split over two pods (CELL_FILTER picks the job cells)
    "rv-llama8b": (["13_gpu_llama_runs"], SMALL),
    "rv-llama3b": (["13_gpu_llama_runs"], SMALL),
    # Phi-4 dev split alone: after the Qwen server, Phi-4 ran out of GPU memory on the same pod
    "rv-devphi": (["16_gpu_dev_split"], L40S),
    # qwen30b extra repeats on their own pod, in parallel with runs 2-3
    "rv-qwen30b-more": (["15_gpu_qwen30b_runs"], A100),
    # top-up of the Llama-3.1-8B jobs that hit their caps, seeded from data/review_runs/rv-llama8b-topup
    "rv-llama8b-topup": (["13_gpu_llama_runs"], L40S),
    # GPT-6.1 answers for notebook 20 (the Claude answers are seeded from data/review_runs/rv-gpt)
    "rv-gpt": (["20_api_hosted_fresh_and_code"], ["NVIDIA RTX A4000", "NVIDIA RTX A5000", "NVIDIA L4"] + L40S),
    # API notebooks alone (notebook 22 already finished on rv-api)
    "rv-api2": (["20_api_hosted_fresh_and_code", "21_api_hosted_verifier"],
               ["NVIDIA RTX A4000", "NVIDIA RTX A5000", "NVIDIA L4"] + L40S),
    # second-round review: restatement validity probe (hosted judge only)
    # referee round on the rewritten article: more repeats (set DH_BRANCH=claude/project-thread-whpiq8)
    "rv-ref-qwen": (["17_gpu_referee_repeats"], REF),
    "rv-ref-phi": (["17_gpu_referee_repeats"], ["NVIDIA RTX A6000"] + REF),
    "rv-probe": (["23_api_restatement_probe"], ["NVIDIA RTX A4000", "NVIDIA RTX A5000", "NVIDIA L4"] + L40S),
}

# last set of model runs: pod name -> (job chains, GPU types, hours before the pod stops itself, calls per chain, vLLM sequences)
G48 = ["NVIDIA RTX 6000 Ada Generation", "NVIDIA L40S", "NVIDIA RTX A6000", "NVIDIA A40"]
PART3 = {
    "p3-qwen30b": ("qwen30b_sql2,qwen30b_sql2_more qwen30b_sql3,qwen30b_sql3_more qwen30b_run4,qwen30b_run4_more",
                   ["NVIDIA RTX A6000", "NVIDIA L40S", "NVIDIA RTX PRO 6000 Blackwell Server Edition"], 5.5, 300, 224),
    "p3-qwen-new": ("qwen_new,qwen_new_more,qwen_easy", ["NVIDIA RTX A6000", "NVIDIA L40S", "NVIDIA A40"], 6.5, 200, 128),
    "p3-qwen-rev2": ("qwen_seed2_rev", G48, 8.5, 200, 128),
    "p3-qwen-prompt2": ("qwen_prompt2,qwen_prompt2_more", G48, 8.5, 200, 128),
    "p3-qwen-rev3": ("qwen_seed3_rev", G48, 8.5, 200, 128),
    "p3-claude": ("", ["NVIDIA RTX PRO 4000 Blackwell", "NVIDIA A40", "NVIDIA L4", "NVIDIA RTX A6000", "NVIDIA RTX 6000 Ada Generation"],
                  2.0, 0, 0),
    "p3-easy": ("qwen_easy", ["NVIDIA RTX A6000", "NVIDIA A40", "NVIDIA L40S"], 1.5, 200, 128),
    "p3-tail": ("gemma12b_sql1_rev phi_seed3_rev",
                ["NVIDIA RTX A6000", "NVIDIA RTX 6000 Ada Generation", "NVIDIA L40S", "NVIDIA A40"], 3.0, 300, 128),
    "p3-small": ("gemma12b_sql1,gemma12b_sql1_more,gemma12b_sql2,gemma12b_sql2_more,gemma12b_sql3,gemma12b_sql3_more "
                 "gemma12b_new,gemma12b_easy phi_new,phi_new_more phi_seed2_rev,phi_seed3_rev phi_easy,phi_prompt2,phi_prompt2_more",
                 ["NVIDIA RTX A6000", "NVIDIA RTX 6000 Ada Generation", "NVIDIA A40"], 5.0, 200, 128),
}


def gql(query, variables=None):
    key = os.environ["RUNPOD_API_KEY"]
    req = urllib.request.Request("https://api.runpod.io/graphql",
                                 data=json.dumps({"query": query, "variables": variables or {}}).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    out = json.load(urllib.request.urlopen(req, timeout=60))
    if out.get("errors"):
        raise RuntimeError(out["errors"])
    return out["data"]


def load():
    return json.load(open(STATE)) if os.path.exists(STATE) else {}


def save(s):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    json.dump(s, open(STATE, "w"), indent=1)


def launch(names):
    state = load()
    # the Anthropic key may be stored as DH_ANTHROPIC_API_KEY here; the pods read it as ANTHROPIC_API_KEY
    keys = {"HF_TOKEN": os.environ.get("HF_TOKEN"), "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY"),
            "ANTHROPIC_API_KEY": os.environ.get("DH_ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")}
    env = [{"key": k, "value": v} for k, v in keys.items() if v]
    # model weights go to the 150 GB volume: Qwen3-30B-A3B (~61 GB) does not fit on the 60 GB container disk
    env.append({"key": "HF_HOME", "value": "/workspace/hf_home"})
    for name in names:
        if name in state:
            print(name, "already launched:", state[name]["id"]); continue
        notebooks, gpus = PODS[name]
        env_pod = env + [{"key": "POD_NAME", "value": name}]
        if name.startswith(("rv-llama8b", "rv-llama3b")):
            env_pod.append({"key": "CELL_FILTER", "value": name[3:10]})
        if name == "rv-qwen30b-more":
            env_pod.append({"key": "CELL_FILTER", "value": "two more repeats on qwen30b"})
        if name.startswith("rv-ref-"):  # local models only: the pods get no hosted-model keys
            env_pod = [e for e in env_pod if e["key"] not in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")]
            env_pod.append({"key": "CELL_FILTER", "value": f"({name[7:]} pod)"})
        if name == "rv-devphi":
            env_pod.append({"key": "CELL_FILTER", "value": "Phi-4 on the development split"})
        start = (f"bash -c 'cd /workspace && (git clone -q -b {BRANCH} {REPO} harness-paper || git -C harness-paper pull -q) "
                 f"&& cd harness-paper && python scripts/runpod_runner.py {' '.join(notebooks)} "
                 f"> /workspace/runner.log 2>&1; sleep infinity'")
        last = None
        for gpu in gpus:
            try:
                pod = gql("""mutation($i: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $i)
                             { id machine { gpuDisplayName } costPerHr } }""",
                          {"i": {"cloudType": "ALL", "gpuCount": 1, "gpuTypeId": gpu, "name": name,
                                 "imageName": IMAGE, "containerDiskInGb": 60, "volumeInGb": 150,
                                 "volumeMountPath": "/workspace", "ports": "8000/http", "env": env_pod,
                                 "dockerArgs": start}})["podFindAndDeployOnDemand"]
                state[name] = {"id": pod["id"], "gpu": gpu, "cost_per_hr": pod.get("costPerHr"),
                               "host": f"{pod['id']}-8000.proxy.runpod.net", "notebooks": notebooks,
                               "launched": time.strftime("%Y-%m-%d %H:%M:%S")}
                save(state)
                print(f"{name}: {pod['id']} on {gpu} at ${pod.get('costPerHr')}/h -> {state[name]['host']}")
                break
            except Exception as e:  # no capacity for this GPU type: try the next one
                last = e
        else:
            print(name, "could not be placed:", last)


def launch3(names, max_price):
    """Start the pods of PART3, community machines first; a pod dearer per hour than max_price is not kept."""
    state = load()
    for name in names or list(PART3):
        chains, gpus, hours, workers, seqs = PART3[name]
        env = {"HF_TOKEN": os.environ["HF_TOKEN"], "CHAINS": chains, "MAXH": hours, "WORKERS": workers, "MAX_SEQS": seqs,
               "MODELS": " ".join(m for k, m in (("gemma", "google/gemma-3-12b-it"), ("phi", "microsoft/phi-4"),
                                                 ("qwen30b", "Qwen/Qwen3-30B-A3B"), ("qwen_", "Qwen/Qwen3-8B")) if k in chains)}
        clouds = ("COMMUNITY", "SECURE")
        if name in ("p3-qwen-new", "p3-claude"):  # also runs the Claude answers (scripts/hosted_new.py), so only on a secure machine
            env["ANTHROPIC_API_KEY"], clouds = os.environ["DH_ANTHROPIC_API_KEY"], ("SECURE",)
        start = (f"bash -c 'cd /workspace && (git clone -q -b {BRANCH} {REPO} harness-paper || git -C harness-paper pull -q); "
                 f"bash harness-paper/scripts/runpod_boot_{'hosted' if name == 'p3-claude' else 'part3'}.sh; sleep infinity'")
        for gpu, cloud in [(g, c) for g in gpus for c in clouds]:
            gpus_n = 2 if "30b" in name and "6000 Black" not in gpu else 1  # 61 GB of weights: two 48 GB cards
            try:
                pod = gql("""mutation($i: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $i)
                             { id costPerHr } }""",
                          {"i": {"cloudType": cloud, "gpuCount": gpus_n, "gpuTypeId": gpu, "name": name, "imageName": IMAGE,
                                 "allowedCudaVersions": ["13.0", "13.1", "13.2", "13.3"],
                                 "containerDiskInGb": 60, "volumeInGb": 120, "volumeMountPath": "/workspace",
                                 "ports": "8000/http", "env": [{"key": k, "value": str(v)} for k, v in env.items()],
                                 "dockerArgs": start}})["podFindAndDeployOnDemand"]
            except Exception as e:
                print(name, gpu, cloud, "not available:", str(e)[:120]); continue
            state[name] = {"id": pod["id"], "gpu": gpu, "cost_per_hr": pod["costPerHr"], "notebooks": [],
                           "host": f"{pod['id']}-8000.proxy.runpod.net", "launched": time.strftime("%Y-%m-%d %H:%M:%S")}
            save(state)
            print(f"{name}: {pod['id']} on {gpu} ({cloud}) at ${pod['costPerHr']}/h -> {state[name]['host']}")
            if pod["costPerHr"] <= max_price:
                break
            stop([name], terminate=True)
            state = load()


UA = {"User-Agent": "curl/8.5.0"}  # the RunPod proxy (Cloudflare) refuses Python's default user agent


def fetch_json(host, path):
    return json.load(urllib.request.urlopen(urllib.request.Request(f"https://{host}/{path}", headers=UA), timeout=30))


def download(url, path):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, open(path, "wb") as f:
        f.write(r.read())


def show_status():
    for name, p in load().items():
        try:
            s = fetch_json(p["host"], "status.json")
            rows = sum(s.get("rows", {}).values())
            print(f"{name:<14} {p['gpu']:<26} {s.get('stage'):<40} {rows:>6} rows  updated {s.get('updated')}")
        except Exception as e:
            print(f"{name:<14} {p['gpu']:<26} not reachable yet ({type(e).__name__})")


def fetch():
    """Download every finished pod's results; returns the names fetched."""
    got = []
    for name, p in load().items():
        try:
            s = fetch_json(p["host"], "status.json")
        except Exception:
            print(name, "not reachable"); continue
        if not s.get("done"):
            print(name, "not finished:", s.get("stage")); continue
        out = f"{ROOT}/data/review_runs/{name}"
        os.makedirs(out, exist_ok=True)
        for f in ("results.zip", "logs.zip", "status.json"):
            download(f"https://{p['host']}/{f}", f"{out}/{f}")
        zipfile.ZipFile(f"{out}/results.zip").extractall(out)
        print(name, "fetched to", out)
        got.append(name)
    return got


def stop(names, terminate=False):
    state = load()
    for name in names:
        if name not in state:
            continue
        q = "podTerminate" if terminate else "podStop"
        gql(f"mutation($i: PodTerminateInput!) {{ {q}(input: $i) }}" if terminate else
            "mutation($i: PodStopInput!) { podStop(input: $i) { id desiredStatus } }", {"i": {"podId": state[name]["id"]}})
        print(name, "terminated" if terminate else "stopped")
        if terminate:
            state.pop(name)
    save(state)


if __name__ == "__main__":
    cmd, names = sys.argv[1], sys.argv[2:]
    if cmd == "launch":
        launch(names or list(PODS))
    elif cmd == "launch3":  # launch3 <highest price per hour> [pod ...]
        launch3(names[1:], float(names[0]))
    elif cmd == "status":
        show_status()
    elif cmd == "fetch":
        fetch()
    elif cmd == "reap":  # fetch finished pods, then terminate them
        stop(fetch(), terminate=True)
    elif cmd in ("stop", "terminate"):
        stop(names or list(load()), terminate=cmd == "terminate")
    else:
        print(__doc__)
