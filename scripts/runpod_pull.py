"""Mirror /review_runs and /logs from a pod's file server: python pull.py <podname>..."""
import json, os, re, sys, urllib.request
ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[1])
UA = {"User-Agent": "curl/8.5.0"}
def get(u):
    return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=120).read()
def walk(base, rel, out):
    n = 0
    html = get(f"{base}/{rel}").decode("utf-8", "replace")
    for h in re.findall(r'href="([^"]+)"', html):
        if h.startswith("?") or h.startswith("/") or h.startswith(".."): continue
        if h.endswith("/"): n += walk(base, rel + h, out)
        else:
            dst = os.path.join(out, urllib.request.unquote(rel + h)); os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, "wb").write(get(f"{base}/{rel}{h}")); n += 1
    return n
pods = json.load(open(f"{ROOT}/data/review_runs/pods.json"))
for name in sys.argv[1:]:
    base = f"https://{pods[name]['host']}"
    out = f"{ROOT}/data/review_runs/{name}"
    try:
        print(name, walk(base, "review_runs/", out), "result files,", walk(base, "logs/", out), "logs")
    except Exception as e:
        print(name, "not reachable:", e)
