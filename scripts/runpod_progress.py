import json, re, sys, time, urllib.request
from datetime import datetime, timezone, timedelta
ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[1])
def get(u):
    try: return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "curl/8.5.0"}), timeout=30).read().decode("utf-8", "replace")
    except Exception as e: return ""
pods = json.load(open(f"{ROOT}/data/review_runs/pods.json"))
for name, p in pods.items():
    base = f"https://{p['host']}"
    st = get(base + "/status.json")
    st = json.loads(st) if st else {}
    logs = re.findall(r'href="([^"]+\.log)"', get(base + "/logs/"))
    print(f"## {name} [{' '.join(n[:2] for n in p['notebooks'])}] {p['gpu']} stage={st.get('stage')} done={st.get('done')}")
    nbl = [l for l in logs if l[:2].isdigit()]
    caps = []
    for nl in nbl:
        txt = get(base + "/logs/" + nl)
        titles = re.findall(r"=== \S+: # @title (.*)", txt)
        caps += [(t, int(m.group(1))) for t in titles for m in [re.search(r"cap (\d+) min", t)] if m]
        for l in re.findall(r"^\d\d:\d\d (?:start|done) .*$", txt, re.M): print("   ", l)
    for jl in logs:
        if jl in nbl or jl.startswith("vllm"): continue
        txt = get(base + "/logs/" + jl).replace("\r", "\n")
        todo = re.findall(r"^(\w+): (\d+) done, (\d+) to run", txt, re.M)
        prog = re.findall(r"^\s+(\d+)/(\d+) items, (\d+)s", txt, re.M)
        lim = "time limit" in txt
        tot = sum(int(t[2]) for t in todo)
        last = prog[-1] if prog else None
        line = f"   {jl[:-4]:<28} to_run={tot}"
        if last:
            i, n, s = map(int, last); rate = i / max(s, 1) * 60
            eta = (n - i) / (i / s) / 60 if i else float('nan')
            line += f" {i}/{n} in {s/60:.0f} min ({rate:.1f}/min) ~{eta:.0f} min left"
        if lim: line += " TIME-LIMIT"
        print(line)
    print("    caps:", caps)
