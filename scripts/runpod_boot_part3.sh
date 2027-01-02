#!/bin/bash
# RunPod bootstrap for the last set of model runs (spark/jobs_part3.txt). Env: CHAINS, MAXH, WORKERS, MAX_SEQS, HF_TOKEN;
# RUNPOD_API_KEY and RUNPOD_POD_ID are set by RunPod. The pod stops itself (its volume is kept) when done or after MAXH.
set -u
W=/workspace; mkdir -p $W/pub $W/res
exec > >(tee -a $W/pub/log.txt) 2>&1
echo "boot $(date -u)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
save(){ (cd $W/res && wc -l */*.jsonl 2>/dev/null | grep -v items) > $W/pub/report.txt
  tar czf $W/pub/r.tmp -C $W res && mv $W/pub/r.tmp $W/pub/results.tgz; }
halt(){ save; echo "stopping: $1"; curl -sf -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'content-type: application/json' \
  https://api.runpod.io/graphql -d "{\"query\":\"mutation { podStop(input:{podId:\\\"$RUNPOD_POD_ID\\\"}) { id } }\"}"; }
( sleep $(python3 -c "print(int(float('${MAXH:-3}')*3600))"); halt "time limit" ) &
(cd $W/pub && python3 -m http.server 8000 >/dev/null 2>&1) &
# a host whose GPU does not start is given back at once
python3 -c "import torch; torch.zeros(1).cuda(); print('GPU ok')" || { sleep 60
  curl -sf -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'content-type: application/json' https://api.runpod.io/graphql \
    -d "{\"query\":\"mutation { podTerminate(input:{podId:\\\"$RUNPOD_POD_ID\\\"}) }\"}"; }
export PIP_ROOT_USER_ACTION=ignore HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HOME=$W/hf DH_CACHE=$W/dh_cache BIRD_DIR=$W/bird_minidev
cd $W/harness-paper && git log --oneline -1
python3 spark/get_bird.py > $W/pub/bird.log 2>&1 &
BIRD=$!
pip install -q uv 2>&1 | grep ERROR; export UV_SYSTEM_PYTHON=1 UV_BREAK_SYSTEM_PACKAGES=1 UV_LINK_MODE=copy
(uv venv -q $W/dl && VIRTUAL_ENV=$W/dl UV_SYSTEM_PYTHON=0 uv pip install -q huggingface_hub && for m in ${MODELS:-}; do
  $W/dl/bin/hf download $m --exclude "original/*" --exclude "*.pth" > $W/pub/download.log 2>&1; done) &
pip install -q --ignore-installed blinker 2>&1 | grep ERROR
uv pip install -q "vllm==0.34.0" -e . math-verify sympy 2>&1 | tail -5
python3 -c "import cutlass" 2>/dev/null || uv pip install -q "nvidia-cutlass-dsl==4.8.0" 2>&1 | tail -1
echo "installed $(date -u)"
wait $BIRD; ls $BIRD_DIR
( while true; do sleep 120; save; done ) &
[ -n "${ANTHROPIC_API_KEY:-}" ] && (pip install -q anthropic; python3 scripts/hosted_new.py $W/res/hosted_new > $W/pub/hosted.log 2>&1) &
python3 scripts/runpod_part3.py
save; echo "ALL DONE $(date -u)"
sleep 1500; halt "done"
