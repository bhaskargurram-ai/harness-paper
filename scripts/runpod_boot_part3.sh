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
export PIP_ROOT_USER_ACTION=ignore HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HOME=$W/hf DH_CACHE=$W/dh_cache BIRD_DIR=$W/bird_minidev
cd $W/harness-paper && git log --oneline -1
python3 spark/get_bird.py > $W/pub/bird.log 2>&1 &
BIRD=$!
pip install -q --ignore-installed blinker 2>&1 | tail -1
pip install --progress-bar off "vllm==0.34.0" 2>&1 | grep -E "ERROR" | tail -5
python3 -c "import cutlass" 2>/dev/null || pip install -q "nvidia-cutlass-dsl==4.8.0" 2>&1 | tail -1
pip install -q --progress-bar off -e . math-verify sympy 2>&1 | grep -E "ERROR" | tail -5
wait $BIRD; ls $BIRD_DIR
( while true; do sleep 120; save; done ) &
python3 scripts/runpod_part3.py
save; echo "ALL DONE $(date -u)"
sleep 1500; halt "done"
