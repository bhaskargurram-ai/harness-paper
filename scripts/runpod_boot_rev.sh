#!/bin/bash
# RunPod bootstrap, harness paper, review revision: runs JOBS one after another on one GPU.
# JOBS: jobs separated by ';', each "name|model|ctx|max_tokens|temperature|minutes|probe args"
#   temperature "-" keeps the sampling settings shipped with the model.
# Env: JOBS, MAXH, POD_NAME, HF_TOKEN (for GPQA), RUNPOD_API_KEY and RUNPOD_POD_ID (self-termination; set by RunPod).
set -u
T0=$(date +%s)
W=/workspace; mkdir -p $W/pub
LOG=$W/pub/log.txt; exec > >(tee -a $LOG) 2>&1
echo "boot $(date -u) pod=${POD_NAME:-?} hf_token=$([ -n "${HF_TOKEN:-}" ] && echo set || echo missing)"
echo "jobs: $JOBS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
selfkill(){ echo "self-terminating: $1"; sleep 5
  curl -sf -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'content-type: application/json' https://api.runpod.io/graphql \
    -d "{\"query\":\"mutation { podTerminate(input:{podId:\\\"$RUNPOD_POD_ID\\\"}) }\"}"; }
( sleep $(python3 -c "print(int(float('${MAXH:-4}')*3600))"); selfkill "hit MAXH" ) &
(cd $W/pub && python3 -m http.server 8000 >/dev/null 2>&1) &
echo "installing" > $W/pub/phase
export PIP_ROOT_USER_ACTION=ignore HF_HUB_DISABLE_PROGRESS_BARS=1
cd $W && git clone -q -b claude/project-thread-frc6wz https://github.com/bhaskargurram-ai/harness-paper && cd harness-paper
git log --oneline -1
pip install -q --ignore-installed blinker 2>&1 | tail -1
pip install --progress-bar off "vllm==0.34.0" 2>&1 | grep -E "Successfully|ERROR" | cut -c1-200 | tail -5
python3 -c "import cutlass" 2>/dev/null || pip install -q "nvidia-cutlass-dsl==4.8.0" 2>&1 | tail -1
pip install -q --progress-bar off -e . math-verify sympy 2>&1 | grep -E "ERROR" | tail -5
export DH_CACHE=$W/dh_cache BIRD_DIR=$W/bird_minidev
mkdir -p $BIRD_DIR && wget -q -O $W/minidev.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip \
  && python3 -c "import zipfile; zipfile.ZipFile('$W/minidev.zip').extractall('$W/minidev')" \
  && cp "$(find $W/minidev -name mini_dev_sqlite.json | head -1)" $BIRD_DIR/ \
  && cp -r "$(find $W/minidev -type d -name dev_databases | head -1)" $BIRD_DIR/dev_databases
ls $BIRD_DIR || echo "BIRD download failed; sql will be skipped"
R=$W/res; mkdir -p $R
save(){ (cd $R && for d in */; do echo "$d $(cat $d*.jsonl 2>/dev/null | wc -l)"; done) > $W/pub/report.txt 2>&1
  tar czf $W/pub/results.tgz.tmp -C $W res && mv $W/pub/results.tgz.tmp $W/pub/results.tgz; }
( while true; do sleep 150; save; done ) &
SAVER=$!
CUR=""; VPID=""
serve(){ [ -n "$VPID" ] && { kill $VPID; sleep 20; }
  echo "serving $1" > $W/pub/phase
  nohup python3 -m vllm.entrypoints.openai.api_server --model "$1" --max-model-len $2 --port 8001 \
    --gpu-memory-utilization 0.92 --max-num-seqs 128 > $W/pub/vllm_$(basename $1).log 2>&1 &
  VPID=$!
  for i in $(seq 1 120); do curl -sf localhost:8001/v1/models >/dev/null && break; sleep 10; done
  curl -sf localhost:8001/v1/models >/dev/null || { tail -40 $W/pub/vllm_$(basename $1).log; return 1; }
  grep -i -m3 "sampling param\|generation config" $W/pub/vllm_$(basename $1).log
  echo "model $1 up after $(( ($(date +%s)-T0)/60 )) min"; CUR=$1; }
IFS=';' read -ra JL <<< "$JOBS"
FIRST=1
for job in "${JL[@]}"; do
  IFS='|' read -r NAME LLM CTX MT TEMP MIN ARGS <<< "$job"
  if [ "$LLM" != "$CUR" ]; then serve "$LLM" "$CTX" || { echo "serve failed for $LLM"; continue; }; fi
  export DH_PROBE_MAX_TOKENS=$MT
  if [ "$TEMP" = "-" ]; then unset DH_TEMPERATURE; else export DH_TEMPERATURE=$TEMP; fi
  M="vllm:$LLM@http://localhost:8001/v1"
  if [ $FIRST = 1 ]; then
    echo "smoke" > $W/pub/phase
    python3 -m dh.probe --model "$M" --out $W/smoke --lo 100 --hi 101 --workers 32 --no-text --mode gate \
      --domains fresh math sql 2>&1 | grep -v "%|" | tail -8
    python3 -c "
import json, glob
for p in sorted(glob.glob('$W/smoke/*.jsonl')):
    for l in open(p):
        r = json.loads(l); print(p.split('/')[-1], r['id'], {k: (v[:40] if v else v) for k, v in r['answers'].items()}, r['correct'])"
    FIRST=0
  fi
  echo "job $NAME ($LLM, temp $TEMP, $MIN min) started $(date -u +%H:%M)" | tee $W/pub/phase
  python3 -m dh.probe --model "$M" --out $R/$NAME --lo 100 --hi 300 --workers 100 --no-text --minutes $MIN $ARGS \
    2>&1 | grep -v "%|" | tail -30
  save; echo "job $NAME finished $(date -u +%H:%M)"
done
kill $SAVER; save
cat $W/pub/report.txt
echo "done" > $W/pub/phase
sleep 600; selfkill "done"
