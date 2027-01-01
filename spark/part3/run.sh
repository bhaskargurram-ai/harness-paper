#!/usr/bin/env bash
# Runs every job in spark/jobs.txt, one after another. Resumable: finished tasks are never run again.
# Do not call this directly; use ./start.sh (it keeps running after you close the terminal).
set -u
cd "$(dirname "$0")/.."
ROOT=$PWD
OUT=$ROOT/spark_out
RES=$OUT/review_runs
LOGS=$OUT/logs
VLLM_IMAGE=${VLLM_IMAGE:-vllm/vllm-openai:v0.34.0}   # the vLLM version of the paper; has an ARM64 build
GPU_FRACTION=${GPU_FRACTION:-0.60}            # share of the unified memory vLLM may reserve
WORKERS=${WORKERS:-128}
DOMAINS="medicine science sql finance planning math law"
mkdir -p "$RES" "$LOGS" "$OUT/cache" "$OUT/hf"
say(){ echo "$(date '+%m-%d %H:%M') $*" | tee -a "$LOGS/run.log"; }

[ -z "${HF_TOKEN:-}" ] && [ -f "$ROOT/hf_token.txt" ] && HF_TOKEN=$(tr -d ' \r\n' < "$ROOT/hf_token.txt")
if [ -z "${HF_TOKEN:-}" ]; then say "STOP: no Hugging Face token. Put it in hf_token.txt (see README.txt)."; exit 1; fi
docker info >/dev/null 2>&1 || { say "STOP: docker does not answer. Try: sudo usermod -aG docker \$USER, then log out and in."; exit 1; }

complete(){ # complete <name> <tasks>
  [ "$(find "$RES/$1" -name '*.jsonl' ! -name items.jsonl 2>/dev/null | xargs -r cat | grep -c .)" -ge "$2" ]; }
count(){ find "$RES/$1" -name '*.jsonl' ! -name items.jsonl 2>/dev/null | xargs -r cat | grep -c . ; }

say "building the client image"
docker build -q -t dh-client "$ROOT/spark" >>"$LOGS/run.log" 2>&1 || { say "STOP: could not build the client image (see $LOGS/run.log)"; exit 1; }
client(){ # client <env args...> -- <command...>
  local envs=(); while [ "$1" != "--" ]; do envs+=(-e "$1"); shift; done; shift
  docker run --rm --network host -v "$ROOT":/work -e HF_TOKEN="$HF_TOKEN" -e DH_CACHE=/work/spark_out/cache \
    -e BIRD_DIR=/work/spark_out/cache/bird_minidev -e HF_HOME=/work/spark_out/cache/hf_datasets "${envs[@]}" dh-client "$@"
}
client -- python spark/get_bird.py >>"$LOGS/run.log" 2>&1 || { say "STOP: BIRD download failed (see $LOGS/run.log). Start again to retry."; exit 1; }

SERVING=""
serve(){ # serve <model> <context>
  [ "$SERVING" = "$1" ] && curl -sf localhost:8001/v1/models >/dev/null && return 0
  docker rm -f dh-vllm >/dev/null 2>&1; sleep 5
  sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null   # frees the unified memory's file cache, if sudo allows
  say "starting vLLM with $1 (the first start downloads the model)"
  docker run -d --name dh-vllm --gpus all --ipc=host -p 8001:8000 -v "$OUT/hf":/root/.cache/huggingface \
    -e HF_TOKEN="$HF_TOKEN" "$VLLM_IMAGE" --model "$1" --max-model-len "$2" \
    --gpu-memory-utilization "$GPU_FRACTION" --max-num-seqs 128 >>"$LOGS/run.log" 2>&1 || { say "STOP: could not start the vLLM container"; exit 1; }
  for i in $(seq 1 360); do
    curl -sf localhost:8001/v1/models >/dev/null && { SERVING=$1; say "serving $1"; return 0; }
    [ -z "$(docker ps -q -f name=dh-vllm)" ] && break
    sleep 10
  done
  docker logs --tail 60 dh-vllm >"$LOGS/vllm_failed.log" 2>&1
  say "STOP: vLLM did not start. The last lines of its log are in $LOGS/vllm_failed.log"; exit 1
}

JOBS=$ROOT/spark/jobs.txt
MACHINE=${MACHINE:-}                          # 1, 2 or 3: run only that machine's part; empty = everything
trim(){ echo "$1" | sed 's/^ *//;s/ *$//'; }
grep -v '^ *#' "$JOBS" | grep '|' | while IFS='|' read -r mach name model ctx maxtok temp doms lo hi total sets args; do
  [ -n "$MACHINE" ] && [ "$(trim "$mach")" != "$MACHINE" ] && continue
  name=$(trim "$name"); model=$(trim "$model"); ctx=$(trim "$ctx"); maxtok=$(trim "$maxtok"); temp=$(trim "$temp")
  doms=$(trim "$doms"); lo=$(trim "$lo"); hi=$(trim "$hi"); total=$(trim "$total"); sets=$(trim "$sets")
  [ "$doms" = ALL ] && doms=$DOMAINS
  args=$(trim "$args" | sed "s#OUT/#spark_out/review_runs/#")
  if complete "$name" "$total"; then say "done already: $name"; continue; fi
  envs=(DH_PROBE_MAX_TOKENS=$maxtok DH_THINK=1)
  [ "$temp" != "-" ] && envs+=(DH_TEMPERATURE=$temp)
  [ "$sets" != "-" ] && envs+=($sets)
  serve "$model" "$ctx" </dev/null
  for attempt in 1 2 3 4 5 6; do
    say "start $name (attempt $attempt, $(count "$name") of $total tasks done)"
    client "${envs[@]}" -- python -m dh.probe --model "vllm:$model@http://localhost:8001/v1" --out "spark_out/review_runs/$name" \
      --lo "$lo" --hi "$hi" --workers "$WORKERS" --no-text --domains $doms $args </dev/null >>"$LOGS/$name.log" 2>&1
    complete "$name" "$total" && break
    curl -sf localhost:8001/v1/models >/dev/null || { SERVING=""; serve "$model" "$ctx" </dev/null; }
    sleep 20
  done
  docker logs dh-vllm >"$LOGS/vllm_$(basename "$model").log" 2>&1   # keeps the sampling settings of each model
  if complete "$name" "$total"; then say "finished $name"
  elif [ "$(count "$name")" -ge $((total * 99 / 100)) ]; then say "finished $name with $(count "$name") of $total tasks (a few tasks kept failing; continuing)"
  else say "PROBLEM: $name has $(count "$name") of $total tasks after 6 attempts; going on with the next job. Start again later to retry it."; fi
done || exit 1

docker rm -f dh-vllm >/dev/null 2>&1
"$ROOT/make_zip.sh" >/dev/null
touch "$OUT/ALL_DONE"
say "ALL DONE. Send back: $ROOT/spark_results.zip"
