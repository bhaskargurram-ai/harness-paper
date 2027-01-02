#!/bin/bash
# RunPod bootstrap for the Claude answers on the new tasks (scripts/hosted_new.py). The key is only in the pod's
# environment; the pod is deleted once the rows are downloaded.
W=/workspace; mkdir -p $W/pub $W/res; exec > >(tee -a $W/pub/log.txt) 2>&1
(cd $W/pub && python3 -m http.server 8000 >/dev/null 2>&1) &
halt(){ curl -sf -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'content-type: application/json' https://api.runpod.io/graphql \
  -d "{\"query\":\"mutation { podStop(input:{podId:\\\"$RUNPOD_POD_ID\\\"}) { id } }\"}"; }
( sleep $(python3 -c "print(int(float('${MAXH:-2}')*3600))"); halt ) &
cd $W/harness-paper; export HF_HOME=$W/hf DH_CACHE=$W/dh_cache BIRD_DIR=$W/bird_minidev PYTHONPATH=.
pip install -q "openai>=1.40" "anthropic>=1.0" "datasets>=2.19" "pyyaml>=6" "bm25s>=0.2" math-verify sympy 2>&1 | grep ERROR
python3 spark/get_bird.py
( while true; do sleep 30; tar czf $W/pub/r.tmp -C $W res && mv $W/pub/r.tmp $W/pub/results.tgz; done ) &
python3 scripts/hosted_new.py $W/res/hosted_new > $W/pub/hosted.log 2>&1
sleep 40; echo "ALL DONE"; sleep 3000; halt
