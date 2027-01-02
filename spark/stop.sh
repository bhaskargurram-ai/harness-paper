#!/usr/bin/env bash
# Stops the runs and the model server. Nothing is lost; ./start.sh continues where it stopped.
cd "$(dirname "$0")"
[ -f spark_out/run.pid ] && { kill -- -"$(cat spark_out/run.pid)" 2>/dev/null || kill "$(cat spark_out/run.pid)" 2>/dev/null; rm -f spark_out/run.pid; }
docker rm -f dh-vllm >/dev/null 2>&1; docker ps -q --filter ancestor=dh-client | xargs -r docker rm -f >/dev/null 2>&1
echo "Stopped."
