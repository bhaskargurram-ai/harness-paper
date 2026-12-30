#!/usr/bin/env bash
# Start (or restart) the runs in the background. Safe to run again at any time: finished work is kept.
cd "$(dirname "$0")"
if [ -f spark_out/run.pid ] && kill -0 "$(cat spark_out/run.pid)" 2>/dev/null; then echo "Already running. Check progress with ./status.sh"; exit 0; fi
mkdir -p spark_out/logs
nohup setsid bash spark/run.sh >> spark_out/logs/nohup.log 2>&1 &
echo $! > spark_out/run.pid
sleep 3
echo "Started. Check progress with ./status.sh (you can close this terminal)."
