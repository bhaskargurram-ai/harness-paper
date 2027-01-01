#!/usr/bin/env bash
# Shows how far each run is and an estimate of the time left for the run in progress.
cd "$(dirname "$0")"
[ -f spark_out/ALL_DONE ] && echo "=== ALL DONE: send back spark_results.zip ===" 
{ [ -f spark_out/run.pid ] && kill -0 "$(cat spark_out/run.pid)" 2>/dev/null; } && echo "State: running" || echo "State: NOT running (start with ./start.sh)"
grep -v '^ *#' spark/jobs.txt | grep '|' | while IFS='|' read -r mach name model ctx maxtok temp doms lo hi total rest; do
  name=$(echo $name); total=$(echo $total)
  n=$(find "spark_out/review_runs/$name" -name '*.jsonl' ! -name items.jsonl 2>/dev/null | xargs -r cat | grep -c .)
  printf "machine %s  %-20s %5s of %s tasks\n" $mach "$name" "${n:-0}" "$total"
done
last=$(ls -t spark_out/logs/*.log 2>/dev/null | grep -v 'run.log\|nohup.log' | head -1)
[ -n "$last" ] && { echo "Latest progress line ($(basename "$last")):"; grep 'items,' "$last" | tail -1; }
echo "Last messages:"; tail -4 spark_out/logs/run.log 2>/dev/null
