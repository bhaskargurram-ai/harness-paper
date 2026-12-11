#!/usr/bin/env bash
# 50 items per domain on every model, harness and plain only (about $15 at list prices).
# Measures real token use so the main-run budget can be re-estimated before spending it.
# Needs: ANTHROPIC_API_KEY, OPENAI_API_KEY, HF_TOKEN (GPQA is gated), BIRD_DIR, and a vLLM
# server for the open model (VLLM_URL, e.g. http://POD:8000/v1).
set -euo pipefail
N=${N:-50}
OUT=${OUT:-results_smoke}
MODELS=(
  "anthropic:claude-haiku-5-5"
  "vllm:${OPEN_MODEL:-Qwen/Qwen3-8B}@${VLLM_URL:?set VLLM_URL}"
  "anthropic:claude-opus-5-5"
  "openai:gpt-6.1-sol"
)
for d in math code sql finance medicine law hotpot ifeval planning science; do
  for m in "${MODELS[@]}"; do
    for c in plain harness; do
      python -m dh.run --domain "$d" --model "$m" --condition "$c" --n "$N" --out "$OUT" --keep-trace
    done
  done
  python -m dh.run --domain "$d" --model "anthropic:claude-haiku-5-5" --condition hybrid \
    --strong "anthropic:claude-opus-5-5" --n "$N" --out "$OUT" --keep-trace
done
python -m dh.summarize --results "$OUT"
