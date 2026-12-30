#!/usr/bin/env bash
# Usage: OPENAI_API_KEY=... tools/paper/diagram.sh method.txt "caption" out.png
# Drafts a diagram with PaperBanana on low-cost OpenAI models (about $0.20 per run). The method text is sent to OpenAI.
# Runs without PaperBanana's example library, which it would otherwise download from Hugging Face.
set -euo pipefail
in="$(realpath "$1")"; out="$(realpath -m "$3")"; cd "$(dirname "$0")/.tools/src/PaperBanana"
d=data/PaperBananaBench/diagram; mkdir -p "$d/images"; [ -f "$d/ref.json" ] || echo '[]' > "$d/ref.json"
../../pb-venv/bin/python skill/run.py --content-file "$in" --caption "$2" --output "$out" --retrieval-setting none \
  --num-candidates 1 --max-critic-rounds 2 --aspect-ratio 16:9 --main-model-name gpt-6-luna --image-gen-model-name gpt-image-2.6-flare
