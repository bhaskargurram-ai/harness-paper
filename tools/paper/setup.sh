#!/usr/bin/env bash
# Install the exact tool versions in tools.lock into tools/paper/.tools (Ubuntu 24.04, needs git, go, java, node, python3).
# LaTeX tools: sudo apt-get install texlive-latex-extra texlive-publishers texlive-science texlive-extra-utils chktex latexmk latexdiff
set -euo pipefail
cd "$(dirname "$0")"; T="$PWD/.tools"; mkdir -p "$T/src" "$T/bin" "$T/styles"
for n in vale paper-sharpener sloptrim Research-Paper-Writing-Skills Paper-Linter humanize-ml-paper PaperBanana; do
  IFS='|' read -r _ _ url rev _ < <(grep "^$n |" tools.lock | tr -d ' ')
  d="$T/src/$n"
  [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$rev" ] && continue
  git init -q "$d"; git -C "$d" fetch -q --depth 1 "$url" "$rev"; git -C "$d" checkout -q FETCH_HEAD
done
(cd "$T/src/vale" && go build -o "$T/bin/vale" ./cmd/vale)
J="$T/textidote.jar"; SUM=3ad1aaa0922709f8c9dc0cdc9d476f475c00c3368de6c1492f0004c0a3418de7
[ -f "$J" ] || curl -fsSL -o "$J" https://github.com/sylvainhalle/textidote/releases/download/v0.9/textidote.jar
echo "$SUM  $J" | sha256sum -c -
python3 -m venv "$T/venv"
"$T/venv/bin/pip" install -q academic-refchecker==3.1.27 arxiv_latex_cleaner==1.4.5
python3 -m venv "$T/pb-venv"; "$T/pb-venv/bin/pip" install -q -r paperbanana-requirements.txt
PUPPETEER_SKIP_DOWNLOAD=1 npm install --silent --no-save --prefix "$T" bibtex-tidy@1.16.1 @mermaid-js/mermaid-cli@12.2.0
"$T/bin/vale" --config vale.ini sync >/dev/null
cp -r vale/House "$T/styles/"
echo "All tools installed at the locked versions."
