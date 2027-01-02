#!/usr/bin/env bash
# Usage: tools/paper/check.sh paper/ist [--refs]
# Checks main.tex in that folder and writes reports to tools/paper/reports. Never edits the paper.
# --refs also looks every reference up online, which is slow.
set -uo pipefail
P="$(cd "$1" && pwd)"; cd "$(dirname "$0")"; T="$PWD/.tools"; R="$PWD/reports"; rm -rf "$R"; mkdir -p "$R"
W="$(mktemp -d)"; cp -r "$P/." "$W/"; trap 'rm -rf "$W"' EXIT
python3 -I plain_text.py "$W/main.tex" "$R/body.txt" > "$R/length.txt"
"$T/bin/vale" --config vale.ini --no-exit --output line "$R/body.txt" > "$R/language-vale.txt" 2>&1 &
java -jar "$T/textidote.jar" --check en --no-color "$W/main.tex" > "$R/language-textidote.txt" 2>/dev/null &
python3 -I "$T/src/sloptrim/scripts/detect.py" "$R/body.txt" > "$R/ai-patterns.json" 2>&1 &
python3 all_findings.py "$T/src/paper-sharpener/skills/self-check/tools" "$W/main.tex" > "$R/consistency.txt" 2>&1 &
(H="$(mktemp -d)"; python3 split_chapters.py "$W/main.tex" "$H" && python3 -W ignore "$T/src/humanize-ml-paper/skills/humanize-ml-paper/scripts/check_paper.py" "$H" --venue neurips --habits-max 40; rm -rf "$H") > "$R/style-humanize.txt" 2>&1 &
(cd "$W" && python3 -I "$T/src/Paper-Linter/paperlint.py" main.tex) > "$R/format-paperlint.txt" 2>&1 &
(cd "$W" && chktex -q main.tex) > "$R/format-chktex.txt" 2>&1 &
"$T/node_modules/.bin/bibtex-tidy" "$W/refs.bib" --duplicates=key,doi,citation --output="$R/refs.tidy.bib" > "$R/references-tidy.txt" 2>&1 &
(cd "$W" && texcount -inc -total main.tex) >> "$R/length.txt" 2>&1 &
wait
# The article and its supplement refer to each other, so build with a fixed number of passes. The size limit stops a runaway log.
(cd "$W" && ulimit -f 200000; p(){ [ -f "$1.tex" ] && timeout 60 pdflatex -interaction=nonstopmode "$1" </dev/null; }
 p supplement; p main; bibtex main; p supplement; p main; p supplement; p main) > "$R/build.txt" 2>&1
(cd "$W" && pdfinfo main.pdf | grep Pages; grep -c '^Overfull' main.log; grep 'undefined' main.log | head) > "$R/format-pdf.txt" 2>&1
# The supplement gets the prose checks too.
if [ -f "$W/supplement.tex" ]; then
  python3 -I plain_text.py "$W/supplement.tex" "$R/supplement-body.txt" > "$R/supplement-length.txt"
  "$T/bin/vale" --config vale.ini --no-exit --output line "$R/supplement-body.txt" > "$R/supplement-language-vale.txt" 2>&1
  python3 -I "$T/src/sloptrim/scripts/detect.py" "$R/supplement-body.txt" > "$R/supplement-ai-patterns.json" 2>&1
  java -jar "$T/textidote.jar" --check en --no-color "$W/supplement.tex" > "$R/supplement-language-textidote.txt" 2>/dev/null
  (cd "$W" && pdfinfo supplement.pdf | grep Pages; grep -c '^Overfull' supplement.log; grep 'undefined' supplement.log | head) > "$R/supplement-format-pdf.txt" 2>&1
fi
[ "${2:-}" = --refs ] && "$T/venv/bin/academic-refchecker" --paper "$W/refs.bib" --output-file "$R/references-online.txt" > "$R/references-online.log" 2>&1
wc -l "$R"/*
