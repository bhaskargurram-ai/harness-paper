#!/usr/bin/env bash
# Build main.pdf and supplement.pdf, which refer to each other. A fixed number of passes, because latexmk can loop here.
ulimit -f 200000
p(){ timeout 60 pdflatex -interaction=nonstopmode "$1" >/dev/null 2>&1 </dev/null; }
p supplement; p main; bibtex main >/dev/null; p supplement; p main; p supplement; p main
