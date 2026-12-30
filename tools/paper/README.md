# Paper tools

Checks for the manuscript, at the fixed versions listed in `tools.lock`. They report problems and never edit the paper. The author writes the sentences.

    tools/paper/setup.sh                     # once
    tools/paper/check.sh paper/ist           # every check, about 20 seconds
    tools/paper/check.sh paper/ist --refs    # also looks up each reference online

Reports go to `tools/paper/reports/`.

| Part of the paper | Tool | Report |
|---|---|---|
| Drafting and structure | Research-Paper-Writing-Skills (guides to read, in `.tools/src/`) | none |
| Consistency of claims, symbols and terms | paper-sharpener, self-check script | `consistency.txt` |
| Paragraph, sentence and total length | `plain_text.py`, Vale rules in `vale/House`, texcount | `length.txt`, `language-vale.txt` |
| Language | Vale (proselint and write-good rules), TeXtidote | `language-*.txt` |
| AI-sounding patterns | sloptrim, detector script | `ai-patterns.json` |
| References | refchecker, bibtex-tidy | `references-*` |
| Format | Paper-Linter, chktex, latexmk | `format-*`, `build.txt` |
| Diagrams | TikZ (already used), mermaid-cli for new ones | none |
| Templates | cas-sc, elsarticle, IEEEtran, acmart from TeX Live | none |
| Clean source for submission | arxiv-latex-cleaner | none |

Known noise: refchecker reports a year mismatch when a paper's preprint is older than its published version. Paper-Linter wants one sentence per line.

The limits of 150 words per paragraph and 40 per sentence are our own choice, not a journal rule. Change them in `vale/House`.
