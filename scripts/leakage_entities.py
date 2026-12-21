"""Sensitive-entity counts per held-out task, for the leakage proxy (review item R7c).
Run where the datasets can be downloaded (Colab, notebook 22); the statistics are computed offline by
scripts/paper_stats_review.py from the file this writes.

  python scripts/leakage_entities.py --out data/leakage/entities.jsonl

Per task: the task's length in characters and an approximate token count (characters / 4), Presidio entity
counts (PERSON, LOCATION, DATE_TIME, EMAIL_ADDRESS, PHONE_NUMBER, ...), spaCy ORG mentions (Presidio does not
report organisations), and one domain rubric count:
  medicine  patient details: age and sex phrases ("a 45-year-old woman"), plus PERSON/LOCATION/DATE_TIME
  finance   company or organisation names (ORG)
  law       party names (PERSON and ORG)
  sql       schema names: distinct table and column names in the schema shown to the model
  planning  people's names (PERSON)
  math, science: none (the rubric count is 0; detector counts are still reported)
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dh.datasets import load  # noqa: E402

DOMAINS = ["medicine", "science", "sql", "finance", "planning", "math", "law"]
AGE_SEX = re.compile(r"\b\d{1,3}[- ](?:year|month|week|day)[- ]old\b|\b(?:man|woman|boy|girl|male|female|infant|"
                     r"pregnant)\b", re.I)


def schema_names(prompt: str) -> int:
    names = set(re.findall(r"CREATE TABLE\s+[`\"\[]?(\w+)", prompt, re.I))
    for body in re.findall(r"CREATE TABLE[^(]*\((.*?)\n\)", prompt, re.S | re.I):
        for line in body.splitlines():
            m = re.match(r"\s*[`\"\[]?(\w+)[`\"\]]?\s+\w+", line)
            if m and m.group(1).upper() not in ("PRIMARY", "FOREIGN", "CONSTRAINT", "UNIQUE", "CHECK"):
                names.add(m.group(1))
    return len(names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/leakage/entities.jsonl")
    ap.add_argument("--lo", type=int, default=100)
    ap.add_argument("--hi", type=int, default=300)
    a = ap.parse_args()
    from presidio_analyzer import AnalyzerEngine
    import spacy
    analyzer = AnalyzerEngine()
    nlp = spacy.load("en_core_web_lg")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for d in DOMAINS:
            items = load(d, a.hi, skip=a.lo)
            for it in items:
                text = it.prompt
                if d == "sql":  # the schema is not prose: only the question and evidence go to the detectors
                    m = re.search(r"\n\nQuestion: (.*)", text, re.S)
                    prose = m.group(1) if m else ""
                else:
                    prose = text
                ents = Counter(r.entity_type for r in analyzer.analyze(prose[:100000], language="en")
                               if r.score >= 0.5)
                orgs = sum(1 for e in nlp(prose[:100000]).ents if e.label_ == "ORG")
                if d == "medicine":
                    rubric = len(AGE_SEX.findall(prose)) + ents["PERSON"] + ents["LOCATION"] + ents["DATE_TIME"]
                elif d == "finance":
                    rubric = orgs
                elif d == "law":
                    rubric = ents["PERSON"] + orgs
                elif d == "sql":
                    rubric = schema_names(text)
                elif d == "planning":
                    rubric = ents["PERSON"]
                else:
                    rubric = 0
                f.write(json.dumps({"id": str(it.id), "domain": d, "chars": len(text), "tokens": len(text) // 4,
                                    "entities": dict(ents), "org": orgs, "rubric": rubric}) + "\n")
            print(d, len(items), file=sys.stderr)


if __name__ == "__main__":
    main()
