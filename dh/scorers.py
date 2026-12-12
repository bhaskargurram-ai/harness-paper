"""Official-style metrics for the ten domains. All automatic; no LLM judge."""
from __future__ import annotations

import collections
import re
import string

LETTERS = "ABCD"


def _squad_norm(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _latex_norm(s: str) -> str:
    s = s.strip().strip("$").strip()
    m = re.search(r"\\boxed\{(.*)\}", s)
    if m:
        s = m.group(1)
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s)
    for a, b in [("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\dfrac", "\\frac"),
                 ("\\tfrac", "\\frac"), ("^\\circ", ""), ("^{\\circ}", ""), ("\\%", ""), ("%", ""), (" ", "")]:
        s = s.replace(a, b)
    return s.rstrip(".")


def _letter(s: str) -> str:
    m = re.search(r"\b([A-D])\b", (s or "").upper())
    return m.group(1) if m else ""


def _num(s: str):
    s = (s or "").replace(",", "").replace("$", "").replace("%", "").strip()
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*", s)  # a plain fraction a/b
    if m and float(m.group(2)):
        return float(m.group(1)) / float(m.group(2))
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


def normalize(domain: str, s: str) -> str:
    s = s or ""
    if domain in ("medicine", "science"):
        return _letter(s)
    if domain == "math":
        return _latex_norm(s)
    if domain == "finance":
        n = _num(s)
        return "" if n is None else f"{n:.4g}"
    if domain == "hotpot":
        return _squad_norm(s)
    return " ".join(s.lower().split())


def _f1(pred: str, gold: str) -> float:
    p, g = _squad_norm(pred).split(), _squad_norm(gold).split()
    common = collections.Counter(p) & collections.Counter(g)
    same = sum(common.values())
    if not p or not g or same == 0:
        return float(p == g)
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def _math_equal(pred: str, gold: str) -> bool:
    try:  # use the standard checker when it is installed
        from math_verify import parse, verify

        return bool(verify(parse("$" + gold + "$"), parse("$" + pred + "$")))
    except ImportError:
        pass
    a, b = _latex_norm(pred), _latex_norm(gold)
    if a == b:
        return True
    na, nb = _num(a), _num(b)
    return na is not None and nb is not None and re.fullmatch(r"-?[\d.]+", a) is not None \
        and re.fullmatch(r"-?[\d.]+", b) is not None and abs(na - nb) < 1e-6


def _finance_equal(pred: str, gold: float) -> bool:
    p = _num(pred)
    if p is None:
        return False
    tol = max(1e-2, 1e-3 * abs(gold))
    return any(abs(c - gold) <= tol for c in (p, p / 100, p * 100))


def _calendar(s: str):
    m = re.search(r"(Monday|Tuesday|Wednesday|Thursday|Friday)\W+(\d{1,2}:\d{2})\s*-\s*(\d{1,2}:\d{2})", s or "")
    if not m:
        return None
    mins = lambda t: int(t.split(":")[0]) * 60 + int(t.split(":")[1])  # so 09:30 equals 9:30
    return m.group(1), mins(m.group(2)), mins(m.group(3))


def score(item, answer: str) -> dict:
    d, gold = item.domain, item.gold
    if d == "math":
        return {"score": float(_math_equal(answer, gold))}
    if d in ("medicine", "science"):
        return {"score": float(_letter(answer) == gold)}
    if d == "law":
        return {"score": float(normalize(d, answer) == normalize(d, gold))}
    if d == "finance":
        return {"score": float(_finance_equal(answer, float(gold)))}
    if d == "hotpot":
        return {"score": float(_squad_norm(answer) == _squad_norm(gold)), "f1": _f1(answer, gold)}
    if d == "planning":
        p, g = _calendar(answer), _calendar(gold)
        return {"score": float(p is not None and p == g)}
    if d == "code":
        from .tools import run_python

        prog = (answer + "\n\n" + item.meta["hidden_test"] + f"\ncheck({item.meta['entry_point']})\n"
                "print('HIDDEN_TESTS_PASSED')")
        return {"score": float("HIDDEN_TESTS_PASSED" in run_python(prog, timeout=120))}
    if d == "sql":
        from .tools import run_sql

        ok_p, _, rows_p = run_sql(answer, item.ctx["db_path"], timeout=120)
        ok_g, _, rows_g = run_sql(gold, item.ctx["db_path"], timeout=120)
        return {"score": float(ok_p and ok_g and set(rows_p) == set(rows_g))}
    if d == "ifeval":
        from lm_eval.tasks.ifeval.utils import process_results

        r = process_results(item.meta["doc"], [answer])
        return {"score": float(r["prompt_level_strict_acc"]), "inst_strict": float(sum(r["inst_level_strict_acc"]) /
                                                                                   max(1, len(r["inst_level_strict_acc"])))}
    raise ValueError(d)
