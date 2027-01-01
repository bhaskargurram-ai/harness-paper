"""Loaders for the ten domains. Each returns a fixed, seeded sample of Items.

Field names follow the public releases; the smoke test (scripts in README)
checks every loader end to end before any paid run.
"""
from __future__ import annotations

import ast
import json
import os
import random
import re
import sqlite3
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

CACHE = Path(os.environ.get("DH_CACHE", Path.home() / ".cache" / "domainharness"))
DOMAINS = ["math", "code", "sql", "finance", "medicine", "law", "hotpot", "ifeval", "planning", "science"]
SEED = 0


@dataclass
class Item:
    id: str
    domain: str
    prompt: str
    gold: str
    ctx: dict = field(default_factory=dict)   # resources tools need: db_path, tests, search
    meta: dict = field(default_factory=dict)  # scoring-only data, never shown to the model


def _sample(rows: list, n: int | None) -> list:
    """Seeded shuffle, then the first n: a smaller n is always a subset of a larger one,
    so frontier runs on 150 items pair with cheap-model runs on 300."""
    rows = list(rows)
    random.Random(SEED).shuffle(rows)
    return rows if n is None else rows[:n]


def _fetch(url: str, name: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / name
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path


def _hf(*args, **kw):
    from datasets import load_dataset

    return list(load_dataset(*args, **kw))


# ---------------------------------------------------------------- 1 mathematics
def load_math(n):
    rows = _hf("HuggingFaceH4/MATH-500", split="test")
    return [Item(r["unique_id"], "math", r["problem"], r["answer"]) for r in _sample(rows, n)]


# ---------------------------------------------------------------- 2 code
def _doctest_asserts(prompt: str, entry: str) -> str:
    """Turn '>>> f(x)\\n y' examples in a docstring into visible asserts."""
    lines, out = prompt.splitlines(), []
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith(">>>") and entry in s and i + 1 < len(lines):
            exp = lines[i + 1].strip()
            if exp and not exp.startswith(">>>"):
                line = f"assert {s[3:].strip()} == {exp}"
                try:  # keep only examples that are valid Python (drops docstring ends, prose, '...')
                    ast.parse(line)
                except SyntaxError:
                    continue
                out.append(line)
    return "\n".join(out)


def _mbpp_entry(r: dict) -> str:
    """The function under test: a function defined in the reference code that the first
    example calls (examples may wrap it, e.g. assert math.isclose(f(x), y) or set(f(x)))."""
    defs = re.findall(r"^def\s+(\w+)\s*\(", r.get("code", ""), re.M)
    calls = " ".join(r["test_list"])
    for name in defs:
        if re.search(rf"\b{re.escape(name)}\s*\(", calls):
            return name
    if defs:
        return defs[-1]
    called = re.findall(r"\b([A-Za-z_]\w*)\s*\(", r["test_list"][0])
    skip = {"assert", "set", "sorted", "list", "tuple", "abs", "round", "isclose", "len", "str", "int", "float"}
    return next(c for c in called if c not in skip)


def load_code(n):
    he = _hf("evalplus/humanevalplus", split="test")
    mb = _hf("evalplus/mbppplus", split="test")
    n_he = None if n is None else min(len(he), round(n * 164 / 300))
    n_mb = None if n is None else n - n_he
    items = []
    for r in _sample(he, n_he):
        prompt = ("Complete this Python function. Return the whole function.\n\n" + r["prompt"])
        items.append(Item(r["task_id"], "code", prompt, "",
                          ctx={"tests": _doctest_asserts(r["prompt"], r["entry_point"])},
                          meta={"hidden_test": r["test"], "entry_point": r["entry_point"],
                                "canonical": r["prompt"] + r["canonical_solution"]}))
    for r in _sample(mb, n_mb):
        tests = "\n".join(r["test_list"])
        entry = _mbpp_entry(r)
        prompt = f"{r['prompt']}\nYour code should pass these tests:\n{tests}"
        hidden = r["test"] if "def check" in r["test"] else r["test"] + "\n\ndef check(_):\n    pass\n"
        items.append(Item(f"Mbpp/{r['task_id']}", "code", prompt, "",
                          ctx={"tests": (r.get("test_imports") and "\n".join(r["test_imports"]) + "\n" or "") + tests},
                          meta={"hidden_test": hidden, "entry_point": entry, "canonical": r["code"]}))
    return items


# ---------------------------------------------------------------- 3 databases (BIRD mini-dev)
def _schema(db_path: str) -> str:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    sql = [r[0] for r in con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL")]
    con.close()
    return "\n\n".join(sql)


def load_sql(n):
    """Needs BIRD mini-dev unpacked at $BIRD_DIR (mini_dev_sqlite.json + dev_databases/)."""
    root = Path(os.environ.get("BIRD_DIR", CACHE / "bird_minidev"))
    rows = json.loads((root / "mini_dev_sqlite.json").read_text())
    items = []
    for r in _sample(rows, n):
        db = str(root / "dev_databases" / r["db_id"] / f"{r['db_id']}.sqlite")
        prompt = (f"Database schema (SQLite):\n{_schema(db)}\n\nQuestion: {r['question']}\n"
                  f"Evidence: {r.get('evidence') or 'none'}\n\nWrite one SQLite query that answers the question.")
        items.append(Item(str(r["question_id"]), "sql", prompt, r["SQL"], ctx={"db_path": db},
                          meta={"difficulty": r.get("difficulty")}))
    return items


# ---------------------------------------------------------------- 4 finance (FinQA)
def load_finance(n):
    path = _fetch("https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/test.json", "finqa_test.json")
    rows = [r for r in json.loads(path.read_text()) if isinstance(r["qa"]["exe_ans"], (int, float))]
    items = []
    for r in _sample(rows, n):
        table = "\n".join(" | ".join(c for c in row) for row in r["table"])
        prompt = ("Report text before the table:\n" + "\n".join(r["pre_text"]) + "\n\nTable:\n" + table
                  + "\n\nReport text after the table:\n" + "\n".join(r["post_text"])
                  + f"\n\nQuestion: {r['qa']['question']}")
        items.append(Item(r["id"], "finance", prompt, str(r["qa"]["exe_ans"])))
    return items


# ---------------------------------------------------------------- 5 medicine (MedQA-USMLE 4 options)
def load_medicine(n):
    rows = _hf("GBaker/MedQA-USMLE-4-options", split="test")
    items = []
    for idx, r in _sample(list(enumerate(rows)), n):
        opts = "\n".join(f"{k}. {v}" for k, v in sorted(r["options"].items()))
        items.append(Item(f"medqa-{idx}", "medicine", f"{r['question']}\n\n{opts}", r["answer_idx"]))
    return items


# ---------------------------------------------------------------- 6 law (LegalBench)
LEGAL_TASKS = {
    "abercrombie": "Classify the trademark under the Abercrombie spectrum of distinctiveness.",
    "hearsay": "Decide whether the evidence described is hearsay under the Federal Rules of Evidence.",
    "personal_jurisdiction": "Decide whether the court has personal jurisdiction over the defendant.",
    "proa": "Decide whether the statute contains a private right of action.",
    "ucc_v_common_law": "Decide whether the contract is governed by the UCC or by common law.",
}


def load_law(n):
    per = None if n is None else max(1, n // len(LEGAL_TASKS))
    items = []
    for task, desc in LEGAL_TASKS.items():
        rows = _hf("nguha/legalbench", task, split="test")
        labels = sorted({str(r["answer"]) for r in rows})
        text_key = next(k for k in rows[0] if k not in ("answer", "index", "idx") and isinstance(rows[0][k], str))
        for pos, r in _sample(list(enumerate(rows)), per):
            prompt = f"Task: {desc}\nAllowed labels: {', '.join(labels)}\n\n{r[text_key]}"
            items.append(Item(f"{task}-{pos}", "law", prompt, str(r["answer"]),
                              meta={"task": task}))
    return items


# ---------------------------------------------------------------- 7 open-domain QA (HotpotQA)
_HOTPOT_SEARCH = None


def load_hotpot(n):
    """Retrieval corpus = every paragraph in the dev set's contexts (about 66k), so no
    gold paragraph is handed to the model; it must search for it."""
    global _HOTPOT_SEARCH
    from .tools import Search

    rows = _hf("hotpotqa/hotpot_qa", "distractor", split="validation")
    if _HOTPOT_SEARCH is None:
        seen, passages = set(), []
        for r in rows:
            for title, sents in zip(r["context"]["title"], r["context"]["sentences"]):
                if title not in seen:
                    seen.add(title)
                    passages.append(f"{title}: {''.join(sents)}")
        _HOTPOT_SEARCH = Search(passages)
    return [Item(r["id"], "hotpot", f"Question: {r['question']}", r["answer"], ctx={"search": _HOTPOT_SEARCH},
                 meta={"type": r["type"], "level": r["level"]}) for r in _sample(rows, n)]


# ---------------------------------------------------------------- 8 instruction compliance (IFEval)
def load_ifeval(n):
    rows = _hf("google/IFEval", split="train")
    return [Item(str(r["key"]), "ifeval", r["prompt"], "", meta={"doc": r}) for r in _sample(rows, n)]


# ---------------------------------------------------------------- 9 planning (NATURAL PLAN calendar)
def load_planning(n):
    path = _fetch("https://raw.githubusercontent.com/google-deepmind/natural-plan/main/data/"
                  "calendar_scheduling.json", "natural_plan_calendar.json")
    rows = list(json.loads(path.read_text()).items())
    items = []
    for key, r in _sample(rows, n):
        prompt = r["prompt_0shot"].split("SOLUTION:")[0].rstrip() + (
            "\n\nAnswer in the form 'Monday, 14:30 - 15:30'.")
        items.append(Item(key, "planning", prompt, r["golden_plan"],
                          meta={"num_people": r["num_people"], "num_days": r["num_days"]}))
    return items


# ---------------------------------------------------------------- 9b fresh scheduling tasks (generated, never published)
FRESH_NAMES = ["Anwen", "Bertil", "Cosima", "Dagny", "Eamon", "Fenna", "Gideon", "Halvard", "Ilse", "Joran",
               "Kerensa", "Leopold", "Maelis", "Nikolai", "Odile", "Perrin", "Quilla", "Rasmus", "Saoirse", "Tobiah",
               "Ulla", "Valentin", "Wendeline", "Xavi", "Yrsa", "Zoltan", "Aurelio", "Brielle", "Caspian", "Delphine"]
WEEK = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


def _hm(m: int) -> str:
    return f"{m // 60}:{m % 60:02d}"


def _fresh_task(i: int, easy: bool = False):
    """One calendar task in the NATURAL PLAN format with exactly one valid slot, generated from seed i.
    The tasks did not exist before this study, so no model can have seen them in training."""
    rng = random.Random((20270101 if easy else 20261217) + i)
    people = rng.sample(FRESH_NAMES, rng.choice([2, 2, 3] if easy else [2, 3, 3, 4, 5]))
    days = WEEK[:1 if easy else rng.choice([1, 1, 2, 3, 5])]
    dur = rng.choice([30, 60])
    cells = [(d, t) for d in days for t in range(540, 1020, 30)]
    busy = {p: {c for c in cells if rng.random() < rng.choice([0.2, 0.35, 0.5])} for p in people}
    prefs, banned = [], set()
    if rng.random() < 0.4:  # one stated preference, treated as a hard constraint as in NATURAL PLAN
        p, d, t = rng.choice(people), rng.choice(days), rng.choice(range(660, 960, 30))
        if rng.random() < 0.5:
            prefs.append(f"{p} would rather not meet on {d} after {_hm(t)}. ")
            banned |= {(d, s) for s in range(540, 1020, 30) if s + dur > t}
        else:
            prefs.append(f"{p} can not meet on {d} before {_hm(t)}. ")
            banned |= {(d, s) for s in range(540, 1020, 30) if s < t}

    def feasible():
        out = []
        for d in days:
            for s in range(540, 1020 - dur + 1, 30):
                need = [(d, s + k) for k in range(0, dur, 30)]
                if (d, s) not in banned and all(c not in busy[p] for p in people for c in need):
                    out.append((d, s))
        return out
    slots = feasible()
    if not slots:
        return None
    target = rng.choice(slots)
    tcells = {(target[0], target[1] + k) for k in range(0, dur, 30)}
    for d, s in slots:
        if (d, s) == target:
            continue
        free = [(d, s + k) for k in range(0, dur, 30) if (d, s + k) not in tcells]
        busy[rng.choice(people)].add(rng.choice(free))
    if feasible() != [target]:
        return None
    span = days[0] if len(days) == 1 else (", ".join(days[:-1]) + " or " + days[-1])
    lines = []
    for p in people:
        per_day = []
        for d in days:
            ts = sorted(t for dd, t in busy[p] if dd == d)
            iv = []
            for t in ts:
                if iv and iv[-1][1] == t:
                    iv[-1][1] = t + 30
                else:
                    iv.append([t, t + 30])
            if iv:
                per_day.append(f"{d} during " + ", ".join(f"{_hm(a)} to {_hm(b)}" for a, b in iv))
        if per_day:
            lines.append(f"{p} has blocked their calendar on " + ", ".join(per_day) + "; ")
        else:
            lines.append(f"{p} is free the entire {'day' if len(days) == 1 else 'week'}.")
    names = ", ".join(people[:-1]) + " and " + people[-1]
    length = "half an hour" if dur == 30 else "one hour"
    prompt = ("You are an expert at scheduling meetings. You are given a few constraints on the existing schedule of "
              "each participant, the meeting duration, and possibly some preferences on the meeting time. Note there "
              "exists a solution that works with existing schedule of every participant.\n\n"
              f"TASK: You need to schedule a meeting for {names} for {length} between the work hours of 9:00 to 17:00 "
              f"on {'' if len(days) == 1 else 'either '}{span}. \n\nHere are the existing schedules for everyone "
              f"during the {'day' if len(days) == 1 else 'days'}: \n" + "\n".join(lines) + "\n\n" + "".join(prefs)
              + "Find a time that works for everyone's schedule and constraints. "
              "\n\nAnswer in the form 'Monday, 14:30 - 15:30'.")
    gold = f"Here is the proposed time: {target[0]}, {_hm(target[1])} - {_hm(target[1] + dur)}"
    return Item(f"fresh_{'easy_' if easy else ''}{i}", "planning", prompt, gold, meta={"num_people": len(people), "num_days": len(days)})


def load_fresh(n, easy=False):
    items, i = [], 0
    while len(items) < (n or 300):
        t = _fresh_task(i, easy)
        i += 1
        if t:
            items.append(t)
    return items


# ---------------------------------------------------------------- 10 science (GPQA Diamond)
def load_science(n):
    """Gated on Hugging Face: accept the terms and set HF_TOKEN."""
    rows = _hf("Idavidrein/gpqa", "gpqa_diamond", split="train")
    items = []
    for idx, r in _sample(list(enumerate(rows)), n):
        opts = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        order = list(range(4))
        random.Random(1000 + idx).shuffle(order)
        gold = "ABCD"[order.index(0)]
        body = "\n".join(f"{'ABCD'[i]}. {opts[j].strip()}" for i, j in enumerate(order))
        items.append(Item(f"gpqa-{idx}", "science", f"{r['Question'].strip()}\n\n{body}", gold))
    return items


LOADERS = {d: globals()[f"load_{d}"] for d in DOMAINS}
LOADERS["fresh"] = load_fresh
LOADERS["fresh_easy"] = lambda n: load_fresh(n, easy=True)  # two or three people, one day


def load(domain: str, n: int | None = 300, skip: int = 0) -> list[Item]:
    """The first n items of the domain's fixed order, without the first `skip` (the development items)."""
    items = LOADERS[domain](n)
    if not skip:
        return items
    if domain == "law":  # sampled per task, so the development items are the first skip/5 of each task
        seen, out = {}, []
        for it in items:
            seen[it.meta["task"]] = seen.get(it.meta["task"], 0) + 1
            if seen[it.meta["task"]] > skip // len(LEGAL_TASKS):
                out.append(it)
        return out
    return items[skip:]
