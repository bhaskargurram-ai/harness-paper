"""Probe: which kind of second look catches a model's own errors?

For every item this collects, from the same model:
  base        one step-by-step answer
  sc1, sc2    two more answers to the identical prompt (self-consistency; the control)
  mr1, mr2    answers to two transformed versions of the task whose effect on the answer is known
              (options shuffled, times shifted, rows reordered, question restated); mapped back
  alt         the answer reached through a different representation (a program, or free recall
              before seeing the options), where the domain has one
  selfcheck   the model's step-by-step verdict on its own base answer
  ptrue       P(yes) when asked, without reasoning, whether the base answer is correct
Everything is stored per item, so every gate and vote can be compared offline (dh.probe_report).

  python -m dh.probe --model vllm:Qwen/Qwen3-8B@http://localhost:8001/v1 --out probe --lo 0 --hi 50
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .baselines import PLAIN_SYS
from .cards import load_card
from .datasets import load
from .harness import ANSWER_RE, _code_block, extract_answer
from .models import make_model
from .scorers import LETTERS, _calendar, _finance_equal, _letter, _math_equal, _num, normalize, score
from .tools import run_python, run_sql

PROBE_DOMAINS = ["medicine", "science", "sql", "finance", "planning", "math", "law"]
COT = "\n\nThink step by step, then give the final answer."
MAX_OUT = int(os.environ.get("DH_PROBE_MAX_TOKENS", "8000"))  # lower for short-context models
# Sampling override for the temperature sweep; unset = the settings shipped with the model (vLLM generation_config).
TEMP = os.environ.get("DH_TEMPERATURE")
# "0" switches reasoning off for every call (the non-reasoning configuration, review item R7d).
# "0" or "1": every answering call uses this meaning-neutral wording of the instructions (NEUTRAL) instead of the
# default one. Used to repeat the whole study under a second prompt.
WORDING = os.environ.get("DH_WORDING")
THINK_OFF = os.environ.get("DH_THINK", "1") == "0"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


# ------------------------------------------------------------------ model access
def ask(model, system: str, user: str, think: bool = True, max_tokens: int = 8000, logprobs: bool = False):
    """One call. Returns (text, output_tokens, first-token top logprobs or None).
    Self-hosted models are called directly so reasoning can be switched off for short helper calls."""
    if THINK_OFF:
        think = False
    from .models import OpenAICompatModel
    client = getattr(model, "client", None) if isinstance(model, OpenAICompatModel) else None  # hosted Claude: chat()
    if client is None or getattr(model, "responses", False):
        r = model.chat(system, [{"role": "user", "content": user}])
        return r.text, r.output_tokens, None
    kw = {"logprobs": True, "top_logprobs": 10} if logprobs else {}
    if TEMP and not logprobs:
        kw["temperature"] = float(TEMP)
    # A queued request must wait, not time out: a timed-out request is retried while the server
    # is still generating the first copy, and under load that waste snowballs.
    client = client.with_options(timeout=7200, max_retries=0)
    max_tokens = min(max_tokens, MAX_OUT)
    for wait in (5, 20, 60, 5, 5, None):
        try:
            resp = client.chat.completions.create(
                model=model.name, max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                extra_body={"chat_template_kwargs": {"enable_thinking": think}}, **kw)
            break
        except Exception as e:  # noqa: BLE001 - a loaded local server times out now and then
            if "maximum context length" in str(e) and max_tokens > 600:
                max_tokens //= 2  # a long prompt on a short-context model: leave less room for the answer
                continue
            if wait is None or "maximum context length" in str(e):
                return "", 0, None
            time.sleep(wait)
    ch = resp.choices[0]
    top = None
    if logprobs and ch.logprobs and ch.logprobs.content:
        top = {t.token: t.logprob for t in ch.logprobs.content[0].top_logprobs}
    return ch.message.content or "", (resp.usage.completion_tokens if resp.usage else 0), top


def answer_call(model, card, prompt: str):
    """One answering call under the default instructions, or under a second wording of them (DH_WORDING)."""
    if not WORDING:
        return ask(model, PLAIN_SYS.format(fmt=card.answer_format), prompt + COT)
    sys_t, tail = NEUTRAL[int(WORDING)]
    return ask(model, sys_t.format(fmt=card.answer_format), tail.format(task=prompt) if "{task}" in tail else prompt + tail)


def read_answer(text: str, domain: str) -> str:
    if "<think>" in text and "</think>" not in text:  # ran out of room while reasoning
        return ""
    if domain == "sql":
        tail = re.sub(r"^.*</think>", "", text or "", flags=re.S)
        fenced = re.findall(r"```(?:sqlite|sql)?\s*\n?(.*?)```", tail, re.S | re.I)
        if not ANSWER_RE.search(tail) and fenced:  # no answer tag: the last fenced query, not the closing fence
            return fenced[-1].strip()
        return unfence(extract_answer(text, domain))
    return extract_answer(text, domain)


def unfence(query: str) -> str:
    """A query wrapped in a markdown code fence is still the same query."""
    m = re.search(r"```(?:sqlite|sql)?\s*\n?(.*?)```", query or "", re.S | re.I)
    return (m.group(1) if m else re.sub(r"^```(?:sqlite|sql)?", "", query or "", flags=re.I)).strip()


def rescore_sql(folder: str) -> None:
    """Re-run stored SQL answers after a change to answer clean-up; no model calls."""
    path = Path(folder) / "sql.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    items = {it.id: it for it in load("sql", None)}
    changed = 0
    for r in rows:
        it = items[r["id"]]
        for k, v in r["answers"].items():
            if v and ("```" in v or v.startswith("ite\n")):  # "ite": what an earlier reader left of a ```sqlite fence
                r["answers"][k] = unfence(v.removeprefix("ite\n"))
                r["keys"][k] = _sql_key(it, r["answers"][k])
                changed += 1
        finish(it, r)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"sql: {changed} fenced answers re-run in {len(rows)} rows")


# ------------------------------------------------------------------ transformed versions of a task
def _mcq_parts(prompt: str):
    if "\n\nA. " not in prompt:
        return None
    head, tail = prompt.rsplit("\n\nA. ", 1)
    opts = re.split(r"\n(?=[B-D]\. )", "A. " + tail)
    return (head, [o[3:] for o in opts]) if len(opts) == 4 else None


def _mcq_variant(prompt: str, perm: list[int]):
    parts = _mcq_parts(prompt)
    if not parts:
        return None
    head, opts = parts
    body = "\n".join(f"{LETTERS[i]}. {opts[j]}" for i, j in enumerate(perm))
    back = lambda a: LETTERS[perm[LETTERS.index(_letter(a))]] if _letter(a) else ""  # noqa: E731
    return f"{head}\n\n{body}", back


def _shift_times(text: str, minutes: int) -> str:
    def f(m):
        t = int(m.group(1)) * 60 + int(m.group(2)) + minutes
        return f"{t // 60}:{t % 60:02d}"
    return re.sub(r"\b(\d{1,2}):(\d{2})\b", f, text)


def _shift_days(text: str, k: int) -> str:
    return re.sub("|".join(DAYS), lambda m: DAYS[(DAYS.index(m.group(0)) + k) % 5], text)


def _planning_time(prompt: str):
    back = lambda a: _shift_times(a, -60)  # noqa: E731
    return _shift_times(prompt, 60), back


def _planning_order(prompt: str):
    lines = prompt.split("\n")
    idx = [i for i, l in enumerate(lines) if l.rstrip().endswith(";")]
    if idx:
        block = [lines[i] for i in idx][::-1]
        for i, l in zip(idx, block):
            lines[i] = l
    out = "\n".join(lines)
    if "Friday" in out:  # a day shift would wrap around the week and change "earliest"
        return out, (lambda a: a)
    return _shift_days(out, 1), (lambda a: _shift_days(a, -1))


def _finance_rows(prompt: str):
    m = re.search(r"\n\nTable:\n(.*?)\n\nReport text after the table:", prompt, re.S)
    if not m:
        return None
    rows = m.group(1).split("\n")
    if len(rows) < 3:
        return None
    new = "\n".join(rows[:1] + rows[1:][::-1])
    return prompt[:m.start(1)] + new + prompt[m.end(1):], (lambda a: a)


def _finance_question_first(prompt: str):
    if "\n\nQuestion: " not in prompt:
        return None
    doc, q = prompt.rsplit("\n\nQuestion: ", 1)
    return f"Question: {q}\n\nAnswer it from this report.\n\n{doc}", (lambda a: a)


def _sql_schema_order(prompt: str):
    m = re.match(r"(Database schema \(SQLite\):\n)(.*?)(\n\nQuestion: .*)\Z", prompt, re.S)
    if not m:
        return None
    tables = m.group(2).split("\n\n")
    return m.group(1) + "\n\n".join(tables[::-1]) + m.group(3), (lambda a: a)


def _law_labels(prompt: str):
    m = re.search(r"^Allowed labels: (.*)$", prompt, re.M)
    if not m:
        return None
    labels = ", ".join(m.group(1).split(", ")[::-1])
    return prompt[:m.start(1)] + labels + prompt[m.end(1):], (lambda a: a)


def _law_text_first(prompt: str):
    if "\n\n" not in prompt:
        return None
    head, text = prompt.split("\n\n", 1)
    return f"{text}\n\n{head}", (lambda a: a)


RESTATE = {
    "math": [
        "Rewrite this problem in different words without changing its mathematical content. Keep every number, "
        "expression and piece of LaTeX exactly as given. Do not solve it. Output only the rewritten problem.",
        "Restate this problem as a precise statement: first list what is given, then say exactly what must be "
        "found and in what form. Keep every number and expression exactly. Do not solve it. Output only the "
        "restated problem.",
    ],
    "sql": [
        "Rewrite this question in different words without changing what it asks for. Keep every name, value and "
        "condition. Do not answer it. Output only the rewritten question.",
    ],
    "code": [
        "Rewrite this programming task in different words without changing what the function must do. Keep the "
        "function name, its signature and every example exactly as given. Do not write the code. Output only the "
        "rewritten task.",
    ],
}


def _restate(model, domain: str, prompt: str, which: int):
    """A model-written restatement of the task (used where no exact transformation exists)."""
    instr = RESTATE[domain][which]
    if domain == "sql":
        m = re.search(r"\n\nQuestion: (.*?)\nEvidence: ", prompt, re.S)
        if not m:
            return None
        text, _, _ = ask(model, instr, m.group(1), think=False, max_tokens=600)
        text = read_answer(text, "ifeval").strip()
        return (prompt[:m.start(1)] + text + prompt[m.end(1):], (lambda a: a)) if text else None
    text, _, _ = ask(model, instr, prompt, think=False, max_tokens=1500)
    text = read_answer(text, "ifeval").strip()
    return (text, (lambda a: a)) if text else None


# ------------------------------------------------------------------ code generation (review item R6b)
CODE_NAME = "target_function"


def _split_args(sig: str) -> list[str]:
    """Top-level comma split of a parameter list (commas inside brackets belong to type hints)."""
    out, depth, cur = [], 0, ""
    for ch in sig:
        depth += ch in "([{"
        depth -= ch in ")]}"
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    return [x for x in (out + [cur]) if x.strip()]


def _code_rename(item):
    """T1: consistent renaming of the function and of its parameters (names of three or more characters).
    Calls are positional, so mapping back only needs the function's original name."""
    entry = item.meta["entry_point"]
    p = re.sub(rf"\b{re.escape(entry)}\b", CODE_NAME, item.prompt)
    m = re.search(rf"def {CODE_NAME}\s*\((.*?)\)\s*(?:->[^:]*)?:", p, re.S)
    if m:
        for i, a in enumerate(_split_args(m.group(1))):
            name = a.split(":")[0].split("=")[0].strip().lstrip("*")
            if len(name) >= 3 and name.isidentifier() and name not in ("self", "cls"):
                p = re.sub(rf"\b{re.escape(name)}\b", f"arg{i}", p)
    return p, (lambda a: re.sub(rf"\b{CODE_NAME}\b", entry, a))


def _code_examples_reversed(item):
    """T2: the worked examples (docstring >>> blocks, or the listed asserts) in reverse order; the answer is
    unchanged. Returns None when the task shows fewer than two examples."""
    p = item.prompt
    if "Your code should pass these tests:\n" in p:  # MBPP: one assert per line after the marker
        head, tests = p.split("Your code should pass these tests:\n", 1)
        lines = [l for l in tests.splitlines() if l.strip()]
        if len(lines) < 2:
            return None
        return head + "Your code should pass these tests:\n" + "\n".join(lines[::-1]), (lambda a: a)
    lines = p.splitlines()
    blocks, i = [], 0
    while i < len(lines):  # a block: one '>>>' line and the output lines under it
        if lines[i].strip().startswith(">>>"):
            j = i + 1
            while (j < len(lines) and lines[j].strip() and not lines[j].strip().startswith(">>>")
                   and '"""' not in lines[j] and "'''" not in lines[j]):
                j += 1
            blocks.append((i, j))
            i = j
        else:
            i += 1
    if len(blocks) < 2:
        return None
    rev = [lines[a:b] for a, b in blocks][::-1]
    new, pos = [], 0
    for (a, b), chunk in zip(blocks, rev):
        new += lines[pos:a] + chunk
        pos = b
    new += lines[pos:]
    return "\n".join(new), (lambda a: a)


def variant(model, item, i: int):
    """The i-th transformed prompt (0 or 1) and a function mapping its answer back to the original task."""
    d, p = item.domain, item.prompt
    if d == "code":
        return _code_rename(item) if i == 0 else (_code_examples_reversed(item) or _restate(model, d, p, 0))
    if d in ("medicine", "science"):
        return _mcq_variant(p, [[3, 2, 1, 0], [2, 3, 0, 1]][i])
    if d == "planning":
        return (_planning_time, _planning_order)[i](p)
    if d == "finance":
        return (_finance_rows, _finance_question_first)[i](p)
    if d == "law":
        return (_law_labels, _law_text_first)[i](p)
    if d == "sql":
        return _sql_schema_order(p) if i == 0 else _restate(model, d, p, 0)
    if d == "math":
        return _restate(model, d, p, i)
    return None


# ------------------------------------------------------------------ a different route to the answer
POT = ("Solve the task by writing one Python program. Do not work the answer out yourself: the program must "
       "compute it from the data in the task and print only the final answer{fmt}. Standard library and sympy "
       "are available. Put the program in one ```python block.")
POT_FMT = {"math": " as LaTeX (for example with sympy.latex), fully simplified",
           "finance": " as a decimal number",
           "planning": " in the form 'Monday, 14:30 - 15:30'"}


def alt_route(model, card, item, sys_prompt):
    d = item.domain
    if d in POT_FMT:
        text, out, _ = ask(model, POT.format(fmt=POT_FMT[d]), item.prompt)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        code = _code_block(text) if "<think>" not in text else None
        if not code:
            return "", out, text
        res = run_python(code, timeout=30)
        lines = [l for l in res.splitlines() if l.strip()]
        bad = not lines or "Stderr:" in res or res.startswith("Error") or res.startswith("(no output")
        return ("" if bad else lines[-1].strip().strip("$")), out, text + "\n--- output ---\n" + res
    if d in ("medicine", "science"):
        parts = _mcq_parts(item.prompt)
        if not parts:
            return "", 0, ""
        head, opts = parts
        text, out, _ = ask(model, "Answer the question in one short phrase or sentence. No options are given; "
                           "answer from your own knowledge. Put the answer inside <answer></answer>.", head + COT)
        free = read_answer(text, "ifeval")
        if not free:
            return "", out, text
        body = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
        pick, out2, _ = ask(model, "Reply with one letter only (A, B, C or D), or NONE.",
                            f"Question:\n{head}\n\nA candidate answer: {free}\n\nOptions:\n{body}\n\nWhich option "
                            "says the same thing as the candidate answer? Do not judge whether it is right. "
                            "Reply NONE if no option matches it.", think=False, max_tokens=10)
        pick = read_answer(pick, "ifeval")
        letter = "" if "NONE" in pick.upper() else _letter(pick)
        return letter, out + out2, text + f"\n--- matched to --- {pick}"
    return None, 0, ""


# ------------------------------------------------------------------ verdicts on the base answer
def _shown(item, ans: str) -> str:
    if item.domain == "sql":
        ok, text, _ = run_sql(ans, item.ctx["db_path"], max_rows=5)
        return f"{ans}\n\nIt returns: {text[:600]}"
    return ans


def self_check(model, item, ans: str):
    text, out, _ = ask(model, "You are checking a proposed answer. Work through the task yourself step by step, "
                       "then end with <answer>correct</answer> or <answer>incorrect</answer>.",
                       f"{item.prompt}\n\nProposed answer: {_shown(item, ans)}\n\nIs the proposed answer correct?")
    v = read_answer(text, "ifeval").lower()
    return (None if not v else 0 if "incorrect" in v else 1 if "correct" in v else None), out, text


def p_true(model, item, ans: str):
    text, _, top = ask(model, "Reply with exactly one word: Yes or No.",
                       f"{item.prompt}\n\nProposed answer: {_shown(item, ans)}\n\nIs the proposed answer correct?",
                       think=False, max_tokens=3, logprobs=True)
    if top:
        yes = sum(math.exp(lp) for t, lp in top.items() if t.strip().lower().startswith("yes"))
        no = sum(math.exp(lp) for t, lp in top.items() if t.strip().lower().startswith("no"))
        if yes + no > 0:
            return yes / (yes + no)
    t = read_answer(text, "ifeval").strip().lower()
    return 1.0 if t.startswith("yes") else 0.0 if t.startswith("no") else None


# ------------------------------------------------------------------ one item
def _sql_key(item, query: str) -> str:
    """A query is represented by the rows it returns, so two different queries can agree."""
    if not query.strip():
        return ""
    ok, _, rows = run_sql(query, item.ctx["db_path"], timeout=30)
    if not ok:
        return ""
    return hashlib.md5(repr(sorted(set(rows), key=repr)).encode()).hexdigest()


# Differential execution: each program is run on the same inputs (the calls shown in the task plus inputs the
# model writes from the signature, never the hidden tests); two programs agree when every output and every
# raised exception type match. A program that does not load agrees with nothing.
CODE_RUNNER = r"""
import json as _json, signal as _signal
def _alarm(*_):
    raise TimeoutError()
_signal.signal(_signal.SIGALRM, _alarm)
_ns, _res = {{"__name__": "answer"}}, []
try:
    _signal.alarm(5)
    exec(compile({program!r}, "answer", "exec"), _ns)
    _signal.alarm(0)
    _f = _ns[{entry!r}]
except BaseException as _e:
    print("@@LOAD_FAIL@@", type(_e).__name__)
    raise SystemExit(0)
for _src in {calls!r}:
    try:
        _signal.alarm(2)
        _args = eval(_src, dict(_ns))
        _out = _f(*_args) if isinstance(_args, tuple) else _f(_args)
        _signal.alarm(0)
        _res.append("R:" + repr(_out)[:2000])
    except BaseException as _e:
        _signal.alarm(0)
        _res.append("E:" + type(_e).__name__)
print("@@KEY@@" + _json.dumps(_res))
"""
INPUTS_PROMPT = ("Write {k} different, valid inputs for calling the function below, covering typical and edge cases. "
                 "Do not implement the function. Give a Python list of argument tuples (one tuple per call, "
                 "even for one argument) inside <answer></answer>, using only literals.")


def _code_calls(item, model=None, k: int = 8) -> list[str]:
    """Argument tuples (as source text) shared by every arm of one task."""
    import ast
    entry, calls = item.meta["entry_point"], []
    try:
        for node in ast.walk(ast.parse(item.ctx.get("tests") or "")):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == entry and not node.keywords:
                calls.append("(" + "".join(ast.unparse(a) + ", " for a in node.args) + ")")
    except SyntaxError:
        pass
    if model is not None:
        text, _, _ = ask(model, INPUTS_PROMPT.format(k=k), item.prompt, think=False, max_tokens=1500)
        try:
            for t in ast.literal_eval(read_answer(text, "ifeval").strip())[:k]:
                calls.append(repr(t if isinstance(t, tuple) else (t,)))
        except Exception:  # noqa: BLE001 - unreadable inputs: the shown examples alone are used
            pass
    return list(dict.fromkeys(calls))


def _code_key(item, program: str, calls: list[str]) -> str:
    if not (program or "").strip():
        return ""
    import subprocess
    import tempfile
    src = CODE_RUNNER.format(program=program, entry=item.meta["entry_point"], calls=calls)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "run.py"
        f.write_text(src)
        try:
            p = subprocess.run([sys.executable, "-I", str(f)], capture_output=True, text=True, cwd=d,
                               timeout=10 + 3 * len(calls), env={"PYTHONHASHSEED": "0", "PATH": os.environ.get("PATH", "")})
        except subprocess.TimeoutExpired:
            return ""  # a program that hangs agrees with nothing
    m = re.search(r"@@KEY@@(.*)", p.stdout)
    if not m:
        return ""
    return hashlib.md5(m.group(1).encode()).hexdigest()


SELFTEST_PROMPT = ("Write 5 assert statements that a correct implementation of the function below must pass, "
                   "covering typical and edge cases. Do not implement the function. Put only the asserts inside "
                   "<answer></answer>, one per line, with no markdown fences.")


def code_selftest(model, item, ans: str):
    """Self-generated tests (the code-cascade baseline): the share of the model's own asserts the answer passes."""
    from .tools import run_python
    text, out, _ = ask(model, SELFTEST_PROMPT, item.prompt)
    tests = [l.strip() for l in read_answer(text, "ifeval").splitlines() if l.strip().startswith("assert")]
    if not tests or not ans:
        return None, out
    ok = sum("SELFTEST_OK" in run_python(ans + "\n\n" + t + "\nprint('SELFTEST_OK')", timeout=10) for t in tests)
    return ok / len(tests), out


def probe_item(model, card, item, calls: ThreadPoolExecutor, keep_text: bool, extras: bool = True,
               mode: str = "") -> dict:
    """mode "" or "core": the original runs. "gate": only the five answers (seed and temperature reruns).
    "full": the five answers plus self-verdict, P(True) and stated confidence on the base answer (new small models)."""
    sys_prompt = PLAIN_SYS.format(fmt=card.answer_format)
    d = item.domain

    def solve(prompt, back=None):
        text, out, _ = answer_call(model, card, prompt)
        a = read_answer(text, d)
        try:
            a = back(a) if back and a else a
        except Exception:  # noqa: BLE001 - an answer the mapping cannot read counts as no answer
            a = ""
        return a, out, text

    def transformed(i):
        v = variant(model, item, i)
        return solve(*v) if v else (None, 0, "")

    futs = {"base": calls.submit(solve, item.prompt), "sc1": calls.submit(solve, item.prompt),
            "sc2": calls.submit(solve, item.prompt), "mr1": calls.submit(transformed, 0),
            "mr2": calls.submit(transformed, 1)}
    if d == "code":  # four repeats in the same pass, so every repeat-based baseline is on the same outputs
        futs["sc3"], futs["sc4"] = calls.submit(solve, item.prompt), calls.submit(solve, item.prompt)
        fut_calls = calls.submit(_code_calls, item, model)
    elif extras:
        futs["alt"] = calls.submit(alt_route, model, card, item, sys_prompt)
    base = futs["base"].result()
    fut_selftest = calls.submit(code_selftest, model, item, base[0]) if d == "code" and base[0] else None
    fut_check = calls.submit(self_check, model, item, base[0]) if base[0] and mode != "gate" else None
    fut_ptrue = calls.submit(p_true, model, item, base[0]) if base[0] and (extras or mode == "full") else None
    fut_stated = calls.submit(stated_confidence, model, item, base[0]) if base[0] and mode == "full" else None
    arms = {k: f.result() for k, f in futs.items()}
    row = {"id": item.id, "domain": d, "gold": item.gold,
           "answers": {k: v[0] for k, v in arms.items()},      # None = this arm does not exist for the domain
           "out_tokens": {k: v[1] for k, v in arms.items()}}
    if d == "sql":
        row["keys"] = {k: (None if v[0] is None else _sql_key(item, v[0])) for k, v in arms.items()}
        row["gold_key"] = _sql_key(item, item.gold)
    if d == "code":
        shared = fut_calls.result()
        row["n_inputs"] = len(shared)
        row["keys"] = {k: (None if v[0] is None else _code_key(item, v[0], shared)) for k, v in arms.items()}
        st = fut_selftest.result() if fut_selftest else (None, 0)
        row["selftest"], row["out_tokens"]["selftest"] = st
    check = fut_check.result() if fut_check else (None, 0, "")
    row["selfcheck"] = check[0]
    row["out_tokens"]["selfcheck"] = check[1]
    row["ptrue"] = fut_ptrue.result() if fut_ptrue else None
    if mode == "full":
        row["stated"] = fut_stated.result() if fut_stated else None
    if keep_text:
        row["texts"] = {**{k: v[2] for k, v in arms.items()}, "selfcheck": check[2]}
    return row


# ------------------------------------------------------------------ additional baselines on stored rows
def stated_confidence(model, item, ans: str):
    """The model's stated probability (0 to 1) that a proposed answer is correct, from one short call."""
    text, _, _ = ask(model, "Reply with only a number from 0 to 100: the probability, in percent, that the "
                     "proposed answer is correct.",
                     f"{item.prompt}\n\nProposed answer: {_shown(item, ans)}\n\nProbability that it is correct:",
                     think=False, max_tokens=8)
    m = re.search(r"\d+(?:\.\d+)?", text or "")
    return min(1.0, float(m.group()) / 100) if m else None


def restatements(model, item):
    """The model-written restatements a domain uses, with their output tokens and seconds (for audit and cost)."""
    out = []
    for instr in RESTATE.get(item.domain, []):
        src = item.prompt
        if item.domain == "sql":
            m = re.search(r"\n\nQuestion: (.*?)\nEvidence: ", item.prompt, re.S)
            if not m:
                continue
            src = m.group(1)
        t0 = time.time()
        text, tok, _ = ask(model, instr, src, think=False, max_tokens=600 if item.domain == "sql" else 1500)
        out.append({"source": src, "text": read_answer(text, "ifeval").strip(), "out_tokens": tok,
                    "seconds": round(time.time() - t0, 2)})
    return out


def more_item(model, card, item, stored: dict, calls: ThreadPoolExecutor) -> dict:
    """Two more answers to the unchanged task (so five plain samples can be compared with two repeats plus two
    transformed versions at equal cost), and two one-call confidence baselines on the stored base answer."""
    sys_prompt = PLAIN_SYS.format(fmt=card.answer_format)
    d = item.domain

    def solve():
        t0 = time.time()
        text, out, _ = answer_call(model, card, item.prompt)
        return read_answer(text, d), out, round(time.time() - t0, 2)

    # DH_MORE_KEYS names further repeats (for example sc5,sc6,sc7,sc8); the confidence baselines are then skipped
    extra = [k for k in os.environ.get("DH_MORE_KEYS", "").split(",") if k]
    futs = {k: calls.submit(solve) for k in (extra or ("sc3", "sc4"))}
    base = stored["answers"].get("base") or ""
    f_p = calls.submit(p_true, model, item, base) if base and not extra else None
    f_c = calls.submit(stated_confidence, model, item, base) if base and not extra else None
    f_r = calls.submit(restatements, model, item) if not extra else None
    row = {k: stored[k] for k in ("id", "domain", "gold", "selfcheck")}
    row["answers"] = dict(stored["answers"])
    row["out_tokens"] = dict(stored["out_tokens"])
    row["seconds"] = {}
    if d == "sql":
        row["keys"], row["gold_key"] = dict(stored["keys"]), stored["gold_key"]
    for k, f in futs.items():
        a, out, sec = f.result()
        row["answers"][k], row["out_tokens"][k], row["seconds"][k] = a, out, sec
        if d == "sql":
            row["keys"][k] = _sql_key(item, a)
    if extra:
        return row
    row["ptrue"] = f_p.result() if f_p else None
    row["stated"] = f_c.result() if f_c else None
    row["restated"] = f_r.result()
    return row



# ------------------------------------------------------------------ revision baselines on stored rows
# Meaning-neutral prompt variation: the task text is unchanged, only the instruction wording and layout differ.
# This separates "any prompt variation" from transformations with a known effect on the answer.
NEUTRAL = [
    ("Solve the following task carefully. {fmt}", "\n\nWork through it one step at a time and then state your final answer."),
    ("You will be given a task. Read it closely and respond. {fmt}", "Task:\n\n{task}\n\nReason it out before giving the final answer."),
]


def rev_item(model, card, item, stored: dict, calls: ThreadPoolExecutor) -> dict:
    """Extra baselines requested in review, on the stored rows: two meaning-neutral rewordings, a program-of-thought
    (or free-answer) route as in mixture-of-thought cascades, three more self-verdicts and four more stated
    confidences on the base answer (five-call versions of the one-call gates), and P(True) and stated confidence
    for each additional answer."""
    d = item.domain

    def neutral(i):
        sys_t, tail = NEUTRAL[i]
        user = tail.format(task=item.prompt) if "{task}" in tail else item.prompt + tail
        t0 = time.time()
        text, out, _ = ask(model, sys_t.format(fmt=card.answer_format), user)
        return read_answer(text, d), out, round(time.time() - t0, 2)

    def alt():
        t0 = time.time()
        a, out, _ = alt_route(model, card, item, PLAIN_SYS.format(fmt=card.answer_format))
        return a, out, round(time.time() - t0, 2)

    futs = {"nx1": calls.submit(neutral, 0), "nx2": calls.submit(neutral, 1), "alt": calls.submit(alt)}
    base = stored["answers"].get("base") or ""
    f_sv = [calls.submit(self_check, model, item, base) for _ in range(3)] if base else []
    f_st = [calls.submit(stated_confidence, model, item, base) for _ in range(4)] if base else []
    # runs made with --mode gate carry no confidence on the base answer yet
    f_v0 = calls.submit(self_check, model, item, base) if base and stored.get("selfcheck") is None else None
    f_p0 = calls.submit(p_true, model, item, base) if base and stored.get("ptrue") is None else None
    f_s0 = calls.submit(stated_confidence, model, item, base) if base and stored.get("stated") is None else None
    f_conf = {}
    for k in ("sc1", "sc2", "mr1", "mr2"):
        a = stored["answers"].get(k)
        if a:
            f_conf[k] = (calls.submit(p_true, model, item, a), calls.submit(stated_confidence, model, item, a))
    row = {k: stored[k] for k in ("id", "domain", "gold", "selfcheck", "ptrue") if k in stored}
    row["answers"] = dict(stored["answers"])
    row["out_tokens"] = dict(stored["out_tokens"])
    row["seconds"] = {}
    if d == "sql":
        row["keys"], row["gold_key"] = dict(stored["keys"]), stored["gold_key"]
    for k, f in futs.items():
        a, out, sec = f.result()
        row["answers"][k], row["out_tokens"][k], row["seconds"][k] = a, out, sec
        if d == "sql":
            row["keys"][k] = None if a is None else _sql_key(item, a)
    row["selfcheck_more"] = [f.result()[0] for f in f_sv]
    row["out_tokens"]["selfcheck_more"] = sum(f.result()[1] for f in f_sv)
    row["stated_more"] = [f.result() for f in f_st]
    if f_v0:
        row["selfcheck"], row["out_tokens"]["selfcheck"] = f_v0.result()[:2]
    if f_p0:
        row["ptrue"] = f_p0.result()
    row["stated"] = f_s0.result() if f_s0 else stored.get("stated")
    row["conf_other"] = {k: {"ptrue": fp.result(), "stated": fs.result()} for k, (fp, fs) in f_conf.items()}
    return row


# ------------------------------------------------------------------ verifier baselines (review item R7b)
def verify_item(model, card, item, stored: dict, calls: ThreadPoolExecutor) -> dict:
    """Another model's verdict on the stored base answer of a small model: a step-by-step correct/incorrect
    verdict and P(yes). With a hosted model every task leaves the premises; with a second local model none does."""
    base = stored["answers"].get("base") or ""
    t0 = time.time()
    fv = calls.submit(self_check, model, item, base) if base else None
    fp = calls.submit(p_true, model, item, base) if base else None
    v = fv.result() if fv else (None, 0, "")
    return {"id": stored["id"], "domain": stored["domain"], "verdict": v[0], "out_tokens": v[1],
            "vptrue": fp.result() if fp else None, "seconds": round(time.time() - t0, 2)}


# ------------------------------------------------------------------ comparing answers (main thread)
def same(domain: str, a, b) -> bool:
    if not a or not b:
        return False
    if domain == "math":
        return _math_equal(a, b)
    if domain == "finance":
        nb = _num(b)
        return nb is not None and _finance_equal(a, nb)
    if domain in ("medicine", "science"):
        return _letter(a) == _letter(b) != ""
    if domain == "planning":
        return _calendar(a) is not None and _calendar(a) == _calendar(b)
    if domain in ("sql", "code"):
        return a == b  # row-set keys / behaviour keys
    return normalize(domain, a) == normalize(domain, b)


def finish(item, row: dict) -> dict:
    """Score every arm against the gold answer and group the arms' answers into agreement clusters."""
    d = item.domain
    vals = row["keys"] if d in ("sql", "code") else row["answers"]
    correct, cluster, reps = {}, {}, []
    for k, a in vals.items():
        if a is None:
            continue
        if d == "sql":
            correct[k] = float(bool(a) and a == row["gold_key"])
        else:
            ans = row["answers"][k] if d == "code" else a
            try:
                correct[k] = score(item, ans)["score"] if ans else 0.0
            except Exception:  # noqa: BLE001
                correct[k] = 0.0
        if not a:
            cluster[k] = -1  # no usable answer
            continue
        for ci, rep in enumerate(reps):
            try:
                if same(d, a, rep):
                    cluster[k] = ci
                    break
            except Exception:  # noqa: BLE001
                pass
        else:
            reps.append(a)
            cluster[k] = len(reps) - 1
    row["correct"], row["cluster"] = correct, cluster
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--rescore-sql", help="folder of probe rows: strip code fences from SQL answers and re-run them")
    ap.add_argument("--domains", nargs="+", default=PROBE_DOMAINS)
    ap.add_argument("--lo", type=int, default=0)
    ap.add_argument("--hi", type=int, default=50)
    ap.add_argument("--out", default="probe")
    ap.add_argument("--workers", type=int, default=96, help="model calls in flight")
    ap.add_argument("--minutes", type=float, default=0, help="stop taking results after this long (0 = no limit)")
    ap.add_argument("--no-text", action="store_true")
    ap.add_argument("--core", action="store_true",
                    help="only base, same-prompt repeats, transformed versions and the self-check verdict")
    ap.add_argument("--more", help="folder of stored probe rows: add two more repeats and two confidence baselines")
    ap.add_argument("--rev", help="folder of stored probe rows: add the revision baselines (rev_item)")
    ap.add_argument("--verify", help="folder of stored probe rows: this model's verdict on their base answers")
    ap.add_argument("--mode", default="", choices=["", "core", "gate", "full"],
                    help="gate: five answers only (seed/temperature reruns); full: plus three one-call confidences")
    ap.add_argument("--latency", type=int, default=0,
                    help="single-user latency: run the gate on this many tasks per domain, one task at a time")
    a = ap.parse_args(argv)
    if a.rescore_sql:
        return rescore_sql(a.rescore_sql)

    model = make_model(a.model)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = []
    for d in a.domains:
        try:
            items = load(d, a.hi if a.hi > 0 else None, skip=a.lo)
        except Exception as e:  # noqa: BLE001 - a missing dataset must not stop the other domains
            print(f"skip {d}: {repr(e)[:200]}", file=sys.stderr)
            continue
        path = out / f"{d}.jsonl"
        with (out / "items.jsonl").open("a") as f:  # the task texts, for analyses run where the datasets are not reachable
            for it in items:
                f.write(json.dumps({"set": d, "id": str(it.id), "domain": it.domain, "prompt": it.prompt,
                                    "gold": it.gold, "meta": it.meta}, default=str) + "\n")
        done = {json.loads(l)["id"] for l in path.read_text().splitlines() if l.strip()} if path.exists() else set()
        work += [(it, load_card(it.domain), path) for it in items if it.id not in done]
        print(f"{d}: {len(done)} done, {sum(it.id not in done for it in items)} to run", file=sys.stderr)
    # interleave domains so a time limit cuts every domain evenly
    seen = collections.Counter()
    order = []
    for w in work:
        order.append((seen[w[0].domain], len(order), w))
        seen[w[0].domain] += 1
    work = [w for _, _, w in sorted(order, key=lambda t: t[:2])]

    if a.latency:
        return latency(model, work, a.latency, out)

    stored = {}
    src = a.more or a.rev or a.verify
    if src:
        for p in Path(src).glob("*.jsonl"):
            if p.name == "items.jsonl":  # the task texts, not stored answers
                continue
            for l in p.read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    stored[(r["domain"], str(r["id"]))] = r
        work = [w for w in work if (w[0].domain, str(w[0].id)) in stored]
        print(f"extend: {len(work)} stored items", file=sys.stderr)

    t0 = time.time()
    calls = ThreadPoolExecutor(a.workers)
    with ThreadPoolExecutor(max(4, a.workers // 5)) as pool:  # 5 answers per item are in flight at once
        if src:
            fn = more_item if a.more else rev_item if a.rev else verify_item
            futs = {pool.submit(fn, model, card, it, stored[(it.domain, str(it.id))], calls): (it, path)
                    for it, card, path in work}
        else:
            mode = a.mode or ("core" if a.core else "")
            futs = {pool.submit(probe_item, model, card, it, calls, not a.no_text,
                                not (a.core or mode in ("gate", "full")), mode): (it, path)
                    for it, card, path in work}
        try:
            for i, fut in enumerate(as_completed(futs, timeout=a.minutes * 60 or None), 1):
                it, path = futs[fut]
                try:
                    row = fut.result() if a.verify else finish(it, fut.result())
                except Exception:  # noqa: BLE001
                    print(f"failed {it.id}:\n{traceback.format_exc()[-600:]}", file=sys.stderr)
                    continue
                with path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                if i % 20 == 0:
                    print(f"  {i}/{len(futs)} items, {time.time() - t0:.0f}s", file=sys.stderr)
        except TimeoutError:
            print(f"time limit reached with {sum(not f.done() for f in futs)} items unfinished", file=sys.stderr)
            for f in futs:
                f.cancel()
            calls.shutdown(wait=False, cancel_futures=True)
            import os
            sys.stderr.flush()
            os._exit(0)
    calls.shutdown()


def latency(model, work, per_domain: int, out: Path) -> None:
    """Wall-clock time of the gate for a single user: one task at a time, its five answers in parallel
    (a restatement call, where the domain has one, runs before its answering call)."""
    seen = collections.Counter()
    path = out / "latency.jsonl"
    calls = ThreadPoolExecutor(8)
    for it, card, _ in work:
        if seen[it.domain] >= per_domain:
            continue
        seen[it.domain] += 1
        t0 = time.time()
        row = finish(it, probe_item(model, card, it, calls, False, False, "gate"))
        row["wall"] = round(time.time() - t0, 2)
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"latency {it.domain} {it.id}: {row['wall']}s", file=sys.stderr)
    calls.shutdown()


if __name__ == "__main__":
    main()
