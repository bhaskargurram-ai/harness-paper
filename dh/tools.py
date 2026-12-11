"""Tools the executor can call. Each returns a short text result.

Models call these through their provider's native tool calling (see models.TOOL_SPECS).
The <tool name="python">...</tool> text protocol below is only a fallback for servers
without tool-call parsing (model spec ending in #text).
"""
from __future__ import annotations

import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time

MAX_OUT = 2000
TOOL_RE = re.compile(r'<tool name="(\w+)">(.*?)</tool>', re.S)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)


def _clip(s: str) -> str:
    return s if len(s) <= MAX_OUT else s[:MAX_OUT] + "\n...[truncated]"


def run_python(code: str, timeout: int = 15) -> str:
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "snippet.py")
        with open(path, "w") as f:
            f.write(code)
        try:
            p = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True,
                               timeout=timeout, cwd=d)
        except subprocess.TimeoutExpired:
            return f"Error: timed out after {timeout}s"
        out = p.stdout + (("\nStderr:\n" + p.stderr[-800:]) if p.returncode else "")
        return _clip(out.strip() or "(no output; use print)")


def run_sql(query: str, db_path: str, max_rows: int = 20, timeout: float = 30.0) -> tuple[bool, str, list]:
    """Returns (ok, text, rows). Read-only connection."""
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=timeout)
        deadline = time.time() + timeout  # stop runaway queries (for example an accidental cross join)
        con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 100_000)
        try:
            rows = con.execute(query).fetchmany(200_000)
        finally:
            con.close()
    except Exception as e:  # noqa: BLE001 - report any SQL failure to the model
        if "interrupted" in str(e):
            return False, f"SQL error: the query ran longer than {timeout:.0f}s and was stopped. Simplify it.", []
        return False, f"SQL error: {e}", []
    head = rows[:max_rows]
    text = f"{len(rows)} row(s)" + ("" if not head else ":\n" + "\n".join(map(str, head)))
    return True, _clip(text), rows


def run_tests(code: str, tests: str, timeout: int = 20) -> tuple[bool, str]:
    out = run_python(code + "\n\n" + tests + "\nprint('ALL_VISIBLE_TESTS_PASSED')", timeout)
    return "ALL_VISIBLE_TESTS_PASSED" in out, out


class Search:
    """BM25 over a list of passages (built once per domain)."""

    def __init__(self, passages: list[str]):
        import bm25s

        self.passages = passages
        self.retriever = bm25s.BM25()
        self.retriever.index(bm25s.tokenize(passages, stopwords="en", show_progress=False),
                             show_progress=False)

    def __call__(self, query: str, k: int = 5) -> str:
        import bm25s

        docs, _ = self.retriever.retrieve(bm25s.tokenize([query], stopwords="en", show_progress=False),
                                          k=min(k, len(self.passages)), show_progress=False)
        return _clip("\n\n".join(f"[{i + 1}] {self.passages[j]}" for i, j in enumerate(docs[0])))


def call_tool(name: str, arg: str, ctx: dict) -> str:
    """ctx carries per-item resources: db_path, search, tests."""
    arg = arg.strip()
    if name == "python":
        return run_python(arg)
    if name == "sql" and ctx.get("db_path"):
        return run_sql(arg, ctx["db_path"])[1]
    if name == "search" and ctx.get("search"):
        out = ctx["search"](arg)
        ctx.setdefault("evidence", []).append(out)
        return out
    if name == "run_tests" and ctx.get("tests"):
        return run_tests(arg, ctx["tests"])[1]
    return f"Error: tool {name!r} is not available here."


TOOL_DOCS = {
    "python": '<tool name="python">print(2**10)</tool> runs Python 3 and returns stdout. Always print results.',
    "search": '<tool name="search">your query</tool> returns the top 5 passages from the document collection.',
    "sql": '<tool name="sql">SELECT ...</tool> runs a read-only SQLite query on the task database and returns rows.',
    "run_tests": '<tool name="run_tests">full function code</tool> runs your code against the examples given in the task.',
}
