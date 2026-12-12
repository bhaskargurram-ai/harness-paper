import sqlite3

from dh.baselines import hybrid, self_consistency
from dh.cards import load_card
from dh.datasets import DOMAINS, Item, _doctest_asserts
from dh.harness import Harness, Options
from dh.models import MockModel
from dh.scorers import score
from dh.summarize import holm, mcnemar_p
from dh.tools import Search


def test_all_cards_load():
    for d in DOMAINS:
        c = load_card(d)
        assert c.domain == d and c.verifier in {"tests", "sql_exec", "evidence", "self_check_code", "agreement", "none"}
        assert c.check2 in {"", "recompute", "agreement", "sql_agree"} and c.draft in {"direct", "tools"}


def test_math_answer_first_then_python_second_opinion_agrees():
    def script(system, msgs):
        last = msgs[-1]["content"]
        if last.startswith("<result>"):
            return "<answer>1024</answer>"
        if "independently" in last:
            return '<tool name="python">print(2**10)</tool>'
        return "2^10 = 1024 <answer>1024</answer>"

    m = MockModel(script)
    item = Item("t1", "math", "What is 2^10?", "1024")
    res = Harness(m, load_card("math")).run(item)
    assert res.answer == "1024" and res.verified is True and res.attempts == 1
    assert any(s.get("step") == "tool" and "1024" in s["result"] for s in res.trace)
    assert not m.calls[0][1][-1]["content"].startswith("<result>")  # the first answer used no tool
    assert score(item, res.answer)["score"] == 1.0


def test_math_disagreement_triggers_one_repair():
    def script(system, msgs):
        last = msgs[-1]["content"]
        if "Check result" in last:
            return "<answer>1024</answer>"
        if "independently" in last:
            return "<answer>1024</answer>"
        return "<answer>1000</answer>"

    res = Harness(MockModel(script), load_card("math")).run(Item("t2", "math", "What is 2^10?", "1024"))
    assert res.answer == "1024" and res.attempts == 2 and res.verified is True


def test_agreement_adopts_two_of_three():
    replies = iter(["<answer>A</answer>", "<answer>B</answer>", "<answer>B</answer>"])
    res = Harness(MockModel(lambda s, m: next(replies)), load_card("medicine")).run(
        Item("m1", "medicine", "Pick one. A) x B) y C) z D) w", "B"))
    assert res.answer == "B" and res.verified is True


def test_first_design_still_runs_as_plan_act():
    def script(system, msgs):
        last = msgs[-1]["content"]
        if "Before solving" in last:
            return "1. compute with python"
        if last.startswith("<result>"):
            return "<answer>1024</answer>"
        return '<tool name="python">print(2**10)</tool>'

    res = Harness(MockModel(script), load_card("math"), Options(strategy="plan_act")).run(
        Item("t3", "math", "What is 2^10?", "1024"))
    assert res.answer == "1024" and any(s.get("step") == "plan" for s in res.trace)


def test_code_retries_until_visible_tests_pass():
    bad = "<answer>def add(a, b):\n    return a - b</answer>"
    good = "<answer>def add(a, b):\n    return a + b</answer>"

    def script(system, msgs):
        return good if "Check result" in msgs[-1]["content"] else bad

    item = Item("c1", "code", "Write add(a, b).", "", ctx={"tests": "assert add(2, 3) == 5"},
                meta={"hidden_test": "def check(f):\n    assert f(1, 1) == 2\n", "entry_point": "add"})
    res = Harness(MockModel(script), load_card("code"), Options(use_planner=False)).run(item)
    assert res.verified is True and res.attempts == 2
    assert score(item, res.answer)["score"] == 1.0


def test_no_verifier_ablation_stops_after_first_attempt():
    item = Item("c2", "code", "Write add.", "", ctx={"tests": "assert add(2, 3) == 5"})
    res = Harness(MockModel(["<answer>def add(a,b): return a-b</answer>"]), load_card("code"),
                  Options(use_planner=False, use_verifier=False)).run(item)
    assert res.attempts == 1 and res.verified is None


def test_sql_verifier_and_execution_accuracy(tmp_path):
    db = tmp_path / "t.sqlite"
    con = sqlite3.connect(db)
    con.execute("create table p(name text, age int)")
    con.executemany("insert into p values (?, ?)", [("a", 30), ("b", 40)])
    con.commit()
    con.close()
    item = Item("s1", "sql", "Who is over 35?", "SELECT name FROM p WHERE age > 35", ctx={"db_path": str(db)})

    def script(system, msgs):
        if "Check result" in msgs[-1]["content"]:
            return "<answer>SELECT name FROM p WHERE age > 35</answer>"
        return "<answer>SELECT name FROM p WHERE age > 99</answer>"  # runs, but returns no rows

    res = Harness(MockModel(script), load_card("sql"), Options(use_planner=False)).run(item)
    assert res.attempts == 2 and res.verified is True
    assert score(item, res.answer)["score"] == 1.0


def test_hotpot_evidence_verifier_requires_search():
    search = Search(["Paris: Paris is the capital of France.", "Berlin: Berlin is in Germany."])
    item = Item("h1", "hotpot", "Question: capital of France?", "Paris", ctx={"search": search})
    replies = iter(['<tool name="search">capital of France</tool>', "<answer>Paris</answer>"])
    res = Harness(MockModel(lambda s, m: next(replies)), load_card("hotpot"), Options(use_planner=False)).run(item)
    assert res.answer == "Paris" and res.verified is True
    assert score(item, "the Paris") == {"score": 1.0, "f1": 1.0}


def test_scorers():
    assert score(Item("m", "math", "", "\\frac{1}{2}"), "\\dfrac{1}{2}")["score"] == 1.0
    assert score(Item("f", "finance", "", "0.25"), "25%")["score"] == 1.0
    assert score(Item("f", "finance", "", "94.0"), "93.0")["score"] == 0.0
    assert score(Item("q", "medicine", "", "C"), "C")["score"] == 1.0
    g = "Here is the proposed time: Monday, 14:30 - 15:30 "
    assert score(Item("p", "planning", "", g), "Monday, 14:30 - 15:30")["score"] == 1.0
    assert score(Item("p", "planning", "", g), "Monday, 9:00 - 10:00")["score"] == 0.0


def test_self_consistency_majority():
    res = self_consistency(MockModel(["<answer>B</answer>", "<answer>C</answer>", "<answer>C</answer>"]),
                           load_card("medicine"), Item("q", "medicine", "Q?", "C"), k=3)
    assert res.answer == "C" and res.usage.calls == 3


def test_hybrid_escalates_only_on_failed_check():
    item = Item("c3", "code", "Write add.", "", ctx={"tests": "assert add(2, 3) == 5"})
    cheap = MockModel(["1. plan"] + ["<answer>def add(a,b): return a-b</answer>"] * 10)
    strong = MockModel(["1. plan", "<answer>def add(a,b): return a+b</answer>"])
    res = hybrid(cheap, strong, load_card("code"), item)
    assert res.verified is True and any(s.get("escalated") for s in res.trace)
    ok_cheap = MockModel(["1. plan", "<answer>def add(a,b): return a+b</answer>"])
    res2 = hybrid(ok_cheap, strong, load_card("code"), item)
    assert not any(s.get("escalated") for s in res2.trace)


def test_doctest_extraction():
    p = 'def f(x):\n    """\n    >>> f(2)\n    4\n    """\n'
    assert _doctest_asserts(p, "f") == "assert f(2) == 4"


def test_stats():
    a = {i: 1.0 for i in range(20)}
    b = {i: (1.0 if i < 5 else 0.0) for i in range(20)}
    assert mcnemar_p(a, b) < 0.001 and mcnemar_p(a, a) == 1.0
    adj = holm({"x": 0.01, "y": 0.04})
    assert adj["x"] == 0.02 and adj["y"] == 0.04


def test_mbpp_entry_handles_wrapped_calls():
    from dh.datasets import _mbpp_entry

    r = {"code": "import math\ndef helper(x):\n    return x\ndef area(r):\n    return math.pi*r*r\n",
         "test_list": ["assert math.isclose(area(1), 3.14159, rel_tol=0.001)"]}
    assert _mbpp_entry(r) == "area"
    r2 = {"code": "def similar_elements(a, b):\n    return set(a) & set(b)\n",
          "test_list": ["assert set(similar_elements((3, 4), (4, 5))) == set((4,))"]}
    assert _mbpp_entry(r2) == "similar_elements"
    assert _mbpp_entry({"code": "", "test_list": ["assert sorted(func1([2, 1])) == [1, 2]"]}) == "func1"


def test_native_tool_turn_is_not_taken_as_answer():
    """A native tool call runs first; the answer comes from the turn after the result."""
    from dh.datasets import Item
    script = [("python", "print(6*7)"), "<answer>42</answer>"]
    m = MockModel(script, native_tools=True)
    res = Harness(m, load_card("finance"), Options(use_planner=False, use_verifier=False,
                                                   strategy="plan_act")).run(
        Item("x", "finance", "What is 6*7?", "42", {}, {}))
    assert res.answer == "42"
    tool = [t for t in res.trace if t["step"] == "tool"]
    assert tool and tool[0]["result"].strip() == "42"
    # the tool result is sent back as a tool message, with the provider-native turn kept
    last = m.calls[-1][1]
    assert last[-1]["role"] == "tool" and last[-2]["raw"] is not None


def test_missing_answer_tag_gets_one_nudge():
    from dh.datasets import Item
    m = MockModel(["I think it is 42.", "<answer>42</answer>"], native_tools=True)
    res = Harness(m, load_card("finance"), Options(use_planner=False, use_verifier=False)).run(
        Item("x", "finance", "What is 6*7?", "42", {}, {}))
    assert res.answer == "42" and len(m.calls) == 2


def test_fraction_answer_scores():
    from dh.datasets import Item
    from dh.scorers import score
    assert score(Item("x", "finance", "", "0.10841", {}, {}), "12500/1153")["score"] == 1.0


def test_doctest_asserts_skip_invalid_lines():
    from dh.datasets import _doctest_asserts
    p = 'def f(x):\n    """\n    >>> f(1)\n    2\n    >>> f(2) == 3\n    """\n'
    assert _doctest_asserts(p, "f") == "assert f(1) == 2"
