import json

from dh import run as runmod
from dh.datasets import Item
from dh.models import MockModel


def test_runner_scores_math_in_main_thread(tmp_path, monkeypatch):
    items = [Item(f"m{i}", "math", "What is 1/2 + 1/2?", "1") for i in range(4)]
    monkeypatch.setattr(runmod, "load", lambda d, n: items)
    monkeypatch.setattr(runmod, "make_model", lambda spec: MockModel(["<answer>1</answer>"]))
    runmod.main(["--domain", "math", "--model", "mock:x", "--condition", "plain", "--out", str(tmp_path),
                 "--workers", "4"])
    rows = [json.loads(l) for l in next(tmp_path.glob("math/*.jsonl")).read_text().splitlines()]
    assert len(rows) == 4 and all(r["score"] == 1.0 and "score_error" not in r for r in rows)


def test_patient_retries_transient_then_succeeds(monkeypatch):
    from dh import models

    monkeypatch.setattr(models.time, "sleep", lambda s: None)

    class Boom(Exception):
        status_code = 500

    calls = iter([Boom(), Boom(), "ok"])

    def call():
        x = next(calls)
        if isinstance(x, Exception):
            raise x
        return x

    assert models._patient(call, (Boom,)) == "ok"


def test_probe_transforms_map_answers_back():
    from dh import probe

    v, back = probe._mcq_variant("Q?\n\nA. a\nB. b\nC. c\nD. d", [3, 2, 1, 0])
    assert v.endswith("A. d\nB. c\nC. b\nD. a") and back("B") == "C"
    v, back = probe._planning_time("busy 9:00 to 9:30")
    assert v == "busy 10:00 to 10:30" and back("Monday, 11:00 - 12:00") == "Monday, 10:00 - 11:00"
    v, back = probe._planning_order("x\nAnn busy on Monday;\nBob busy on Monday;\n\nFind")
    assert v == "x\nBob busy on Tuesday;\nAnn busy on Tuesday;\n\nFind" and back("Tuesday, 9:00 - 9:30").startswith("Monday")


def test_probe_report_signals():
    from dh.probe_report import agree, auroc, vote

    row = {"cluster": {"base": 0, "sc1": 0, "mr1": 1, "mr2": 1, "alt": -1},
           "correct": {"base": 0.0, "sc1": 0.0, "mr1": 1.0, "mr2": 1.0, "alt": 0.0}}
    assert agree(row, "sc1") == 1.0 and agree(row, "mr1") == 0.0 and agree(row, "alt") == 0.0
    assert vote(row, ["base", "mr1", "mr2"]) == 1.0 and vote(row, ["base", "sc1", "mr1"]) == 0.0
    assert auroc([1, 1, 0], [1, 1, 0]) == 1.0 and auroc([1, 0], [1, 1]) is None


def test_cascade_keeps_agreed_answers_and_escalates_the_rest():
    from dh.cascade import GATES, evaluate

    agreed = {"cluster": {k: 0 for k in ("base", "sc1", "sc2", "mr1", "mr2")}, "correct": {"base": 1.0}}
    split = {"cluster": {"base": 0, "sc1": 1, "sc2": 0, "mr1": 1, "mr2": 0}, "correct": {"base": 0.0}}
    e = evaluate([(agreed, {"score": 0.0}), (split, {"score": 1.0})], GATES["all 5 agree"])
    assert e["accuracy"] == 1.0 and e["escalated"] == 0.5 and e["kept_accuracy"] == 1.0
    assert e["small_alone"] == 0.5 and e["strong_alone"] == 0.5


def test_sql_answers_in_code_fences_are_read_whole():
    from dh.probe import read_answer, unfence
    for lang in ("sql", "sqlite", "SQL", ""):
        assert read_answer(f"Reasoning.\n```{lang}\nSELECT 1;\n```", "sql") == "SELECT 1;"
        assert unfence(f"```{lang}\nSELECT 1;\n```") == "SELECT 1;"
