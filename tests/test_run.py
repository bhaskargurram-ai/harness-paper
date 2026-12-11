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
