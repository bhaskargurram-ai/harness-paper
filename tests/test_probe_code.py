"""Offline checks of the code-generation domain added in review (R6b): transformations, inverse maps and the
differential-execution equivalence test. No model calls."""
from dh import probe
from dh.datasets import Item

HE = Item("HumanEval/0", "code",
          "Complete this Python function. Return the whole function.\n\nfrom typing import List\n\n"
          "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
          '    """ Check if any two numbers are closer than threshold.\n'
          "    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)\n    False\n"
          "    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)\n    True\n"
          '    """\n', "",
          ctx={"tests": "assert has_close_elements([1.0, 2.0, 3.0], 0.5) == False\n"
                        "assert has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3) == True"},
          meta={"entry_point": "has_close_elements",
                "hidden_test": "def check(c):\n    assert c([1.0, 2.0], 0.5) == False\n    assert c([1.0, 1.1], 0.3)\n"})
MB = Item("Mbpp/2", "code", "Write a function to find shared elements.\nYour code should pass these tests:\n"
          "assert set(similar_elements((3, 4), (5, 4))) == set((4,))\n"
          "assert set(similar_elements((1, 2), (2, 3))) == set((2,))", "",
          ctx={"tests": "assert set(similar_elements((3, 4), (5, 4))) == set((4,))\n"
                        "assert set(similar_elements((1, 2), (2, 3))) == set((2,))"},
          meta={"entry_point": "similar_elements"})
GOOD = ("def has_close_elements(numbers, threshold):\n"
        "    return any(abs(a - b) < threshold for i, a in enumerate(numbers) for b in numbers[i + 1:])")
GOOD2 = ("from itertools import combinations\ndef has_close_elements(n, t):\n"
         "    return any(abs(a - b) < t for a, b in combinations(n, 2))")
BAD = "def has_close_elements(numbers, threshold):\n    return False"


def test_rename_and_inverse():
    p, back = probe._code_rename(HE)
    assert "has_close_elements" not in p and "def target_function(arg0" in p
    assert back("def target_function(x):\n    pass").startswith("def has_close_elements(")
    p, _ = probe._code_rename(MB)
    assert "similar_elements" not in p and p.count("target_function") == 2


def test_examples_reversed():
    p, back = probe._code_examples_reversed(HE)
    assert p.index("2.8") < p.index("[1.0, 2.0, 3.0]") and back("x") == "x"
    p, _ = probe._code_examples_reversed(MB)
    assert p.index("(1, 2)") < p.index("(3, 4)")


def test_differential_execution_keys():
    calls = probe._code_calls(HE) + ["([], 1.0)"]
    assert len(calls) == 3
    k_good, k_good2, k_bad = (probe._code_key(HE, x, calls) for x in (GOOD, GOOD2, BAD))
    assert k_good == k_good2 != k_bad
    assert probe._code_key(HE, "def has_close_elements(:", calls) == ""  # does not load: agrees with nothing
    assert probe._code_key(HE, "", calls) == ""


def test_finish_clusters_on_behaviour_and_scores_on_hidden_tests():
    calls = probe._code_calls(HE)
    row = {"id": HE.id, "domain": "code", "answers": {"base": GOOD, "sc1": GOOD2, "sc2": BAD, "mr1": ""},
           "keys": {k: probe._code_key(HE, v, calls) for k, v in {"base": GOOD, "sc1": GOOD2, "sc2": BAD, "mr1": ""}.items()}}
    probe.finish(HE, row)
    assert row["correct"] == {"base": 1.0, "sc1": 1.0, "sc2": 0.0, "mr1": 0.0}
    assert row["cluster"]["base"] == row["cluster"]["sc1"] != row["cluster"]["sc2"] and row["cluster"]["mr1"] == -1


def test_probe_item_code_end_to_end():
    from concurrent.futures import ThreadPoolExecutor

    from dh.cards import load_card
    from dh.models import MockModel

    def script(system, messages):
        user = messages[-1]["content"]
        if "valid inputs" in system:
            return "<answer>[([5.0, 5.05], 0.1), ([1.0], 0.5)]</answer>"
        if "assert statements" in system:
            return "<answer>assert has_close_elements([1.0, 1.05], 0.1)\nassert not has_close_elements([1.0, 3.0], 0.1)</answer>"
        if "checking a proposed answer" in system:
            return "<answer>correct</answer>"
        if "Yes or No" in system:
            return "Yes"
        name = "target_function" if "target_function" in user else "has_close_elements"
        return f"<answer>{GOOD.replace('has_close_elements', name)}</answer>"

    with ThreadPoolExecutor(8) as calls:
        row = probe.probe_item(MockModel(script), load_card("code"), HE, calls, False, False, "full")
    row = probe.finish(HE, row)
    assert set(row["answers"]) == {"base", "sc1", "sc2", "sc3", "sc4", "mr1", "mr2"}
    assert row["n_inputs"] == 4 and row["selftest"] == 1.0 and row["selfcheck"] == 1
    assert all(v == 1.0 for v in row["correct"].values()) and set(row["cluster"].values()) == {0}
