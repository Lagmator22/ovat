"""The published evaluation data still gives the numbers the docs quote.

docs/GSOC_2026.md, docs/DECISIONS.md (D26) and evals/ovms-2026-10/README.md
quote scores and p-values. They are all computed from answers.jsonl, so a
change to the data, the grading or the statistics has to show up here.
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EVALS = ROOT / "evals" / "ovms-2026-10"
spec = importlib.util.spec_from_file_location("ovms_evals", EVALS / "analyse.py")
evals = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evals)


@pytest.mark.parametrize("run, first, second, loose", [
    ("2026.2.1", 42, 42, 47),
    ("2026.4.1", 56, 56, 60),
    ("2026.4.1+parser-auto", 54, 55, 58),
    ("2026.4.1+guided", 55, 55, 59),
    ("2026.4.1+thinking-off", 54, 54, 59),
])
def test_scores(run, first, second, loose):
    assert len(evals.cells(run)) == len(evals.cells(run, 2)) == 60
    assert sum(evals.cells(run).values()) == first
    assert sum(evals.cells(run, 2).values()) == second
    assert sum(evals.cells(run, strict=False).values()) == loose


def test_the_newer_server_wins_per_answer_and_per_question():
    c = evals.compare(evals.cells("2026.2.1"), evals.cells("2026.4.1"))
    assert (c["up"], c["down"], c["questions_better"], c["questions_worse"]) == (14, 0, 9, 0)
    assert c["p"] == pytest.approx(0.0001, abs=5e-5)
    assert c["p_questions"] == pytest.approx(0.004, abs=5e-4)
    second = evals.compare(evals.cells("2026.2.1", 2), evals.cells("2026.4.1", 2))
    assert (second["questions_better"], second["questions_worse"]) == (8, 0)
    assert second["p_questions"] == pytest.approx(0.008, abs=5e-4)


@pytest.mark.parametrize("option", ["parser-auto", "guided", "thinking-off"])
def test_no_option_fixed_an_answer(option):
    c = evals.compare(evals.cells("2026.4.1"), evals.cells(f"2026.4.1+{option}"))
    assert c["up"] == 0 and c["p"] >= 0.5


def test_what_was_still_wrong():
    wrong = [c for c, right in evals.cells("2026.4.1").items() if not right]
    assert sorted(wrong) == [("A3", e) for e in sorted(evals.ENGINES)]
    after = evals.cells("2026.4.1+path-fix")
    assert sum(after.values()) == 59
    assert [c for c, right in after.items() if not right] == [("V3", "llamaindex")]


def test_how_often_answers_repeat():
    old, new = evals.identical_pairs("2026.2.1"), evals.identical_pairs("2026.4.1")
    assert (sum(old.values()), sum(new.values())) == (24, 47)
    differ = [question for (question, _), same in new.items() if not same]
    assert len(differ) == 13 and sum(q.startswith("V") for q in differ) == 12
    assert max(evals.distinct_answers("repeat-2026.2.1-t0").values()) == 5
    ten = evals.distinct_answers("repeat-2026.4.1-first", "repeat-2026.4.1-second")
    assert set(ten.values()) == {1}


def test_the_same_seed_gave_opposite_results():
    first = evals.passes("repeat-2026.2.1-seed42-first")["react"]
    second = evals.passes("repeat-2026.2.1-seed42-second")["react"]
    assert (first, second) == (5, 0)
    assert evals.fisher(first, second, 5) == pytest.approx(0.008, abs=5e-4)


def test_the_private_questions_stay_withheld():
    for q in json.loads((EVALS / "questions.json").read_text(encoding="utf-8")):
        if q["id"] in ("D3", "N2"):
            assert q["question"].startswith("(withheld") and q["must_contain"] is None
    assert not [r for r in evals.ROWS if r["question"] in ("D3", "N2") and "answer" in r]
