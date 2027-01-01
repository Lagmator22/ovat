#!/usr/bin/env python3
"""Recompute every number the docs quote from this folder. Standard library only.

    python evals/ovms-2026-10/analyse.py
"""
import json
import re
from collections import defaultdict
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINES = ("native", "react", "llamaindex", "openai-agents")
QUESTIONS = {q["id"]: q for q in json.loads((HERE / "questions.json").read_text(encoding="utf-8"))}
ROWS = [json.loads(line) for line in (HERE / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
OLD, NEW = "2026.2.1", "2026.4.1"


def is_right(row: dict, strict: bool = True) -> bool:
    """Right means: every group of required words has at least one hit.

    Reasoning text counts too, because the engines return it in the answer."""
    if "correct" in row:                       # the two withheld questions
        return row["correct"]
    question = QUESTIONS[row["question"]]
    groups = (strict and question.get("must_contain_strict")) or question["must_contain"]
    text = re.sub(r"\s+", " ", row["answer"].replace("**", "")).lower()
    return all(any(word in text for word in group) for group in groups)


def cells(run: str, attempt: int = 1, strict: bool = True) -> dict:
    """{(question, engine): right or wrong} for one run."""
    return {(r["question"], r["engine"]): is_right(r, strict)
            for r in ROWS if r["run"] == run and r["attempt"] == attempt}


def sign_test(up: int, down: int) -> float:
    """Exact two-sided sign test. On paired right/wrong cells this is McNemar's."""
    n, k = up + down, min(up, down)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(before: dict, after: dict) -> dict:
    """Flips per answer, and per question (four engines are not independent)."""
    up = sum(after[c] and not before[c] for c in before)
    down = sum(before[c] and not after[c] for c in before)
    change = defaultdict(int)
    for (question, engine), right in before.items():
        change[question] += after[question, engine] - right
    better = sum(v > 0 for v in change.values())
    worse = sum(v < 0 for v in change.values())
    return {"up": up, "down": down, "p": sign_test(up, down),
            "questions_better": better, "questions_worse": worse,
            "p_questions": sign_test(better, worse)}


def fisher(a: int, b: int, n: int) -> float:
    """Exact two-sided Fisher test for a/n against b/n."""
    total = comb(2 * n, a + b)
    chance = [comb(n, i) * comb(n, a + b - i) / total
              for i in range(max(0, a + b - n), min(n, a + b) + 1)]
    seen = comb(n, a) * comb(n, b) / total
    return sum(c for c in chance if c <= seen * (1 + 1e-9))


def identical_pairs(run: str) -> dict:
    """{(question, engine): did both attempts give the same text}"""
    ids = defaultdict(set)
    for r in ROWS:
        if r["run"] == run:
            ids[r["question"], r["engine"]].add(r["answer_id"])
    return {cell: len(found) == 1 for cell, found in ids.items()}


def distinct_answers(*runs: str) -> dict:
    """{engine: how many different answers the repeated question got}"""
    return {e: len({r["answer"] for r in ROWS if r["run"] in runs and r["engine"] == e}) for e in ENGINES}


def passes(run: str) -> dict:
    return {e: sum(bool(r["ok"]) for r in ROWS if r["run"] == run and r["engine"] == e) for e in ENGINES}


def main() -> None:
    print("Right answers out of 60 (15 questions, 4 engines)")
    for run in (OLD, NEW, NEW + "+parser-auto", NEW + "+guided", NEW + "+thinking-off", NEW + "+path-fix"):
        scores = [f"{sum(cells(run).values())}"]
        if run != NEW + "+path-fix":           # that run had one attempt
            scores += [f"second attempt {sum(cells(run, 2).values())}",
                       f"without the strict rules {sum(cells(run, strict=False).values())}"]
        print(f"  {run:24} {', '.join(scores)}")
    print("\nAgainst OVMS 2026.4.1 with no option changed")
    for run in (OLD, NEW + "+parser-auto", NEW + "+guided", NEW + "+thinking-off"):
        c = compare(cells(OLD), cells(NEW)) if run == OLD else compare(cells(NEW), cells(run))
        label = f"{OLD} -> {NEW}" if run == OLD else run
        print(f"  {label:24} answers +{c['up']} -{c['down']} (p = {c['p']:.4f}); "
              f"questions +{c['questions_better']} -{c['questions_worse']} (p = {c['p_questions']:.4f})")
    print(f"\nMisses left on {NEW}:", sorted(c for c, right in cells(NEW).items() if not right))
    print("Misses after the path fix:", sorted(c for c, right in cells(NEW + "+path-fix").items() if not right))
    print("\nSame question asked twice, identical answers out of 60")
    for run in (OLD, NEW):
        same = identical_pairs(run)
        print(f"  {run}: {sum(same.values())}; differing:", sorted({q for (q, _), s in same.items() if not s}))
    print("\nOne question repeated: different answers per engine")
    print(f"  {OLD}, temperature 0, 5 runs:", distinct_answers("repeat-2026.2.1-t0"))
    print(f"  {NEW}, temperature 0, 10 runs:", distinct_answers("repeat-2026.4.1-first", "repeat-2026.4.1-second"))
    first, second = passes("repeat-2026.2.1-seed42-first"), passes("repeat-2026.2.1-seed42-second")
    print(f"\nRuns that worked, {OLD}, temperature 1.0 and seed 42, the same setup twice")
    for e in ENGINES:
        print(f"  {e:14} {first[e]}/5 then {second[e]}/5 (Fisher p = {fisher(first[e], second[e], 5):.3f})")


if __name__ == "__main__":
    main()
