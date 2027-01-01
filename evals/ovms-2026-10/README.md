# OVMS 2026.2.1 against 2026.4.1, October 2026

The questions, the answers and the grading behind the numbers in
[the GSoC story](../../docs/GSOC_2026.md) and
[DECISIONS.md, D26](../../docs/DECISIONS.md). One script recomputes all of them,
with nothing to install:

```bash
python evals/ovms-2026-10/analyse.py
```

| File | What is in it |
| --- | --- |
| `questions.json` | 15 questions that each need a tool, and the words a right answer must contain |
| `answers.jsonl` | 760 answers, one per line: run, question, engine, attempt, text, time, tokens |
| `analyse.py` | grades the answers and prints scores, flips and p-values |

## The runs

Each question went through all four engines, twice, except in the last run,
where it went once.

| `run` | What changed |
| --- | --- |
| `2026.2.1` | the older OVMS, default settings |
| `2026.4.1` | the newer OVMS, default settings |
| `2026.4.1+parser-auto` | `tool_parser: auto` |
| `2026.4.1+guided` | `ovms_tool_guided_generation: true` |
| `2026.4.1+thinking-off` | `enable_thinking: false` |
| `2026.4.1+path-fix` | default settings, after OVAT learned to find a file whose leading folder the model dropped |
| `repeat-...` | one question, five times per engine, to see if answers repeat. `t0` is temperature 0. The two `seed42` runs are the same setup twice: temperature 1.0, top_p 0.95, top_k 20, presence_penalty 1.5, seed 42 |

Machine: one Lunar Lake AI PC (Arc 140V GPU, NPU), Windows 11. Models:
Qwen3.5-4B-int4-ov on the GPU, and Qwen3-8B-int4-cw-ov on the NPU for the two
`npu` questions. Temperature 0 unless the table says otherwise.

## How an answer is graded

It is right when it contains at least one word from every group in
`must_contain`. Four questions have a stricter list, `must_contain_strict`,
because their key words also appear in the question or a file name. The scores in
the docs use the strict lists and the first attempt; the script prints the
others too.

## What to keep in mind

- This is a small test: one machine, 15 questions, one model family.
- Four engines answering the same question are not four independent samples. Use
  the per-question numbers.
- Keyword grading can pass an answer that is right for the wrong reason, and
  reasoning text in an answer counts.
- Two questions asked about private local notes. Their text and answers are left
  out, and only whether each answer was right is kept (`correct`).
