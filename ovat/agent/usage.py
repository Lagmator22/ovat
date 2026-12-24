# ovat/agent/usage.py
"""The run trace's totals for the three framework engines.

The native loop builds its own trace turn by turn (loop.py). The framework
engines own their request loops, so each adapter reads the usage its
framework kept and hands it here. One function builds the totals, so bench,
`ovat run --trace` and the telemetry source read the same shape from all
four engines with no special case for any of them.
"""
import time


def sum_known(values):
    """Sum reported values, returning ``None`` if every entry is absent.

    Keeps missing server usage distinct from zero tokens.
    """
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def context_after(calls) -> int | None:
    """How big the conversation is after a run: what the LAST model call read
    plus what it wrote. Not the sum over the calls: each one reads the whole
    conversation again. None when no call reported its prompt."""
    known = [(p, c) for p, c in calls if p is not None]
    return known[-1][0] + (known[-1][1] or 0) if known else None


def framework_trace(engine: str, calls: list | None, tool_calls: int | None,
                    failed: bool, started: float) -> dict:
    """A last_trace in the native loop's shape, from what a framework kept.

    `calls` holds one (prompt_tokens, completion_tokens) pair per model call,
    with None where that reply carried no usage, or is None when the
    framework handed back nothing at all (LangChain's step cap). `tool_calls`
    counts tools that actually ran, or is None when the framework did not say.
    """
    if calls is None:
        calls, turns = [], None
    else:
        turns = len(calls)
    return {"engine": engine, "context_tokens": context_after(calls),
            "totals": {
        "turns": turns,
        "latency_s": round(time.monotonic() - started, 3),
        "prompt_tokens": sum_known(p for p, _ in calls),
        "completion_tokens": sum_known(c for _, c in calls),
        "tool_calls": tool_calls,
        "failed": failed,
    }}
