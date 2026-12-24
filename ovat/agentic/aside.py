# ovat/agentic/aside.py
"""`/btw`: a side question about the conversation that leaves no trace in it.

One model call, no tools, with what was said so far as plain text. Text and
not the message list, because the agent may be in the middle of a turn, with a
tool call that has no result yet, and a server refuses such a list.
"""
from __future__ import annotations

# About 6,000 tokens. The newest part is kept: a side question is about what
# just happened, and a local model's window is small.
MAX_CHARS = 24_000

SYSTEM = (
    "You answer quick side questions about a conversation between a person "
    "and an assistant. You get the conversation so far, which may still be "
    "going on. Answer the side question itself, briefly. You have no tools "
    "and cannot act. If the conversation does not say, tell the person so, "
    "and then answer from what you know.")


def transcript(said: list[tuple[str, str]]) -> str:
    """(who, text) pairs as text, the newest MAX_CHARS of it."""
    text = "\n\n".join(f"{who}: {what.strip()}" for who, what in said
                       if what.strip())
    if len(text) <= MAX_CHARS:
        return text
    return "[earlier part left out]\n" + text[-MAX_CHARS:]


def messages(said: list[tuple[str, str]], thread: list[tuple[str, str]],
             question: str) -> list[dict]:
    """The call: the conversation, the side questions so far, and this one."""
    talk = transcript(said) or "(nothing has been said yet)"
    out = [{"role": "system", "content": SYSTEM}]
    asked = [*thread, (question, "")]
    for n, (q, a) in enumerate(asked):
        out.append({"role": "user", "content": (
            f"<conversation>\n{talk}\n</conversation>\n\n{q}"
            if n == 0 else q)})
        if n < len(asked) - 1:
            out.append({"role": "assistant", "content": a})
    return out
