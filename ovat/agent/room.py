# ovat/agent/room.py
"""Room for a long task: what happens before the context is full.

A task on a real project reads many files and runs many commands, and each
request carries all of it again. Past the model's window the request is refused
and the task is lost; long before that, a local machine gets slow and runs out
of memory. So the native loop looks before every model call:

1. Old tool output goes first: the file read twenty steps ago can be read
   again. This costs nothing.
2. If that is not enough, the model writes a summary of the older part. The
   system prompt, the request itself, word for word, and the newest steps stay
   as they are, so the work goes on where it was.
"""
from ovat.agent.compaction import (ACKNOWLEDGEMENT, ENVELOPE_START, envelope,
                                   summary_messages, summary_of)

# When nobody said how big the window is, and the most that is used of one that
# was only read from the model's files: 60,000 tokens took 22 GB and minutes on
# a 32 GB AI PC. `model.context_window` in the workflow is a person's word, and
# is used in full: that is the setting for a big model on a big server.
UNKNOWN_WINDOW = 64_000
READ_WINDOW_MOST = 80_000
FULL = 0.75                         # of the window; the reply needs room too
KEEP_RESULTS = 6                    # the newest tool results stay whole
SHORT = 400                         # characters; shorter ones are not worth it
_CHARS_PER_TOKEN = 3.5

# How servers say that a request was too long.
_TOO_LONG = ("exceeds the maximum allowed length", "maximum context length",
             "context_length_exceeded", "context length", "prompt is too long",
             "longer than this server allows", "too many tokens")


def context_window(config) -> tuple[int, bool]:
    """(tokens the model can take, 0 when unknown; whether a person said so)."""
    from ovat.core.model_scout import read_context_window
    m = config.model
    if m.context_window:
        return int(m.context_window), True
    if (m.device or "").upper() == "NPU":
        return int(m.ovms_max_prompt_len or 4096), True
    roots = ([m.model_repository_path] if m.model_repository_path else []) + (
        list(getattr(config, "model_search_paths", None) or []))
    # The active model name first, so a /model switch counts before the
    # original source_model.
    for name in filter(None, (m.name, m.source_model)):
        window = read_context_window(name, roots)
        if window:
            return window, False
    return 0, False


def limit(window: int, said: bool) -> int:
    """The tokens at which room is made."""
    if not window:
        window = UNKNOWN_WINDOW
    elif not said:
        window = min(window, READ_WINDOW_MOST)
    return int(window * FULL)


def tokens(messages: list[dict]) -> int:
    """About how many tokens these are."""
    chars = 0
    for message in messages:
        chars += len(message.get("content") or "") + 12
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            chars += len(str(function.get("arguments") or "")) + 40
    return int(chars / _CHARS_PER_TOKEN)


def too_long(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(sign.lower() in text for sign in _TOO_LONG)


def without_old_results(messages: list[dict],
                        keep: int = KEEP_RESULTS) -> list[dict]:
    """The messages with only the start of older tool results. Every result
    keeps its place: a call without one is refused by the server."""
    results = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    out = list(messages)
    for i in results[:-keep] if keep else results:
        text = out[i].get("content") or ""
        if len(text) > SHORT:
            out[i] = {**out[i], "content": (
                f"{text[:SHORT // 2]}\n[{len(text) - SHORT // 2} more characters "
                f"were left out to save room. Use the tool again if you need "
                f"them.]")}
    return out


def _newest_steps(messages: list[dict], start: int, room: int) -> int:
    """Where the steps begin that stay: each is an assistant message with its
    tool results, never cut in two. Always at least the last one."""
    cut = len(messages)
    for i in range(len(messages) - 1, start, -1):
        if messages[i].get("role") != "assistant":
            continue
        if cut < len(messages) and tokens(messages[i:]) > room:
            break
        cut = i
    return cut


def summarized(messages: list[dict], question: dict | None, room: int,
               ask) -> list[dict]:
    """The memory with its older part as a summary. `ask(messages)` is one
    model call without tools. Raises when the summary fails; nothing has
    changed then."""
    head = messages[:1] if messages and messages[0].get("role") == "system" else []
    at = next((i for i, m in enumerate(messages) if m is question), None)
    if at is None:                          # not in a run: the last question
        at = next((i for i in range(len(messages) - 1, -1, -1)
                   if messages[i].get("role") == "user"), len(head))
    cut = _newest_steps(messages, at, room // 4)
    old = messages[len(head):cut]
    if len(old) <= 1:
        return messages                     # the question alone: nothing to do
    request = summary_messages(old, (
        "The work is in the middle. Say what was found out, what was changed in "
        "which file, what is still to do, and the very next step."))
    # The transcript has to fit as well; the newest part of it matters most.
    most = int(room * _CHARS_PER_TOKEN)
    body = request[-1]["content"]
    if len(body) > most:
        request[-1] = {**request[-1], "content": (
            body[:3000] + "\n[... the oldest part is left out ...]\n"
            + body[-(most - 3000):])}
    summary = summary_of(ask(request))
    earlier = [m for m in messages[len(head):at]
               if not (m.get("content") or "").startswith(ENVELOPE_START)]
    return [*head, {"role": "user", "content": envelope(earlier, summary)},
            {"role": "assistant", "content": ACKNOWLEDGEMENT},
            messages[at], *messages[max(cut, at + 1):]]
