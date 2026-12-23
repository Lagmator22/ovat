# ovat/agent/quiet.py
"""An answer for a run whose model used its tools and then said nothing.

Small models do that now and then (seen live with Gemma 4 E4B). The native
loop asks once more inside its own conversation. The framework engines own
theirs, and running the question again could run its tools again: a shell
command or a file written twice. So their tool results are kept here as they
arrive, and the model is asked for the answer in ONE call with no tools in it.
"""
import functools

from ovat.text import ANSWER_NOW, says_nothing

# Of each result, enough to answer from and not enough to overrun a context.
_RESULT_CHARS = 6000


class QuietFinish:
    def __init__(self, build_llm, system_prompt: str | None, stop=None):
        self._build_llm = build_llm          # called only when it is needed
        self._system = system_prompt
        self._stop = stop
        self._results: list[tuple[str, str]] = []
        #: (prompt, completion) tokens of the last extra call.
        self.usage: tuple = (None, None)

    def watch(self, tools: dict) -> dict:
        """`tools`, each one's results also kept for the current run."""
        def kept(name, function):
            @functools.wraps(function)
            def wrapper(*args, **kwargs):
                result = function(*args, **kwargs)
                self._results.append((name, str(result)[:_RESULT_CHARS]))
                return result
            return wrapper
        return {name: {**spec, "function": kept(name, spec["function"])}
                for name, spec in tools.items()}

    def start(self) -> None:
        self._results = []
        self.usage = (None, None)

    def answer(self, question: str) -> str | None:
        """The answer, or None: no tool ran, it was stopped, or the model
        was quiet again. Never raises: the caller has its own sentence."""
        if not self._results or (self._stop is not None
                                 and self._stop.is_set()):
            return None
        results = "\n\n".join(f"[{name}]\n{text}"
                              for name, text in self._results)
        messages = ([{"role": "system", "content": self._system}]
                    if self._system else [])
        messages.append({"role": "user", "content": (
            f"{question}\n\nTool results:\n{results}\n\n{ANSWER_NOW}")})
        llm = None
        try:
            llm = self._build_llm()
            reply = llm.chat(messages)
        except Exception:
            return None
        finally:
            close = getattr(llm, "close", None)
            if callable(close):
                close()
        usage = reply.get("usage") or {}
        self.usage = (usage.get("prompt_tokens"),
                      usage.get("completion_tokens"))
        text = reply.get("content") or ""
        return None if says_nothing(text) else text
