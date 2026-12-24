# ovat/text.py
"""Reading model output: reasoning blocks and undecoded tool calls.

Placed at the top level rather than under cli/ or agent/ because both packages
depend on it without importing each other. The agent loop uses it to check
whether a reply carries content, and the CLI/TUI use it for display, keeping
tag parsing in a single place.

Pure stdlib with zero framework imports.
"""
import re

# Reasoning models narrate before they answer. Qwen3 and the DeepSeek-R1 family
# wrap that narration in <think>…</think>; some exports spell it <thinking>.
# Both spellings, any case, across newlines.
THINK_BLOCK = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>",
                         re.DOTALL | re.IGNORECASE)
THINK_OPEN = re.compile(r"<think(?:ing)?>", re.IGNORECASE)
THINK_CLOSE = re.compile(r"</think(?:ing)?>", re.IGNORECASE)

# Tool-call markup that arrived as CONTENT instead of being decoded. Both the
# well-formed spelling and the malformed <parameter= one seen on live hardware,
# where the model wrote <parameter=search_docs> for <function=search_docs>.
UNDECODED_TOOL_CALL = re.compile(
    r"<tool_call>|</tool_call>|<function=|</function>|<parameter=",
    re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Drop the reasoning, leaving the answer.

    Interesting once, clutter every time after: a single Qwen3 answer can spend
    fifteen lines deciding what the question meant before saying anything. This
    affects DISPLAY only; the session keeps the raw text, so /thinking on can
    bring it back and /save never loses it.

    Three shapes, because models produce all three:

    1. A complete <think>…</think> block.
    2. An UNCLOSED <think>: generation stopped mid-thought (Esc, or the token
       cap ran out). Everything from the opening tag on is reasoning.
    3. A DANGLING </think> with no opening tag. Qwen3's chat template inserts
       the opening tag itself, so the model emits only the terminator -- which
       is why every `ovat run` answer once carried a stray </think>. Everything
       BEFORE it is reasoning, so it goes too.
    """
    cleaned = THINK_BLOCK.sub("", text or "")
    match = THINK_OPEN.search(cleaned)
    if match:
        cleaned = cleaned[:match.start()]
    # Case 3 runs last, so a well-formed block has already been removed and
    # cannot be mistaken for a dangling terminator.
    closing = THINK_CLOSE.search(cleaned)
    if closing:
        cleaned = cleaned[closing.end():]
    return cleaned.strip()


def split_thinking(text: str) -> tuple:
    """(reasoning, answer). Reasoning is "" when the model did not narrate.

    The two halves want different rendering. An answer is markdown and should
    be rendered as such; reasoning is wrapped in <think> tags, which markdown
    reads as HTML and silently swallows, so showing it verbatim is the only
    way /thinking on actually shows anything.
    """
    text = text or ""
    reasoning = [match.group(0) for match in THINK_BLOCK.finditer(text)]
    remainder = THINK_BLOCK.sub("", text)
    unclosed = THINK_OPEN.search(remainder)
    if unclosed:
        reasoning.append(remainder[unclosed.start():])
    else:
        # A DANGLING </think>: Qwen3/3.5's chat template opens the block in
        # the PROMPT, so the reply is "reasoning </think> answer" with no
        # opening tag. strip_thinking already drops that reasoning from the
        # answer; it was dropped from here too, so /thinking on showed
        # nothing for a model that had just reasoned at length.
        closing = THINK_CLOSE.search(remainder)
        if closing and remainder[:closing.start()].strip():
            reasoning.append(remainder[:closing.start()])
    return "\n".join(reasoning).strip(), strip_thinking(text)


def looks_like_undecoded_tool_call(text: str) -> bool:
    """Did a tool call end up in the ANSWER instead of being executed?

    When OVMS has the wrong tool_parser -- or the model emits a call the right
    parser cannot read -- the markup is passed through as content. The agent
    then answers fluently, having run no tool at all, and nothing says so.

    Deliberately a plain substring check on the markers, not a parse. The input
    is by definition malformed, so anything stricter would miss the cases this
    exists to catch.
    """
    return bool(UNDECODED_TOOL_CALL.search(text or ""))


def says_nothing(text: str) -> bool:
    """Is there no ANSWER here once the reasoning is removed?

    The third shape of the same failure, and the quietest. A parser that does
    not match the model's format can SWALLOW the tool call rather than pass it
    through: measured on live hardware with tool_parser: hermes3 forced onto a
    Qwen3.5 model, the reply was reasoning, then </think>, then nothing at all.
    Zero tool calls, no markup for looks_like_undecoded_tool_call to catch, and
    `bench` scored the row ok.

    So an empty answer is not a boring edge case, it is a symptom. A model that
    genuinely has nothing to say is vanishingly rare; a pipeline that ate the
    reply is not.
    """
    return not strip_thinking(text)


def strip_code_fence(text: str) -> str:
    """Remove a surrounding markdown code fence, if the model added one.

    Small models wrap tool arguments in

        ```json
        {"city": "Tokyo"}
        ```

    because that is what JSON looks like everywhere in their training data.
    That is invalid PACKAGING, not invalid intent, and rejecting it costs a
    whole extra round trip while the model works out what was wrong.

    Lives here, not inline in one caller, because TWO engines parse arguments
    themselves: the native loop and the OpenAI Agents SDK wrapper. (LangChain
    and LlamaIndex derive a pydantic args_schema and let the framework parse,
    so they never see the raw string.) It was written inline in the loop first
    and the SDK path silently missed out -- the same model then worked on
    --native and lost a turn on --openai-agents. One copy, so that cannot
    happen again.

    Only unwraps; never validates. Whatever is inside is still handed to
    json.loads, and a genuine mistake is still reported as one.
    """
    if not isinstance(text, str):
        return text
    stripped = text.strip()
    if stripped.startswith("```"):
        newline = stripped.find("\n")
        # Drop the opening fence, plus any language tag on that same line.
        stripped = stripped[newline + 1:] if newline != -1 else stripped[3:]
    if stripped.endswith("```"):
        stripped = stripped[:-3]
    return stripped.strip()


# What a run says when the model ended its turn with nothing in it.
NO_ANSWER = ("Error: the model returned no answer. Its reply contained only "
             "reasoning, or nothing at all. Ask again, or use a larger model "
             "if it keeps happening.")

# What a model that went quiet after its tool results is asked, once, on every
# engine. The line is not kept in the conversation.
ANSWER_NOW = "Use the tool results above and write your answer now."
# The same in the native loop, where the tools are still there: a task that is
# not done should go on, not be written up.
NEXT_STEP = ("Use the tool results above. If the work is not done, take the next "
             "step with a tool. If it is, write your answer now.")

# After a reply that the server cut at model.max_tokens (native loop).
GO_ON = ("Your reply was cut off there because it got too long. If the next step "
         "is to use a tool, call it now, without more explanation. Otherwise go "
         "on exactly where you stopped, and repeat nothing.")
NOTHING_CAME = ("Your last reply was cut off because it got too long, before any "
                "answer or tool call was complete. Nothing was done. Do not think "
                "it all through again: take one small step now.")
SMALLER_CALL = ("Your tool call was cut off because it got too long, so nothing "
                "was run or written. Do it in smaller parts. For a long file: "
                "write_file with the first part only, then add the next part "
                "with edit, by replacing the last lines with the same lines and "
                "what comes after them.")
