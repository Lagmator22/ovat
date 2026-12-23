"""A long streamed answer must not slow the prompt down as it grows."""
import asyncio

import pytest

pytest.importorskip("textual")

from textual.app import App  # noqa: E402
from textual.widgets import Markdown  # noqa: E402
from textual.widgets._markdown import MarkdownBlock  # noqa: E402

from ovat.tui.widgets.growing_markdown import GrowingMarkdown  # noqa: E402

CSS = """
MarkdownBlock:first-child { margin-top: 0; }
MarkdownBlock:last-child { margin-bottom: 0; }
MarkdownBlock { margin-bottom: 1; }
"""


def _stream(widget_class, paragraphs):
    """(restyles of blocks already there, the margins at the end)"""
    async def go():
        class Harness(App):
            pass
        Harness.CSS = CSS

        async with Harness().run_test() as pilot:
            widget = widget_class("")
            await pilot.app.mount(widget)
            seen = [0]
            original = MarkdownBlock.update_node_styles

            def counted(self, *args, **kwargs):
                seen[0] += 1
                return original(self, *args, **kwargs)

            MarkdownBlock.update_node_styles = counted
            try:
                for n in range(paragraphs):
                    await widget.append(f"paragraph {n}\n\n")
                    await pilot.pause()
            finally:
                MarkdownBlock.update_node_styles = original
            blocks = [c for c in widget.children
                      if isinstance(c, MarkdownBlock)]
            assert len(blocks) == paragraphs
            return seen[0], [b.styles.margin.bottom for b in blocks]
    return asyncio.run(go())


def test_adding_a_block_does_not_restyle_the_ones_before_it():
    paragraphs = 40
    plain, plain_margins = _stream(Markdown, paragraphs)
    ours, our_margins = _stream(GrowingMarkdown, paragraphs)
    assert ours <= paragraphs * 4            # a few each, however long it is
    # If this fails, Textual itself no longer does it: the class can go.
    assert plain > paragraphs * 10
    # and it looks the same: only the last block has lost its margin
    assert our_margins == plain_margins
    assert our_margins[-1] == 0 and our_margins[1:-1].count(0) == 0, our_margins
