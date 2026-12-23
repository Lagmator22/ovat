# ovat/tui/widgets/growing_markdown.py
"""A Markdown widget whose cost per added block does not grow with its length.

After every mount Textual restyles all children whose style depends on their
position (`:first-child`, `:last-child`), and the chat's stylesheet has such a
rule for every Markdown block. A streamed answer mounts its blocks one at a
time, so each new paragraph restyled the whole answer again: at 60 tokens a
second the prompt lagged one to three seconds by the end of a 16 KB answer.
Measured with a profile: 58 of 73 seconds were spent there.

Adding at the end changes the position of one existing block, the one that
was last. Only that one and the new ones are restyled here.
"""
from __future__ import annotations

from typing import Any

from textual.widgets import Markdown


class GrowingMarkdown(Markdown):
    # Its styles are written for `Markdown`.
    _css_type_name = "Markdown"

    _appending = 0

    def mount(self, *widgets, before=None, after=None):
        self._appending = len(widgets) if before is None and after is None \
            else 0
        try:
            return super().mount(*widgets, before=before, after=after)
        finally:
            self._appending = 0

    def call_later(self, callback, *args: Any, **kwargs: Any) -> bool:
        # The restyling is a function local to Widget.mount, scheduled with
        # the list of children to look at. If a later Textual renames it, this
        # stops matching and the old, slower behaviour is back; the test for
        # this file says so.
        if (self._appending and args and getattr(
                callback, "__qualname__", "").endswith(
                "mount.<locals>.update_styles")):
            children = args[0]
            args = (children[-(self._appending + 1):], *args[1:])
        return super().call_later(callback, *args, **kwargs)
