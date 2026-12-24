# ovat/tui/to_bottom.py
"""One line over the prompt that takes you back down the conversation.

It shows when the newest text is out of sight, so a person who scrolled up
sees that there is more, and one click (or Ctrl+End) returns and follows new
text again.
"""
from textual.css.query import NoMatches
from textual.widgets import Static

CHECK_EVERY_S = 0.15
# A line or two is not "scrolled up": the view is about to follow by itself.
FAR = 3


class ToBottom(Static):
    can_focus = False

    def __init__(self) -> None:
        super().__init__("↓ Jump to bottom  (Ctrl+End)", id="to-bottom",
                         markup=False)
        self.display = False

    def on_mount(self) -> None:
        self.set_interval(CHECK_EVERY_S, self.look)

    def look(self) -> None:
        try:
            chat = self.app.query_one("#chat")
        except NoMatches:
            return                      # the app is starting or closing
        self.display = bool(chat.display
                            and chat.max_scroll_y - chat.scroll_target_y > FAR)

    def on_click(self, event) -> None:
        event.stop()
        self.app.action_chat_edge(1)
        self.display = False
