# ovat/agent/pictures.py
"""Attached pictures, for a model that can see.

The memory keeps a line, "[Attached image: path]": small, easy to save, and
readable for /compact and for models without eyes. Only when a request goes
out is the line joined by the picture itself, so the conversation never holds
megabytes of base64.

Whether a model can see is not written anywhere OVAT can always read (the
server may be another machine), so it is tried once. A model that refuses the
request is asked again without the picture, and told that it cannot see it:
otherwise small models describe a picture they never got.
"""
import base64
import re
from pathlib import Path

from ovat.agent.compaction import ENVELOPE_START

MARKER = re.compile(r"^\[Attached image: (.+)\]$", re.MULTILINE)
MIMES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
         ".gif": "image/gif", ".webp": "image/webp"}
MAX_BYTES = 10 * 1024 * 1024
# Every request carries them again, so only the newest go along.
MAX_PICTURES = 4
UNSEEN = ("\n(You cannot see this image: the model has no vision. Say so; do "
          "not guess what it shows.)")


class Pictures:
    """For one agent. `root` is the only folder a picture is read from, and
    `attached` (resolved paths) the only files: the line is plain text, and a
    document or a pasted page can contain one that nobody attached."""

    def __init__(self, root, attached: set):
        self.root = Path(root).resolve()
        self.attached = attached
        self.seen: bool | None = None       # None: not tried yet

    def _data_url(self, name: str) -> str | None:
        path = (self.root / name).resolve()
        mime = MIMES.get(path.suffix.lower())
        try:
            if (mime is None or path not in self.attached
                    or not path.is_relative_to(self.root)
                    or path.stat().st_size > MAX_BYTES):
                return None
            data = path.read_bytes()
        except OSError:
            return None
        return f"data:{mime};base64,{base64.b64encode(data).decode()}"

    @staticmethod
    def _named(message: dict) -> list[str]:
        content = message.get("content")
        if (message.get("role") != "user" or not isinstance(content, str)
                or content.startswith(ENVELOPE_START)):
            return []
        return MARKER.findall(content)

    def shown(self, messages: list[dict]) -> list[dict] | None:
        """The messages with the newest pictures in them; None without any."""
        out, room = list(messages), MAX_PICTURES
        for index in range(len(messages) - 1, -1, -1):
            names = self._named(messages[index])[-room:] if room else []
            urls = [u for u in map(self._data_url, names) if u]
            if urls:
                room -= len(urls)
                out[index] = {**messages[index], "content": [
                    {"type": "text", "text": messages[index]["content"]},
                    *({"type": "image_url", "image_url": {"url": url}}
                      for url in urls)]}
        return out if room < MAX_PICTURES else None

    def unseen(self, messages: list[dict]) -> list[dict]:
        """The messages with each attachment line saying it was not seen."""
        return [{**m, "content": MARKER.sub(lambda f: f.group(0) + UNSEEN,
                                            m["content"])}
                if self._named(m) else m for m in messages]

    def ask(self, call, messages: list[dict]) -> dict:
        """`call(messages)`, with the pictures when the model takes them."""
        with_pictures = None if self.seen is False else self.shown(messages)
        if with_pictures is None:
            return call(self.unseen(messages) if self.seen is False
                        else messages)
        try:
            reply = call(with_pictures)
        except Exception:
            if self.seen:
                raise
            # A server that is down fails here again, with its own error.
            reply = call(self.unseen(messages))
            self.seen = False
            return reply
        self.seen = True
        return reply
