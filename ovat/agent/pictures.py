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
import io
import re
from pathlib import Path

from ovat.agent.compaction import ENVELOPE_START

MARKER = re.compile(r"^\[Attached image: (.+)\]$", re.MULTILINE)
MIMES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
         ".gif": "image/gif", ".webp": "image/webp"}
MAX_BYTES = 25 * 1024 * 1024
# Every request carries them again, so only the newest go along.
MAX_PICTURES = 20
# Vision models look at about 900 pixels; more only makes the request slow.
LONG_SIDE = 1280
_SMALL = 300 * 1024
UNSEEN = ("\n(You cannot see this image: the model has no vision. Say so; do "
          "not guess what it shows.)")


# Pillow reads dozens of formats, and hands an EPS to Ghostscript. A name that
# ends in .png does not make a file one, so the content decides.
FORMATS = ("PNG", "JPEG", "GIF", "WEBP")


def is_picture(head: bytes) -> bool:
    """Whether a file that starts with `head` (12 bytes) is one of FORMATS."""
    return (head.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a",
                             b"GIF89a"))
            or (head[:4] == b"RIFF" and head[8:12] == b"WEBP"))


def _shrunk(data: bytes, mime: str) -> tuple[bytes, str]:
    """A big photo made small. As it is without Pillow, or when Pillow cannot
    read it: then the model server decides."""
    if len(data) <= _SMALL:
        return data, mime
    try:
        from PIL import Image, ImageOps
        with Image.open(io.BytesIO(data), formats=FORMATS) as picture:
            picture.draft("RGB", (LONG_SIDE, LONG_SIDE))
            small = ImageOps.exif_transpose(picture).convert("RGB")
        small.thumbnail((LONG_SIDE, LONG_SIDE))
        out = io.BytesIO()
        small.save(out, "JPEG", quality=85)
    except Exception:
        return data, mime
    return out.getvalue(), "image/jpeg"


# Without it a model went looking for the files with read_file and made a plan
# of ten steps before it looked at the ten pictures it already had.
ATTACHED = ("\n(You can see these pictures: they are part of this message. Look at "
            "them directly. No tool is needed, and none can open them.)")


class Pictures:
    """For one agent. `root` is the only folder a picture is read from, and
    `attached` (resolved paths) the only files: the line is plain text, and a
    document or a pasted page can contain one that nobody attached."""

    def __init__(self, root, attached: set):
        self.root = Path(root).resolve()
        self.attached = attached
        self.seen: bool | None = None       # None: not tried yet
        self._urls: dict = {}               # every turn sends them again

    def _data_url(self, name: str) -> str | None:
        path = (self.root / name).resolve()
        mime = MIMES.get(path.suffix.lower())
        try:
            if (mime is None or path not in self.attached
                    or not path.is_relative_to(self.root)
                    or path.stat().st_size > MAX_BYTES):
                return None
            stamp = (path, path.stat().st_mtime_ns)
            if stamp not in self._urls:
                if len(self._urls) >= 2 * MAX_PICTURES:
                    self._urls.clear()
                data = path.read_bytes()
                if not is_picture(data[:12]):
                    return None
                data, mime = _shrunk(data, mime)
                self._urls[stamp] = (
                    f"data:{mime};base64,{base64.b64encode(data).decode()}")
            return self._urls[stamp]
        except OSError:
            return None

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
                    {"type": "text",
                     "text": messages[index]["content"] + ATTACHED},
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
