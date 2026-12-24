# ovat/pdf.py
"""Read a PDF: its text page by page, and a page as a picture.

Top level, because the read_file tool, the indexer and the TUI all need it.
pypdfium2 (PDFium, the reader inside Chrome) is optional: `ovat[pdf]`, and part
of `ovat[tui]`. PDFium is not thread-safe, so every use holds one lock.
"""
import struct
import threading
import zlib
from pathlib import Path

SUFFIX = ".pdf"
MAX_BYTES = 50 * 1024 * 1024
# A small file can unpack to very much text: the reading itself stops here.
MAX_CHARS = 5_000_000
MAX_PAGES = 5_000
_LOCK = threading.Lock()


class PDFError(Exception):
    """`str(exc)` is a sentence for the person or the model."""


def _open(path):
    try:
        import pypdfium2
    except ImportError:
        raise PDFError('Reading a PDF needs one more package: '
                       'pip install "ovat[pdf]"') from None
    if Path(path).stat().st_size > MAX_BYTES:
        raise PDFError(f"{Path(path).name} is larger than "
                       f"{MAX_BYTES // 1024 // 1024} MB.")
    try:
        return pypdfium2.PdfDocument(str(path))
    except pypdfium2.PdfiumError as exc:
        why = ("has a password" if "password" in str(exc).lower()
               else "is damaged or not a PDF")
        raise PDFError(f"{Path(path).name} {why}.") from None


def pages(path, max_chars: int = MAX_CHARS) -> tuple[list[str], int]:
    """(the text of each page, how many pages there are). A scanned page is an
    empty string. Reading stops once `max_chars` are read, so the list can be
    shorter than the count, and its last page cut."""
    with _LOCK:
        document = _open(path)
        try:
            found, room = [], max_chars
            for number in range(min(len(document), MAX_PAGES)):
                if room <= 0:
                    break
                page = document[number]
                textpage = page.get_textpage()
                count = min(textpage.count_chars(), room)
                words = textpage.get_text_range(0, count) if count > 0 else ""
                found.append(words.replace("\r\n", "\n").replace("\x00", "")
                             .replace("\ufffe", "-").strip())
                room -= count
                textpage.close()
                page.close()
            return found, len(document)
        finally:
            document.close()


def text(path) -> str:
    """All pages with a line before each that names it, for citing."""
    return "\n\n".join(f"[page {n}]\n{page}"
                       for n, page in enumerate(pages(path)[0], 1) if page)


def draw(path, numbers, long_side: int = 1400) -> list[bytes]:
    """Pages (from 1) as PNG pictures, for a model that can see."""
    made = []
    with _LOCK:
        document = _open(path)
        try:
            for number in numbers:
                page = document[number - 1]
                scale = long_side / max(*page.get_size(), 1)
                bitmap = page.render(scale=min(scale, 4), rev_byteorder=True)
                made.append(_png(bitmap))
                bitmap.close()
                page.close()
        finally:
            document.close()
    return made


def _png(bitmap) -> bytes:
    """A PNG without an imaging library (RGB, no filter)."""
    width, height = bitmap.width, bitmap.height
    data, stride, channels = bytes(bitmap.buffer), bitmap.stride, bitmap.n_channels
    rows = []
    for y in range(height):
        row = data[y * stride:y * stride + width * channels]
        if channels == 4:
            rgb = bytearray(width * 3)
            rgb[0::3], rgb[1::3], rgb[2::3] = row[0::4], row[1::4], row[2::4]
            row = bytes(rgb)
        elif channels == 1:
            row = bytes(value for value in row for _ in range(3))
        rows.append(b"\0" + row)

    def chunk(kind: bytes, body: bytes) -> bytes:
        return (struct.pack(">I", len(body)) + kind + body
                + struct.pack(">I", zlib.crc32(kind + body)))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(rows), 6))
            + chunk(b"IEND", b""))
