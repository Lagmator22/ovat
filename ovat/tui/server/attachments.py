# ovat/tui/server/attachments.py
"""What of the attached documents the model reads.

Everything, as long as it fits. A local model reads a few hundred tokens a
second and keeps all of them in memory: 15 reports of 12 pages (60,000 tokens)
took over two and a half minutes and 22 GB on a 32 GB machine. So there is one
room for all documents of a question. When they do not fit, each gives its
first page, then the pages that share the most words with the question.
"""
import re
from dataclasses import dataclass, field

# About 20,000 tokens for all documents of one question together.
ROOM = 80_000
_BLOCK = 4_000                      # a text file has no pages; it gets some
_WORD = re.compile(r"\w{3,}")


@dataclass
class Document:
    name: str
    pages: list[str]
    total: int = 0                  # pages in the file, when it was cut before
    is_pdf: bool = True
    chosen: dict[int, str] = field(default_factory=dict)

    @classmethod
    def of_text(cls, name: str, text: str) -> "Document":
        blocks = [text[i:i + _BLOCK] for i in range(0, len(text), _BLOCK)]
        return cls(name, blocks or [""], is_pdf=False)

    def context(self) -> str:
        whole = len(self.chosen) >= max(self.total, len(self.pages)) and all(
            self.chosen[n] == self.pages[n] for n in self.chosen)
        if not self.is_pdf:
            body = "".join(self.chosen[n] for n in sorted(self.chosen))
        else:
            body = "\n\n".join(f"[page {n + 1}]\n{self.chosen[n]}"
                               for n in sorted(self.chosen) if self.chosen[n])
        if not whole:
            body += ("\n[not all of this file is here: "
                     + (f"pages {_ranges(self.chosen)} of "
                        f"{max(self.total, len(self.pages))}]"
                        if self.is_pdf else "parts were left out]"))
        return f'<context ref="{self.name}">\n{body}\n</context>'


def _ranges(numbers) -> str:
    """{0, 1, 2, 6} -> "1-3, 7"."""
    out, run = [], []
    for n in [*sorted(numbers), None]:
        if run and (n is None or n != run[-1] + 1):
            out.append(f"{run[0] + 1}" + (f"-{run[-1] + 1}" if len(run) > 1
                                          else ""))
            run = []
        if n is not None:
            run.append(n)
    return ", ".join(out)


def fit(documents: list[Document], question: str,
        room: int = ROOM) -> str | None:
    """Fill `chosen` of every document. What to tell the person when some of
    it is left out, or None."""
    everything = sum(len(p) for d in documents for p in d.pages)
    cut_before = [d for d in documents if d.total > len(d.pages)]
    space = room
    if everything <= space:
        for d in documents:
            d.chosen = dict(enumerate(d.pages))
    else:
        words = {w.lower() for w in _WORD.findall(question)}

        def score(page: str) -> int:
            return len(words.intersection(
                w.lower() for w in _WORD.findall(page)))
        order = [(d, 0) for d in documents] + sorted(
            ((d, n) for d in documents for n in range(1, len(d.pages))),
            key=lambda item: -score(item[0].pages[item[1]]))
        # Nobody's first page takes the room of the others'.
        share = max(200, room // len(documents))
        for d, n in order:
            page = d.pages[n][:share if n == 0 else room]
            if len(page) > room:
                page = page[:room] if room > 500 else ""
            if page or not d.pages[n]:
                d.chosen[n] = page
                room -= len(page)
            if room <= 0:
                break
    if everything <= space and not cut_before:
        return None
    files = f"these {len(documents)} files are" if len(documents) > 1 else (
        f"{documents[0].name} is")
    return (f"{files[0].upper()}{files[1:]} more than the model can read at "
            f"once: it got the start and the pages that fit your question "
            f"best. To search all of it, put it in a folder and use "
            f"`ovat index`.")
