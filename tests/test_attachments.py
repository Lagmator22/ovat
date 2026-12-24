"""PDFs and pictures: read, indexed, dropped on the TUI, seen by the model."""
import importlib.util
import os
import struct
import zlib
from pathlib import Path

import pytest

from ovat import pdf
from ovat.agent.loop import AgentLoop
from ovat.agent.pictures import MAX_PICTURES, UNSEEN, Pictures
from tests.conftest import FakeLLMProvider, reply

needs_pdf = pytest.mark.skipif(
    importlib.util.find_spec("pypdfium2") is None,
    reason="pypdfium2 is not installed")


def make_pdf(path, pages):
    """A real, small PDF: one line of text per page. "" is a page with only a
    drawing on it, as a scan has."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", "",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        body = (f"BT /F1 24 Tf 72 700 Td ({text}) Tj ET" if text
                else "1 0 0 rg 100 100 300 300 re f")
        objects.append(f"<< /Length {len(body)} >>\nstream\n{body}\nendstream")
        objects.append("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                       "/Resources << /Font << /F1 3 0 R >> >> "
                       f"/Contents {len(objects)} 0 R >>")
        kids.append(f"{len(objects)} 0 R")
    objects[1] = (f"<< /Type /Pages /Kids [{' '.join(kids)}] "
                  f"/Count {len(kids)} >>")
    out, places = "%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        places.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{place:010} 00000 n \n" for place in places)
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{start}\n%%EOF")
    Path(path).write_bytes(out.encode("latin-1"))
    return Path(path)


def make_png(path, size=8):
    def chunk(kind, body):
        return (struct.pack(">I", len(body)) + kind + body
                + struct.pack(">I", zlib.crc32(kind + body)))
    rows = (b"\0" + b"\xff\0\0" * size) * size
    Path(path).write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    return Path(path)


# ---- reading ------------------------------------------------------------------

@needs_pdf
def test_a_pdf_is_read_page_by_page_and_a_scan_can_be_drawn(tmp_path):
    book = make_pdf(tmp_path / "book.pdf", ["Leave is 23 days", "", "Hotels 140"])
    assert pdf.pages(book) == (["Leave is 23 days", "", "Hotels 140"], 3)
    # the reading stops at the limit, not the caller afterwards
    assert pdf.pages(book, 5) == (["Leave"], 3)
    assert pdf.text(book) == ("[page 1]\nLeave is 23 days\n\n"
                              "[page 3]\nHotels 140")
    (data,) = pdf.draw(book, [2])
    assert data.startswith(b"\x89PNG") and len(data) > 500
    width, height = struct.unpack(">II", data[16:24])
    assert max(width, height) == pytest.approx(1400, abs=2)
    # the red square is red: the colour order survived
    rows = zlib.decompress(data[data.index(b"IDAT") + 4:-16])
    y, x = int(height * .75), int(width * .4)
    at = y * (width * 3 + 1) + 1 + x * 3
    assert tuple(rows[at:at + 3]) == (255, 0, 0)


@needs_pdf
def test_a_pdf_that_cannot_be_read_says_why(tmp_path, monkeypatch):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a pdf")
    with pytest.raises(pdf.PDFError, match="broken.pdf is damaged or not a PDF"):
        pdf.pages(broken)
    monkeypatch.setattr(pdf, "MAX_BYTES", 3)
    with pytest.raises(pdf.PDFError, match="larger than"):
        pdf.pages(broken)


def test_without_the_package_the_fix_is_named(tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    with pytest.raises(pdf.PDFError, match=r'pip install "ovat\[pdf\]"'):
        pdf.pages(tmp_path / "x.pdf")


@needs_pdf
def test_read_file_and_the_index_take_pdfs(tmp_path):
    from ovat.providers.retriever_memory import InMemoryRetrieverProvider
    from ovat.rag.indexer import index_folder
    from ovat.tools.read_file import read_file_impl
    make_pdf(tmp_path / "a.pdf", ["Leave is 23 days", "Hotels 140"])
    make_pdf(tmp_path / "scan.pdf", [""])
    text = str(read_file_impl("a.pdf", tmp_path))
    assert "1→[page 1]" in text and "Hotels 140" in text
    assert "Hotels" in str(read_file_impl("a.pdf", tmp_path, offset=4))
    assert "a scan" in str(read_file_impl("scan.pdf", tmp_path))
    (tmp_path / "bad.pdf").write_bytes(b"nope")

    class Embedder:
        def embed(self, texts):
            return [[float(len(t)), 1.0] for t in texts]
    added = []

    class Store(InMemoryRetrieverProvider):
        def add(self, chunks, sources=None, **kw):
            added.extend(zip(chunks, sources))
    summary = index_folder(str(tmp_path), Store(Embedder(), dim=2))
    assert any("23 days" in chunk and source.endswith("a.pdf")
               for chunk, source in added)
    assert ["bad.pdf is damaged" in why for why in summary["skipped"]] == [True]


# ---- pictures for the model ---------------------------------------------------

def _user(text):
    return {"role": "user", "content": text}


def test_a_picture_goes_along_and_the_memory_keeps_only_its_name(tmp_path):
    make_png(tmp_path / "cat.png")
    llm = FakeLLMProvider([reply("stop", "A cat."), reply("stop", "Yes.")])
    agent = AgentLoop(llm, tools={})
    agent.pictures = Pictures(tmp_path, {(tmp_path / "cat.png").resolve()})
    agent.run("What is it?\n\n[Attached image: cat.png]")
    agent.run("Sure?")
    for call in llm.calls:                  # it is still there a turn later
        parts = call["messages"][0]["content"]
        assert [p["type"] for p in parts] == ["text", "image_url"]
        assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "base64" not in str(agent.session.messages)


def test_a_model_without_eyes_is_told_so_and_not_asked_again(tmp_path):
    make_png(tmp_path / "cat.png")

    class Blind(FakeLLMProvider):
        def chat(self, messages, tools=None):
            self.calls.append({"messages": messages})
            if any(isinstance(m["content"], list) for m in messages):
                raise RuntimeError("400: images are not supported")
            return reply("stop", "I cannot see it.")
    llm = Blind([])
    agent = AgentLoop(llm, tools={})
    agent.pictures = Pictures(tmp_path, {(tmp_path / "cat.png").resolve()})
    assert agent.run("Look\n\n[Attached image: cat.png]") == "I cannot see it."
    assert UNSEEN in llm.calls[1]["messages"][0]["content"]
    agent.run("And now?")
    assert len(llm.calls) == 3              # no second try with the picture
    assert UNSEEN in llm.calls[2]["messages"][0]["content"]


def test_a_server_that_is_down_is_not_a_model_without_eyes(tmp_path):
    make_png(tmp_path / "cat.png")
    pictures = Pictures(tmp_path, {(tmp_path / "cat.png").resolve()})

    def down(messages):
        raise ConnectionError("no server")
    with pytest.raises(ConnectionError):
        pictures.ask(down, [_user("[Attached image: cat.png]")])
    assert pictures.seen is None            # tried again next time


def test_only_pictures_inside_the_project_and_only_the_newest(tmp_path):
    from ovat.agent.compaction import ENVELOPE_START
    project = tmp_path / "project"
    project.mkdir()
    make_png(tmp_path / "secret.png")
    (project / "notes.txt").write_text("no picture")
    make_png(project / "private.png")
    # everything but private.png was attached, even what lies outside
    pictures = Pictures(project, {p.resolve() for p in (
        tmp_path / "secret.png", project / "notes.txt", project / "p.png")})
    for name in ("../secret.png", str(tmp_path / "secret.png"), "notes.txt",
                 "gone.png", "private.png"):
        assert pictures.shown([_user(f"[Attached image: {name}]")]) is None
    make_png(project / "p.png")
    line = "[Attached image: p.png]"
    # neither a tool's text nor a summary can attach one
    assert pictures.shown([{"role": "tool", "content": line},
                           {"role": "assistant", "content": line},
                           _user(f"{ENVELOPE_START}\n{line}")]) is None
    shown = pictures.shown([_user(line) for _ in range(MAX_PICTURES + 2)])
    assert [isinstance(m["content"], list) for m in shown] == (
        [False] * 2 + [True] * MAX_PICTURES)


# ---- dropped on the terminal --------------------------------------------------

def test_a_dropped_file_from_anywhere_becomes_a_mention(tmp_path, monkeypatch):
    pytest.importorskip("textual")
    from ovat.tui import dropped
    from ovat.tui.vibe.cli.textual_ui.widgets.chat_input.paste_path import (
        maybe_prepend_at_for_path)
    project, elsewhere = tmp_path / "project", tmp_path / "My Downloads"
    project.mkdir()
    elsewhere.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(dropped, "folder", lambda: tmp_path / "taken")
    picture = make_png(elsewhere / "it's a [cat].png")
    for typed in (f'"{picture}"', str(picture)):
        mention = maybe_prepend_at_for_path(typed)
        copy = Path(mention[1:].strip("'\""))
        assert copy.parent == tmp_path / "taken"
        assert copy.name == "it_s a _cat_.png"      # one copy, dropped twice
        assert copy.read_bytes() == picture.read_bytes()
    # a second file of the same name does not replace the first
    other = tmp_path / "other"
    other.mkdir()
    make_png(other / "it's a [cat].png", size=9)
    assert "cat_-2.png" in maybe_prepend_at_for_path(str(other / picture.name))
    if os.name != "nt":
        assert (tmp_path / "taken").stat().st_mode & 0o777 == 0o700
        assert copy.stat().st_mode & 0o777 == 0o600
        # a link somebody put there is not written through
        target = tmp_path / "victim"
        target.write_text("keep")
        (tmp_path / "taken" / "x.png").symlink_to(target)
        assert dropped.store("x.png", b"new").name == "x-2.png"
        assert target.read_text() == "keep"
    old = tmp_path / "taken" / "old.png"
    old.write_bytes(b"x")
    os.utime(old, (0, 0))
    dropped.make_folder()
    assert not old.exists() and copy.exists()
    # inside the project it stays where it is; other kinds are not copied
    inside = make_png(project / "in.png")
    assert dropped.take(inside) == inside.resolve()
    key = elsewhere / "id_rsa"
    key.write_text("secret")
    assert dropped.take(key) == key.resolve()
    assert maybe_prepend_at_for_path("see /etc/hosts please") == (
        "see /etc/hosts please")


def test_a_drop_over_ssh_says_that_the_file_is_on_the_other_computer(tmp_path):
    pytest.importorskip("textual")
    from ovat.tui.dropped import not_here
    said = not_here("'/Users/me/My Files/report.pdf' ", True)
    assert said.startswith("report.pdf is on your own computer") and "scp" in said
    assert "cat.png is on" in not_here(r"C:\Users\me\cat.png", True)
    assert not_here("/Users/me/report.pdf", False) is None
    here = tmp_path / "x.pdf"
    here.write_bytes(b"x")
    for text in (str(here), "/compact", "look at /a/b.pdf", "/a/b", "hello"):
        assert not_here(text, True) is None, text


@needs_pdf
def test_attached_files_reach_the_prompt(tmp_path, monkeypatch):
    pytest.importorskip("textual")
    import asyncio

    from ovat.tui import dropped
    from ovat.tui.server.methods import host
    from tests.test_ovat_app_server import run, served
    taken = tmp_path / "taken"
    taken.mkdir()
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setattr(dropped, "folder", lambda: taken)
    monkeypatch.setattr(host, "_MAX_PDF_CHARS", 40)
    monkeypatch.chdir(project)
    make_pdf(taken / "report.pdf", ["Leave is 23 days"])
    make_pdf(taken / "long.pdf", ["first page words"] * 9)
    make_pdf(taken / "scan.pdf", [""] * 6)
    make_pdf(tmp_path / "outside.pdf", ["never read"])

    async def go():
        async with served() as (session, handle, fake):
            await session.resources.runtime.wait_until_ready()
            prepare = session.resources.workspace.prepare_prompt

            async def of(path):
                return await prepare(f"look at @'{path}' please")
            prompt = await of(taken / "report.pdf")
            assert ('<context ref="report.pdf">\n[page 1]\nLeave is 23 days'
                    in prompt.prompt_text)
            assert prompt.display_text.startswith("look at")
            assert "[cut here: page 3 of 9]" in (
                await of(taken / "long.pdf")).prompt_text
            scan = await of(taken / "scan.pdf")
            assert len(scan.images) == 4 and "context" not in scan.prompt_text
            # what was attached is what the model may be shown
            fake.attached = set()
            sent = await session.enqueue(scan.prompt_text, images=scan.images)
            for _ in range(200):
                if len(fake.attached) == 4:
                    break
                await asyncio.sleep(0.02)
            assert sent and len(fake.attached) == 4
            assert all(p.is_relative_to(project.resolve())
                       for p in fake.attached)
            # without the quotes, or without the @, it is still that file
            spaced = make_png(taken / "my logo.png")
            for typed in (f"@{spaced}", f"{spaced} which company?",
                          f"@'{spaced}'"):
                assert len((await prepare(typed)).images) == 1, typed
            assert not (await prepare("my logo.png")).images
            nothing = await of(tmp_path / "outside.pdf")
            assert "never read" not in nothing.prompt_text
            assert not nothing.images
    run(go())
    assert os.listdir(project) in ([], [".ovat"])


# ---- dictation finds its model ------------------------------------------------

def test_dictation_takes_the_best_whisper_installed(tmp_path, monkeypatch):
    from ovat.agentic import voice
    whisper_settings = voice.whisper_settings
    monkeypatch.setattr(voice, "_has_gpu", lambda: True)
    monkeypatch.delenv("OVAT_WHISPER_DEVICE", raising=False)
    monkeypatch.delenv("OVAT_WHISPER_MODEL", raising=False)
    models = tmp_path / "models" / "OpenVINO"
    for name in ("whisper-tiny", "whisper-large-v3-turbo-int8-ov",
                 "whisper-base-int8-ov"):
        folder = models / name
        folder.mkdir(parents=True)
        for part in ("encoder", "decoder"):
            (folder / f"openvino_{part}_model.xml").write_text("<net/>")
    monkeypatch.setenv("OVAT_MODELS", str(tmp_path / "models"))
    monkeypatch.chdir(tmp_path / "models")
    model, device = whisper_settings(None, str(tmp_path / "somewhere"))
    assert (Path(model).name, device) == ("whisper-large-v3-turbo-int8-ov",
                                          "GPU")
    # too slow for live text on a CPU: one that keeps up is taken there
    monkeypatch.setattr(voice, "_has_gpu", lambda: False)
    model, device = whisper_settings(None, str(tmp_path / "somewhere"))
    assert (Path(model).name, device) == ("whisper-base-int8-ov", None)
    monkeypatch.setenv("OVAT_WHISPER_MODEL", "mine")      # said is said
    assert whisper_settings(None, str(tmp_path))[0] == str(tmp_path / "mine")
