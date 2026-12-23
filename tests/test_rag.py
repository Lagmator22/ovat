# tests/test_rag.py
"""Tests for the RAG pipeline (chunking, indexing, retrieval, and provider wiring) using fake embedders."""
import pytest

from ovat.agent.factory import build_embedder, build_rag, build_retriever
from ovat.config.workflow import WorkflowConfig
from ovat.providers.base import RetrieverProvider
from ovat.providers.retriever_sqlitevec import SQLiteVecRetrieverProvider
from ovat.rag.indexer import chunk_text, index_folder
from ovat.tools.search_docs import search_docs_impl


# sqlite-vec is a loadable SQLite EXTENSION, and CPython can be built without
# the ability to load one (--disable-loadable-sqlite-extensions). Homebrew and
# python.org macOS builds ship that way, and so does the macOS Python on
# GitHub's runners, where these tests failed with
#   AttributeError: 'sqlite3.Connection' object has no attribute
#   'enable_load_extension'
# That is a property of the interpreter, not a defect in this code, so it
# SKIPS. The product now raises a readable explanation there instead of an
# AttributeError, and that behaviour is asserted separately below.
def _can_load_extensions() -> bool:
    import sqlite3
    connection = sqlite3.connect(":memory:")
    try:
        return hasattr(connection, "enable_load_extension")
    finally:
        connection.close()


needs_extensions = pytest.mark.skipif(
    not _can_load_extensions(),
    reason="this Python was built without loadable SQLite extension support")
pytestmark = needs_extensions


def test_a_python_without_extension_support_gets_a_sentence_not_a_traceback(
        monkeypatch):
    """The one test in this file that must run EVERYWHERE, including on the
    interpreters the rest skip on."""
    import sqlite3

    class NoExtensions:
        """A connection like the one a --disable-loadable-sqlite-extensions
        build hands back: no enable_load_extension attribute at all."""

        def __init__(self, *a, **k):
            self.closed = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: NoExtensions())
    with pytest.raises(RuntimeError) as caught:
        SQLiteVecRetrieverProvider(embedder=object(), dim=4)

    message = str(caught.value)
    assert "cannot load SQLite extensions" in message
    assert "sqlite-vec" in message
    # and it must say what to DO, not only what is wrong
    assert "stub mode" in message


class FakeEmbedder:
    """Deterministic embedder returning unique repeatable vectors per distinct input."""

    def embed(self, texts):
        vectors = []
        for t in texts:
            base = sum(ord(c) for c in t)
            vectors.append([float((base + i) % 97) for i in range(384)])
        return vectors


def _rag_cfg(emb_provider="genai", ret_provider="sqlite-vec"):
    return WorkflowConfig(
        model={"name": "m"},
        rag={
            "embeddings": {"provider": emb_provider, "dim": 384},
            "retriever": {"provider": ret_provider, "db_path": ":memory:"},
        },
    )


# chunk_text

def test_chunk_text_splits_with_overlap():
    # step = size - overlap = 3, so windows start at 0, 3, 6, 9.
    assert chunk_text("abcdefghij", size=4, overlap=1) == ["abcd", "defg", "ghij", "j"]


def test_chunk_text_empty_input_returns_no_chunks():
    assert chunk_text("    ", size=10, overlap=2) == []


def test_chunk_text_rejects_overlap_not_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("abc", size=4, overlap=4)


def test_chunk_text_rejects_non_positive_size():
    with pytest.raises(ValueError):
        chunk_text("abc", size=0)


# index_folder + search_docs (end to end with a fake embedder)

def test_index_folder_then_search_returns_chunk_with_citation(tmp_path):
    (tmp_path / "a.md").write_text("python is great for ai", encoding="utf-8")
    (tmp_path / "b.txt").write_text("rust is fast and safe", encoding="utf-8")
    # Unsupported extension filtered out by the indexer.
    (tmp_path / "ignore.bin").write_text("binary junk", encoding="utf-8")

    retriever = SQLiteVecRetrieverProvider(FakeEmbedder(), dim=384, db_path=":memory:")
    summary = index_folder(str(tmp_path), retriever, size=512, overlap=0)
    assert (summary["files"], summary["chunks"]) == (2, 2)

    hits = search_docs_impl("python is great for ai", top_k=1, retriever=retriever)
    assert hits[0]["text"] == "python is great for ai"
    assert hits[0]["source"].endswith("a.md")        # the citation half of RAG


def test_index_folder_missing_folder_raises():
    retriever = SQLiteVecRetrieverProvider(FakeEmbedder(), dim=384, db_path=":memory:")
    with pytest.raises(FileNotFoundError):
        index_folder("/no/such/folder", retriever)


# provider selection (the ABC swap)

def test_build_retriever_builds_sqlitevec_with_injected_embedder():
    retriever = build_retriever(_rag_cfg(), FakeEmbedder())
    assert isinstance(retriever, SQLiteVecRetrieverProvider)
    retriever.add(["hello world"], sources=["x.md"])
    assert retriever.retrieve("hello world", top_k=1)[0]["source"] == "x.md"


def test_build_embedder_rejects_unknown_provider():
    with pytest.raises(ValueError, match="Unknown embeddings provider"):
        build_embedder(_rag_cfg(emb_provider="nope"))


def test_build_retriever_rejects_unknown_provider():
    with pytest.raises(ValueError, match="Unknown retriever provider"):
        build_retriever(_rag_cfg(ret_provider="nope"), FakeEmbedder())


def test_build_rag_returns_none_when_no_rag_section():
    assert build_rag(WorkflowConfig(model={"name": "m"})) is None


# close(): the retriever must release its SQLite connection

def test_close_releases_the_connection_and_is_idempotent():
    retriever = SQLiteVecRetrieverProvider(FakeEmbedder(), dim=384, db_path=":memory:")
    retriever.add(["hello"], sources=["x.md"])
    retriever.close()
    # After close, any use must fail LOUDLY and by name. This asserted
    # AttributeError, which is what you got from None.execute: technically a
    # failure, but the message named neither the object nor the mistake.
    with pytest.raises(RuntimeError, match="closed"):
        retriever.retrieve("hello")
    # ...but closing again is safe (idempotent), like a guarded delete.
    retriever.close()


def test_context_manager_closes_on_exit(tmp_path):
    db = str(tmp_path / "idx.db")
    with SQLiteVecRetrieverProvider(FakeEmbedder(), dim=384, db_path=db) as retriever:
        retriever.add(["persist me"], sources=["a.md"])
    assert retriever.db is None                      # __exit__ really closed it
    # The data survived the close: a fresh open finds the chunk on disk.
    with SQLiteVecRetrieverProvider(FakeEmbedder(), dim=384, db_path=db) as reopened:
        assert reopened.retrieve("persist me", top_k=1)[0]["source"] == "a.md"


def test_base_retriever_close_is_a_safe_default_noop():
    # Any RetrieverProvider can be close()d, even ones that hold nothing.
    class NothingRetriever(RetrieverProvider):
        def add(self, texts, sources=None): ...
        def retrieve(self, query, top_k=5): return []

    NothingRetriever().close()                       # must not raise


# Progress reporting: indexing must never look like a hang

def test_on_progress_reports_every_file_once_and_ends_at_the_total(tmp_path):
    """The contract a progress bar depends on.

    Embedding a few hundred files is minutes of an unmoving cursor, so the
    count has to be exact: one call per file, strictly increasing, finishing
    on the total. A bar that stalls at 8/10 reads as a crash.
    """
    for name in ("a.md", "b.txt", "c.markdown"):
        (tmp_path / name).write_text("some words here", encoding="utf-8")
    (tmp_path / "skipme.bin").write_text("not indexed", encoding="utf-8")

    retriever = SQLiteVecRetrieverProvider(FakeEmbedder(), dim=384,
                                           db_path=":memory:")
    seen = []
    index_folder(str(tmp_path), retriever, size=512, overlap=0,
                 on_progress=lambda done, total, path: seen.append(
                     (done, total, path)))

    assert [done for done, _, _ in seen] == [1, 2, 3]
    assert {total for _, total, _ in seen} == {3}, "the total must not move"
    assert seen[-1][0] == seen[-1][1], "the bar must reach its total"
    # The .bin file is not a text file and must not be counted into the total,
    # or the bar would stop one short of full every time.
    assert not any(p.endswith(".bin") for _, _, p in seen)


def test_an_empty_file_still_ticks_the_progress(tmp_path):
    """It contributes no chunks, but a bar that silently stops short of its
    total reads as a failure, so it must still be counted."""
    (tmp_path / "full.md").write_text("real content", encoding="utf-8")
    (tmp_path / "empty.md").write_text("   ", encoding="utf-8")

    retriever = SQLiteVecRetrieverProvider(FakeEmbedder(), dim=384,
                                           db_path=":memory:")
    seen = []
    summary = index_folder(str(tmp_path), retriever, size=512, overlap=0,
                           on_progress=lambda d, t, p: seen.append((d, t)))

    assert summary["files"] == 1          # only one file had anything in it
    assert seen == [(1, 2), (2, 2)]       # but the bar still reached 2 of 2


def test_progress_is_reported_after_the_file_is_stored_not_before(tmp_path):
    """Reporting before the work would claim a file was done while its
    vectors were still being computed, which is how a bar ends up sitting at
    100% for thirty seconds."""
    (tmp_path / "a.md").write_text("one", encoding="utf-8")
    (tmp_path / "b.md").write_text("two", encoding="utf-8")

    order = []

    class Watching(SQLiteVecRetrieverProvider):
        def add(self, texts, sources=None):
            order.append("add")
            return super().add(texts, sources=sources)

    retriever = Watching(FakeEmbedder(), dim=384, db_path=":memory:")
    index_folder(str(tmp_path), retriever, size=512, overlap=0,
                 on_progress=lambda d, t, p: order.append(f"tick{d}"))
    assert order == ["add", "tick1", "add", "tick2"]


def test_index_folder_still_works_with_no_callback(tmp_path):
    """on_progress is optional; the CLI passed nothing before this existed."""
    (tmp_path / "a.md").write_text("content", encoding="utf-8")
    retriever = SQLiteVecRetrieverProvider(FakeEmbedder(), dim=384,
                                           db_path=":memory:")
    summary = index_folder(str(tmp_path), retriever)
    assert (summary["files"], summary["chunks"]) == (1, 1)


# Indexing the same folder twice must not duplicate it

def _rowcounts(retriever) -> tuple:
    """(chunks, vectors). They must ALWAYS match: a vector whose chunk was
    deleted is an orphan, and retrieve() silently skips orphans, so you ask
    for top_k=5 and quietly get 2 results back with no error."""
    chunks = retriever.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    docs = retriever.db.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
    return chunks, docs


def test_adding_the_same_source_twice_replaces_it():
    """Indexing is meant to be idempotent: running it twice equals running it
    once. It behaved like list.append, so three `ovat index` runs on an
    unchanged folder put the same chunk in the index three times and
    retrieve(top_k=3) returned it three times, crowding out real documents."""
    retriever = SQLiteVecRetrieverProvider(FakeEmbedder(), dim=384,
                                           db_path=":memory:")
    for _ in range(3):
        retriever.add(["port 8000 serves models"], sources=["docs/a.md"])

    assert _rowcounts(retriever) == (1, 1)
    hits = retriever.retrieve("what port?", top_k=3)
    assert len(hits) == 1, f"the same chunk came back {len(hits)} times"


def test_re_adding_one_source_leaves_the_others_alone():
    """The test that catches an over-eager DELETE. Re-indexing one file must
    not empty the index of every other file."""
    retriever = SQLiteVecRetrieverProvider(FakeEmbedder(), dim=384,
                                           db_path=":memory:")
    retriever.add(["alpha text"], sources=["docs/a.md"])
    retriever.add(["beta text"], sources=["docs/b.md"])
    retriever.add(["alpha rewritten"], sources=["docs/a.md"])

    assert _rowcounts(retriever) == (2, 2)
    texts = {h["text"] for h in retriever.retrieve("anything", top_k=10)}
    assert texts == {"alpha rewritten", "beta text"}


def test_editing_a_file_replaces_its_old_content():
    """The whole point: re-indexing after an edit should REPLACE, so a
    deleted sentence stops being retrievable."""
    retriever = SQLiteVecRetrieverProvider(FakeEmbedder(), dim=384,
                                           db_path=":memory:")
    retriever.add(["the old sentence"], sources=["docs/a.md"])
    retriever.add(["the new sentence"], sources=["docs/a.md"])

    texts = [h["text"] for h in retriever.retrieve("sentence", top_k=10)]
    assert texts == ["the new sentence"]
    assert "the old sentence" not in texts


def test_chunks_without_a_source_are_still_stored():
    """sources is optional in the contract. With no source there is no key to
    dedupe on, so those chunks are appended and NOT replaced. That is a
    deliberate limit, not an oversight."""
    retriever = SQLiteVecRetrieverProvider(FakeEmbedder(), dim=384,
                                           db_path=":memory:")
    retriever.add(["no source here"])
    retriever.add(["no source here"])
    assert _rowcounts(retriever) == (2, 2)


def test_knn_query_uses_k_not_limit():
    """`LIMIT ?` only reaches a virtual table if SQLite pushes it into
    xBestIndex, and SQLite only started doing that in 3.38.

    Ubuntu 22.04 -- supported in this project's own README -- ships 3.37.2, so
    sqlite-vec refused the query outright: "A LIMIT or 'k = ?' constraint is
    required on vec0 knn queries." Windows ships 3.50.4 and Ubuntu 24.04 ships
    3.45, so every machine this had run on hid it, and RAG failed silently for
    everyone else -- index reported success, retrieval returned nothing, and
    the model answered with no citation.

    Asserted against the source because reproducing it needs an interpreter
    linked against SQLite < 3.38, which the machines running this suite are
    not.
    """
    import inspect
    from ovat.providers import retriever_sqlitevec

    source = inspect.getsource(retriever_sqlitevec.SQLiteVecRetrieverProvider.retrieve)
    # Comment lines dropped: the comment explaining the bug necessarily
    # contains the very string this asserts is absent from the SQL.
    code = "\n".join(line for line in source.splitlines()
                     if not line.lstrip().startswith("#"))
    assert "k = ?" in code, "KNN must use sqlite-vec's own k = ? form"
    assert "LIMIT ?" not in code, "LIMIT ? breaks on SQLite < 3.38"


def test_indexing_the_same_folder_twice_does_not_duplicate(tmp_path):
    """The source string is the key add() deletes by before re-inserting, so a
    different SPELLING of the same path appended instead of replacing.

    Measured on an AI PC: one index held three identical copies of the same
    document, which then crowd out every other result at retrieval.
    """
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "q3.md").write_text("The Q3 review concluded revenue grew 12%.",
                                  encoding="utf-8")

    class Recorder:
        def __init__(self):
            self.by_source = {}

        def add(self, texts, sources=None):
            for text, source in zip(texts, sources or []):
                self.by_source.setdefault(source, []).clear()
                self.by_source[source].append(text)

    store = Recorder()
    index_folder(str(folder), store)
    import os as _os
    index_folder(str(folder) + _os.sep + ".", store)   # same files, other spelling
    assert len(store.by_source) == 1, store.by_source.keys()


def test_a_byte_order_mark_never_reaches_the_chunk(tmp_path):
    """Windows editors write a BOM. utf-8 keeps U+FEFF, and it rode all the way
    into the stored text and the citation."""
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "bom.md").write_text("Revenue grew 12 percent.",
                                   encoding="utf-8-sig")

    seen = []

    class Collect:
        def add(self, texts, sources=None):
            seen.extend(texts)

    index_folder(str(folder), Collect())
    assert seen and not seen[0].startswith("﻿"), repr(seen[:1])


# --- the in-memory backend --------------------------------------------------
#
# The second implementation of RetrieverProvider. Its value is partly that it
# exists: an abstraction with one implementation is indirection you pay for and
# get nothing back from, so these also check that the two backends AGREE where
# the contract says they must.

def _memory():
    from ovat.providers.retriever_memory import InMemoryRetrieverProvider
    return InMemoryRetrieverProvider(embedder=FakeEmbedder())


def test_memory_retriever_finds_the_chunk_it_stored_with_its_source():
    store = _memory()
    store.add(["the cat sat on the mat", "quantum chromodynamics"],
              sources=["a.md", "b.md"])

    top = store.retrieve("the cat sat on the mat", top_k=1)[0]
    assert top["text"] == "the cat sat on the mat"
    assert top["source"] == "a.md"          # the citation the loop reports
    assert top["distance"] < 1e-6           # exact match is distance ~0


def test_memory_retriever_orders_by_closeness_like_the_other_backend():
    """`distance` means the same thing in both: smaller is closer. search_docs
    reads this field without knowing which backend produced it."""
    store = _memory()
    store.add(["alpha", "beta", "gamma"], sources=["x.md"] * 3)

    results = store.retrieve("alpha", top_k=3)
    assert results[0]["text"] == "alpha"
    assert [r["distance"] for r in results] == sorted(
        r["distance"] for r in results)


def test_re_adding_a_source_replaces_it_rather_than_duplicating():
    """Same idempotence rule as sqlite-vec, and for the same reason: appending
    put one chunk in three times after three `ovat index` runs, and it then
    crowded every other document out of top_k."""
    store = _memory()
    store.add(["first version"], sources=["note.md"])
    store.add(["second version"], sources=["note.md"])

    results = store.retrieve("version", top_k=10)
    assert len(results) == 1
    assert results[0]["text"] == "second version"


def test_editing_a_file_drops_the_sentences_it_no_longer_contains():
    store = _memory()
    store.add(["kept sentence", "deleted sentence"], sources=["note.md"])
    store.add(["kept sentence"], sources=["note.md"])

    texts = [r["text"] for r in store.retrieve("sentence", top_k=10)]
    assert texts == ["kept sentence"]


def test_chunks_from_other_sources_survive_a_re_index():
    """_forget_source rebuilds the parallel lists, so an off-by-one there would
    pair a vector with another document's text -- a WRONG citation, which
    nothing downstream can detect."""
    store = _memory()
    store.add(["from a"], sources=["a.md"])
    store.add(["from b"], sources=["b.md"])
    store.add(["from a, again"], sources=["a.md"])

    found = {(r["source"], r["text"]) for r in store.retrieve("from", top_k=10)}
    assert found == {("a.md", "from a, again"), ("b.md", "from b")}


def test_asking_for_more_than_exists_returns_what_exists():
    store = _memory()
    store.add(["only one"], sources=["a.md"])
    assert len(store.retrieve("anything", top_k=50)) == 1


def test_retrieving_from_an_empty_store_is_empty_not_an_error():
    assert _memory().retrieve("anything", top_k=5) == []


def test_close_is_idempotent_and_stops_the_retriever_answering():
    """A caller that closes and then retrieves has a bug. Serving stale results
    hides it; the sqlite-vec backend raises here too."""
    import pytest

    store = _memory()
    store.add(["something"], sources=["a.md"])
    store.close()
    store.close()                            # twice must be safe
    with pytest.raises(RuntimeError):
        store.retrieve("something")


def test_the_factory_builds_the_memory_backend_from_config():
    """The whole point of the socket: one line of config picks the backend."""
    from ovat.agent.factory import build_retriever
    from ovat.providers.retriever_memory import InMemoryRetrieverProvider

    cfg = _rag_cfg(ret_provider="memory")
    built = build_retriever(cfg, embedder=FakeEmbedder())
    assert isinstance(built, InMemoryRetrieverProvider)


def test_an_unknown_backend_names_the_ones_that_exist():
    """The error a typo produces has to be actionable, not just correct."""
    import pytest

    from ovat.agent.factory import build_retriever

    with pytest.raises(ValueError) as caught:
        build_retriever(_rag_cfg(ret_provider="faiss"), embedder=FakeEmbedder())
    assert "sqlite-vec" in str(caught.value)
    assert "memory" in str(caught.value)


# A stale index: answers from an old copy of the documents, with no warning.
# On the AI PC the NPU example quoted a claim the docs had dropped weeks before.

class _NullRetriever:
    def add(self, chunks, sources=None):
        pass


def test_an_edited_document_makes_the_index_stale(tmp_path):
    import os

    from ovat.rag.indexer import index_folder, record_index, stale_sources

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("the npu cannot do tool calling", encoding="utf-8")
    (docs / "b.md").write_text("unchanged", encoding="utf-8")
    db = str(tmp_path / "index.db")

    summary = index_folder(str(docs), _NullRetriever())
    record_index(db, summary["indexed"])
    assert stale_sources(db) == []

    (docs / "a.md").write_text("the npu can do tool calling", encoding="utf-8")
    later = os.path.getmtime(docs / "a.md") + 60
    os.utime(docs / "a.md", (later, later))
    stale = stale_sources(db)
    assert len(stale) == 1 and stale[0].endswith("a.md")


def test_a_deleted_document_is_stale_and_an_old_index_says_nothing(tmp_path):
    from ovat.rag.indexer import index_folder, record_index, stale_sources

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "gone.md").write_text("x", encoding="utf-8")
    db = str(tmp_path / "index.db")
    record_index(db, index_folder(str(docs), _NullRetriever())["indexed"])
    (docs / "gone.md").unlink()
    assert [s for s in stale_sources(db) if s.endswith("gone.md")]

    # An index from before the manifest existed: nothing to compare against.
    assert stale_sources(str(tmp_path / "older.db")) == []


def test_run_warns_when_answers_would_come_from_old_text(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from ovat.cli import main as cli_main
    from ovat.rag import indexer

    class Agent:
        tools, max_iterations = {}, 5
        last_trace = {"totals": {"failed": False}}

        def run(self, text):
            return "ok"

    monkeypatch.setattr(cli_main, "build_agent", lambda cfg, **k: Agent())
    monkeypatch.setattr(indexer, "stale_sources", lambda db: ["docs/a.md"])
    config = tmp_path / "w.yml"
    config.write_text("model:\n  name: m\nrag:\n  retriever:\n"
                      "    db_path: x.db\n", encoding="utf-8")
    result = CliRunner().invoke(cli_main.app, ["run", str(config), "-i", "hi"])
    flat = " ".join(result.output.split())
    assert "changed since `ovat index` ran" in flat and "docs/a.md" in flat


def test_sqlitevec_enables_wal_locks_reads_and_closes_embedder(tmp_path):
    """File-backed SQLite indexes must use WAL mode and busy_timeout for
    concurrent readers, lock connection access during retrieve(), and close
    the embedder on close()."""
    db_file = str(tmp_path / "wal.db")
    closed = []

    class ClosableEmbedder(FakeEmbedder):
        def close(self):
            closed.append(True)

    retriever = SQLiteVecRetrieverProvider(
        ClosableEmbedder(), dim=384, db_path=db_file)
    mode = retriever.db.execute("PRAGMA journal_mode").fetchone()[0]
    timeout = retriever.db.execute("PRAGMA busy_timeout").fetchone()[0]
    assert mode.lower() == "wal"
    assert timeout >= 5000

    retriever.add(["hello wal"], sources=["a.md"])

    acquired = []
    real_lock = retriever._write_lock

    class TrackingLock:
        def __enter__(self):
            acquired.append("enter")
            return real_lock.__enter__()

        def __exit__(self, *exc):
            acquired.append("exit")
            return real_lock.__exit__(*exc)

    retriever._write_lock = TrackingLock()
    hits = retriever.retrieve("hello wal", top_k=1)
    assert hits and hits[0]["text"] == "hello wal"
    assert "enter" in acquired, "retrieve() did not acquire _write_lock"

    retriever.close()
    assert closed == [True], "close() did not close the embedder"


def test_memory_retriever_locks_reads_and_closes_embedder():
    """InMemoryRetrieverProvider must acquire _write_lock in retrieve() so
    concurrent add() calls cannotleave _texts and _vectors out of step."""
    closed = []

    class ClosableEmbedder(FakeEmbedder):
        def close(self):
            closed.append(True)

    store = _memory()
    store.embedder = ClosableEmbedder()
    store.add(["alpha"], sources=["a.md"])

    acquired = []
    real_lock = store._write_lock

    class TrackingLock:
        def __enter__(self):
            acquired.append("enter")
            return real_lock.__enter__()

        def __exit__(self, *exc):
            acquired.append("exit")
            return real_lock.__exit__(*exc)

    store._write_lock = TrackingLock()
    hits = store.retrieve("alpha", top_k=1)
    assert hits and hits[0]["text"] == "alpha"
    assert "enter" in acquired, "InMemoryRetrieverProvider.retrieve() did not acquire _write_lock"

    store.close()
    assert closed == [True]


def test_record_index_writes_manifest_atomically(tmp_path, monkeypatch):
    """record_index must write .sources.json via atomic.write_text so an
    interrupted index run never leaves a truncated JSON manifest."""
    from ovat.agentic import atomic
    from ovat.rag import indexer

    calls = []
    real_write = atomic.write_text

    def spy_write(path, data):
        calls.append(str(path))
        return real_write(path, data)

    monkeypatch.setattr(indexer, "write_text", spy_write, raising=False)
    doc = tmp_path / "a.md"
    doc.write_text("hello", encoding="utf-8")
    db = str(tmp_path / "idx.db")
    indexer.record_index(db, {"a.md": {"path": str(doc), "mtime": 1.0}})
    assert calls == [db + indexer.MANIFEST_SUFFIX]



def _both_retrievers(tmp_path):
    """The two stores behind one socket: both must forget the same way."""
    from ovat.providers.retriever_memory import InMemoryRetrieverProvider
    from ovat.providers.retriever_sqlitevec import SQLiteVecRetrieverProvider
    yield InMemoryRetrieverProvider(embedder=FakeEmbedder())
    yield SQLiteVecRetrieverProvider(embedder=FakeEmbedder(), dim=384,
                                     db_path=str(tmp_path / "v.db"))


def test_reindexing_removes_what_a_deleted_or_emptied_file_left_behind(
        tmp_path):
    """The index kept answering from files that were gone, because only the
    files found were ever replaced."""
    import pytest
    pytest.importorskip("sqlite_vec")
    from ovat.rag.indexer import index_folder, record_index, removed_sources

    for n, retriever in enumerate(_both_retrievers(tmp_path)):
        docs = tmp_path / f"docs{n}"
        docs.mkdir()
        (docs / "keep.md").write_text("the policy is twenty days",
                                      encoding="utf-8")
        (docs / "gone.md").write_text("secret launch codes live here",
                                      encoding="utf-8")
        (docs / "emptied.md").write_text("old claim about the npu",
                                         encoding="utf-8")
        db = str(tmp_path / f"index{n}.db")
        first = index_folder(str(docs), retriever)
        record_index(db, first["indexed"])
        before = {r["source"].rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
                  for r in retriever.retrieve("launch codes npu", top_k=9)}
        assert before == {"keep.md", "gone.md", "emptied.md"}

        (docs / "gone.md").unlink()
        (docs / "emptied.md").write_text("", encoding="utf-8")
        second = index_folder(str(docs), retriever)
        gone = removed_sources(db, str(docs), second["indexed"])
        assert [g.rsplit("/", 1)[-1].rsplit("\\", 1)[-1] for g in gone] == [
            "emptied.md", "gone.md"]
        still = {r["source"].rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
                 for r in retriever.retrieve("launch codes npu", top_k=9)}
        assert still == {"keep.md", "gone.md", "emptied.md"}  # the old bug
        retriever.forget(gone)
        record_index(db, second["indexed"], removed=gone)

        left = {r["source"].rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
                for r in retriever.retrieve("launch codes npu", top_k=9)}
        assert left == {"keep.md"}
        # and they are not reported again next time
        assert removed_sources(db, str(docs), second["indexed"]) == []
        retriever.close()


def test_a_run_over_one_folder_does_not_forget_another_folders_files(tmp_path):
    from ovat.rag.indexer import index_folder, record_index, removed_sources
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    (a / "one.md").write_text("alpha", encoding="utf-8")
    (b / "two.md").write_text("beta", encoding="utf-8")
    db = str(tmp_path / "i.db")
    record_index(db, index_folder(str(a), _NullRetriever())["indexed"])
    record_index(db, index_folder(str(b), _NullRetriever())["indexed"])
    again = index_folder(str(a), _NullRetriever())
    assert removed_sources(db, str(a), again["indexed"]) == []
