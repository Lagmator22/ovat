"""What work on a real project needs from the tools: an overview, the end of a
log, and edits that work when they were nearly right."""
import os
import sys

import pytest


def test_the_agent_knows_the_machine_and_the_project(tmp_path):
    from ovat.agent.factory import compose_system_prompt
    from ovat.config.workflow import WorkflowConfig
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x")
    (tmp_path / "README.md").write_text("x")
    (tmp_path / ".env").write_text("SECRET=1")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/feat/one\n")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "z.js").write_text("x")
    on = WorkflowConfig(model={"name": "m"}, agent={
        "system_prompt": "Be good.", "project_context": True})
    prompt = compose_system_prompt(on, tmp_path)
    assert prompt.startswith("Be good.") and "on branch feat/one" in prompt
    assert "src/ (1)" in prompt and "README.md" in prompt
    assert ".env" not in prompt and "node_modules" not in prompt
    assert ("cmd.exe" in prompt) == (os.name == "nt")
    off = WorkflowConfig(model={"name": "m"}, agent={"system_prompt": "Be good."})
    assert compose_system_prompt(off, tmp_path) == "Be good."


def test_list_files(tmp_path):
    from ovat.tools.list_files import list_files_impl
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("x" * 2048)
    (tmp_path / "b.md").write_text("hi")
    (tmp_path / ".env").write_text("SECRET")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "c.py").write_text("x")
    assert str(list_files_impl(tmp_path)) == "b.md  (2 B)\npkg/a.py  (2 KB)"
    assert str(list_files_impl(tmp_path, pattern="*.py")) == "pkg/a.py  (2 KB)"
    assert "No files matching *.c" in str(list_files_impl(tmp_path, pattern="*.c"))
    for path, why in (("..", "outside the project"), ("gone", "not found"),
                      ("b.md", "is a file")):
        assert why in str(list_files_impl(tmp_path, path)), path
    for n in range(450):
        (tmp_path / "pkg" / f"f{n}.txt").write_text("")
    many = str(list_files_impl(tmp_path))
    assert "too many to list" in many and "pkg/  451 files" in many
    assert len(many) < 500


def test_the_end_of_a_long_log_is_kept(tmp_path):
    """The error is at the end; only the start used to be kept."""
    from ovat.tools.shell import MAX_OUTPUT_CHARS, shell_impl
    code = ("print('first line')\n"
            "for n in range(9000): print('step', n, 'é' * 5)\n"
            "print('ERROR: the reason')")
    script = tmp_path / "log.py"
    script.write_text(code, encoding="utf-8")
    env = "" if os.name == "nt" else "PYTHONIOENCODING=utf-8 "
    out = shell_impl(f'{env}"{sys.executable}" log.py', tmp_path)
    assert str(out).startswith("first line") and "ERROR: the reason" in str(out)
    assert "left out of the middle" in str(out) and "\ufffd" not in str(out)
    assert len(str(out)) < MAX_OUTPUT_CHARS + 500
    short = shell_impl(f'"{sys.executable}" -c "print(5)"', tmp_path)
    assert str(short).strip() == "5" and not short.display["truncated"]


CART = ("class Cart:\n    def __init__(self, items=[]):\n"
        "        self.items = items\n\n    def add(self, x):\n"
        "        self.items.append(x)\n")


@pytest.mark.parametrize("old, new", [
    # the line numbers of read_file came along
    ("     2→    def __init__(self, items=[]):\n     3→        self.items = items",
     "     2→    def __init__(self, items=None):\n"
     "     3→        self.items = items or []"),
    # only in the old text
    ("     2→    def __init__(self, items=[]):\n     3→        self.items = items",
     "    def __init__(self, items=None):\n        self.items = items or []"),
    # the indentation is off by the same amount everywhere
    ("def __init__(self, items=[]):\n    self.items = items",
     "def __init__(self, items=None):\n    self.items = items or []"),
    ("        def __init__(self, items=[]):\n            self.items = items\n",
     "        def __init__(self, items=None):\n"
     "            self.items = items or []\n")])
def test_an_edit_that_was_not_copied_exactly_is_still_understood(
        tmp_path, old, new):
    from ovat.tools.edit import edit_impl
    (tmp_path / "cart.py").write_text(CART)
    said = str(edit_impl("cart.py", old, new, tmp_path))
    assert "Edited cart.py" in said, said
    assert (tmp_path / "cart.py").read_text() == CART.replace(
        "items=[]", "items=None").replace("= items\n", "= items or []\n")


def test_an_edit_that_could_mean_two_places_is_not_guessed(tmp_path):
    from ovat.tools.edit import edit_impl
    text = "if a:\n    go()\nif b:\n        go()\n"
    (tmp_path / "a.py").write_text(text)
    for old in ("  go()  ", "if c:\n    go()", "\tgo()\n\tgo()"):
        said = str(edit_impl("a.py", old, "stop()", tmp_path))
        assert "was not found" in said, old
    # indentation that does not shift evenly is another text
    (tmp_path / "b.py").write_text("if a:\n    if b:\n        go()\n")
    assert "was not found" in str(edit_impl(
        "b.py", "if a:\nif b:\ngo()", "x", tmp_path))
    said = str(edit_impl("a.py", "if bb:\n  go(1)", "x", tmp_path))
    assert "may have changed since you read it. From line" in said and "go()" in said
    assert (tmp_path / "a.py").read_text() == text
    (tmp_path / ".env").write_text("TOKEN=hidden\n")
    assert "hidden" not in str(edit_impl(".env", "TOKEN=x", "TOKEN=y", tmp_path))


def test_an_edit_sent_twice_is_not_an_error(tmp_path):
    from ovat.tools.edit import edit_impl
    (tmp_path / "a.py").write_text("x = CODES[code]\n")
    args = ("a.py", "CODES[code]", "CODES.get(code, 0)", tmp_path)
    assert edit_impl(*args).startswith("Edited")
    again = edit_impl(*args)
    assert again.startswith("Nothing changed: a.py") and "most likely done" in again
    # An edit that removes text says nothing about what is there.
    assert edit_impl("a.py", "gone", "", tmp_path).startswith("Error:")
