# tests/test_coding_tools.py
"""Unit tests for coding tools (`read_file`, `write_file`, `edit`, `grep`, `shell`)."""
import os
import sys
import threading
import time

import pytest

from ovat.agent import factory
from ovat.agent.arg_models import args_model_from_schema, json_schema_for_tool
from ovat.agent.events import TOOL_ENDED, EventBus, observed
from ovat.agent.permissions import default_permission
from ovat.config.workflow import WorkflowConfig
from ovat.tools import grep as grep_tool
from ovat.tools.edit import edit_impl
from ovat.tools.grep import grep_impl
from ovat.tools.project import CODING_TOOLS, Shown
from ovat.tools.read_file import read_file_impl
from ovat.tools.shell import shell_impl
from ovat.tools.write_file import write_file_impl

NAMES = ["list_files", "read_file", "write_file", "edit", "grep", "shell"]


@pytest.fixture
def root(tmp_path):
    return tmp_path.resolve()


def _is_error(text):
    return str(text).startswith("Error:")


# ---- read_file ------------------------------------------------------------

def test_read_file_numbers_the_lines(root):
    (root / "a.txt").write_text("one\ntwo\nthree\n")
    out = read_file_impl("a.txt", root)
    assert "1\u2192one" in out and "3\u2192three" in out
    assert out.display["num_lines"] == 3 and out.display["total_lines"] == 3


def test_read_file_offset_and_limit_say_how_to_continue(root):
    (root / "a.txt").write_text("\n".join(f"l{i}" for i in range(1, 11)))
    out = read_file_impl("a.txt", root, offset=3, limit=2)
    assert "3\u2192l3" in out and "4\u2192l4" in out and "l5" not in out
    assert "offset 5" in out
    assert out.display["was_truncated"] is True


def test_read_file_past_the_end_and_empty_say_so(root):
    (root / "e.txt").write_text("")
    (root / "s.txt").write_text("x\n")
    assert "empty" in read_file_impl("e.txt", root)
    assert "shorter than the offset" in read_file_impl("s.txt", root, offset=9)


def test_read_file_refuses_binary_missing_and_folders(root):
    (root / "b.bin").write_bytes(b"\x00\x01\x02 data")
    (root / "d").mkdir()
    assert "binary" in read_file_impl("b.bin", root)
    assert "not found" in read_file_impl("nope.txt", root)
    assert "folder" in read_file_impl("d", root)
    assert all(_is_error(read_file_impl(p, root))
               for p in ("b.bin", "nope.txt", "d", ""))


def test_read_file_caps_a_huge_file_by_bytes(root):
    (root / "big.txt").write_text("".join("y" * 100 + "\n" for _ in range(2000)))
    out = read_file_impl("big.txt", root)
    assert len(out.encode()) < 70_000
    assert out.display["was_truncated"] is True and "offset" in out


# ---- the project fence ----------------------------------------------------

@pytest.mark.parametrize("tool", ["read", "write", "edit", "grep"])
def test_paths_outside_the_project_are_refused(root, tmp_path_factory, tool):
    project = root / "proj"
    project.mkdir()
    other = tmp_path_factory.mktemp("elsewhere").resolve()
    (other / "secret.txt").write_text("hush")
    target = str(other / "secret.txt")
    out = {
        "read": lambda: read_file_impl(target, project),
        "write": lambda: write_file_impl(target, "x", project),
        "edit": lambda: edit_impl(target, "hush", "no", project),
        "grep": lambda: grep_impl("hush", project, str(other)),
    }[tool]()
    assert _is_error(out) and "outside the project folder" in out
    assert (other / "secret.txt").read_text() == "hush"


def test_dot_dot_is_refused_and_inside_absolute_paths_work(root):
    project = root / "proj"
    project.mkdir()
    (root / "up.txt").write_text("up")
    (project / "in.txt").write_text("in")
    assert "outside the project" in read_file_impl("../up.txt", project)
    assert "1\u2192in" in read_file_impl(str(project / "in.txt"), project)


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on "
                                            "Windows runners")
def test_a_symlink_that_leaves_the_project_is_refused(root, tmp_path_factory):
    project = root / "proj"
    project.mkdir()
    other = tmp_path_factory.mktemp("elsewhere").resolve()
    (other / "secret.txt").write_text("hush")
    (project / "link").symlink_to(other)
    assert "outside the project" in read_file_impl("link/secret.txt", project)
    assert "outside the project" in write_file_impl("link/new.txt", "x",
                                                    project)
    assert not (other / "new.txt").exists()


def test_a_native_style_path_works_on_this_platform(root):
    # On Windows this is C:\...\a.txt with backslashes, the form a user
    # pastes; elsewhere it is the ordinary absolute path.
    (root / "a.txt").write_text("hi")
    native = str(root / "a.txt")
    if os.name == "nt":
        assert "\\" in native
    assert "1\u2192hi" in read_file_impl(native, root)


# ---- write_file -----------------------------------------------------------

def test_write_file_creates_parents_and_reports_created(root):
    out = write_file_impl("new/deep/a.txt", "hello", root)
    assert (root / "new" / "deep" / "a.txt").read_text() == "hello"
    assert out.startswith("Created") and out.display["file_existed"] is False


def test_write_file_overwrites_and_keeps_the_old_text_for_the_diff(root):
    (root / "a.txt").write_text("old")
    out = write_file_impl("a.txt", "new", root)
    assert (root / "a.txt").read_text() == "new"
    assert out.startswith("Overwrote")
    assert out.display["previous_content"] == "old"
    assert out.display["file_existed"] is True


def test_write_file_refuses_a_folder_and_too_much(root):
    (root / "d").mkdir()
    assert _is_error(write_file_impl("d", "x", root))
    assert "limit" in write_file_impl("big.txt", "x" * 70_000, root)
    assert not (root / "big.txt").exists()


# ---- edit -----------------------------------------------------------------

def test_edit_replaces_once_and_reports_the_diff_occurrence(root):
    (root / "a.py").write_text("a = 1\nb = 2\nc = 3\n")
    out = edit_impl("a.py", "b = 2", "b = 20", root)
    assert (root / "a.py").read_text() == "a = 1\nb = 20\nc = 3\n"
    assert out.display["occurrences"] == [
        {"start_line": 2, "old_text": "b = 2", "new_text": "b = 20"}]


def test_edit_shows_whole_lines_around_a_partial_match(root):
    (root / "a.py").write_text("x = foo(1)\n")
    out = edit_impl("a.py", "foo", "bar", root)
    assert out.display["occurrences"][0] == {
        "start_line": 1, "old_text": "x = foo(1)", "new_text": "x = bar(1)"}


def test_edit_matches_a_windows_file_and_keeps_its_line_endings(root):
    """read_file shows a CRLF file as plain lines, so the model copies them
    with \n. A multi-line old_string never matched the raw \r\n text: on a
    Windows checkout every multi-line edit said "not found"."""
    (root / "w.py").write_bytes(b"a = 1\r\nb = 2\r\nc = 3\r\n")
    out = edit_impl("w.py", "a = 1\nb = 2", "a = 10\nb = 20", root)
    assert not _is_error(out), out
    assert (root / "w.py").read_bytes() == b"a = 10\r\nb = 20\r\nc = 3\r\n"
    assert out.display["occurrences"] == [
        {"start_line": 1, "old_text": "a = 1\nb = 2",
         "new_text": "a = 10\nb = 20"}]


def test_edit_not_found_and_ambiguous_leave_the_file_alone(root):
    (root / "a.txt").write_text("x\nx\n")
    missing = edit_impl("a.txt", "zzz", "y", root)
    assert _is_error(missing) and "not found" in missing
    ambiguous = edit_impl("a.txt", "x", "y", root)
    assert _is_error(ambiguous) and "2 matches" in ambiguous
    assert "replace_all" in ambiguous
    assert (root / "a.txt").read_text() == "x\nx\n"


def test_edit_replace_all_changes_every_occurrence(root):
    (root / "a.txt").write_text("x\nmid\nx\n")
    out = edit_impl("a.txt", "x", "y", root, replace_all=True)
    assert (root / "a.txt").read_text() == "y\nmid\ny\n"
    assert [o["start_line"] for o in out.display["occurrences"]] == [1, 3]


def test_edit_input_checks(root):
    (root / "a.txt").write_text("x")
    assert "cannot be empty" in edit_impl("a.txt", "", "y", root)
    assert "identical" in edit_impl("a.txt", "x", "x", root)
    assert "does not exist" in edit_impl("nope.txt", "x", "y", root)


def test_edit_keeps_crlf_line_endings(root):
    (root / "w.txt").write_bytes(b"a\r\nb\r\n")
    edit_impl("w.txt", "a", "z", root)
    assert (root / "w.txt").read_bytes() == b"z\r\nb\r\n"


def test_edit_refuses_a_file_that_is_not_text(root):
    (root / "b.bin").write_bytes(b"\xff\xfe\x00\x80")
    assert "not valid UTF-8" in edit_impl("b.bin", "a", "b", root)


# ---- grep -----------------------------------------------------------------

def _tree(root):
    (root / "src").mkdir()
    (root / "src" / "a.py").write_text("import os\nneedle = 1\n")
    (root / "src" / "b.txt").write_text("a Needle here\n")
    for skipped in (".git", ".venv", "node_modules", "__pycache__"):
        (root / skipped).mkdir()
        (root / skipped / "x.py").write_text("needle = 'hidden'\n")
    (root / "bin.dat").write_bytes(b"\x00needle\x00")


def _grep_both_ways(monkeypatch, *args, **kwargs):
    """The same search with ripgrep (if installed) and without it."""
    results = {}
    if grep_tool.shutil.which("rg"):
        results["rg"] = grep_impl(*args, **kwargs)
    monkeypatch.setattr(grep_tool.shutil, "which", lambda name: None)
    results["python"] = grep_impl(*args, **kwargs)
    return results


def test_grep_finds_matches_and_skips_noise_with_or_without_rg(
        root, monkeypatch):
    _tree(root)
    for how, out in _grep_both_ways(monkeypatch, "needle", root).items():
        lines = sorted(str(out).split("\n\n")[0].splitlines())
        assert lines == ["src/a.py:2:needle = 1",
                         "src/b.txt:1:a Needle here"], how
        assert out.display["match_count"] == 2
        assert out.display["parsed_matches"][0]["line"] in (1, 2)


def test_grep_glob_and_smart_case(root, monkeypatch):
    _tree(root)
    for how, out in _grep_both_ways(monkeypatch, "Needle", root,
                                    glob="*.py").items():
        assert "No matches" in out, how         # capital N: case matters
    for how, out in _grep_both_ways(monkeypatch, "needle", root,
                                    glob="*.txt").items():
        assert str(out).strip() == "src/b.txt:1:a Needle here", how


def test_grep_caps_the_matches(root, monkeypatch):
    (root / "many.txt").write_text("hit\n" * 50)
    for how, out in _grep_both_ways(monkeypatch, "hit", root,
                                    max_matches=5).items():
        assert out.display["match_count"] == 5, how
        assert out.display["was_truncated"] is True, how
        assert "narrow the pattern" in out


def test_grep_bad_input_is_a_sentence(root):
    assert "empty" in grep_impl("  ", root)
    assert "not a valid regex" in grep_impl("(", root)
    assert "does not exist" in grep_impl("x", root, path="nope")


def test_grep_searches_one_file(root, monkeypatch):
    _tree(root)
    for how, out in _grep_both_ways(monkeypatch, "needle", root,
                                    path="src/a.py").items():
        assert str(out).strip() == "src/a.py:2:needle = 1", how


# ---- shell ----------------------------------------------------------------

def _py(code):
    # Quoted for both cmd.exe and sh: the code has no quotes of its own.
    return f'"{sys.executable}" -c "{code}"'


def test_shell_returns_stdout_stderr_and_exit_code(root):
    out = shell_impl(_py("import sys; print('out'); "
                         "print('err', file=sys.stderr)"), root)
    assert not _is_error(out)
    assert "out" in out and "err" in out
    assert out.display["stdout"].strip() == "out"
    assert out.display["stderr"].strip() == "err"
    assert out.display["exit_code"] == 0


def test_shell_runs_in_the_project_folder(root):
    out = shell_impl(_py("import os; print(os.getcwd())"), root)
    assert os.path.samefile(out.display["stdout"].strip(), root)


def test_shell_a_failing_command_reports_its_exit_code(root):
    out = shell_impl(_py("import sys; print('boom'); sys.exit(3)"), root)
    assert _is_error(out) and "code 3" in out and "boom" in out
    assert out.display["exit_code"] == 3 and out.display["failed"]


def test_shell_stdin_is_closed_so_a_prompt_does_not_hang(root):
    out = shell_impl(_py("import sys; print(repr(sys.stdin.read()))"), root,
                     timeout=30)
    assert "''" in out


def test_shell_caps_a_flood_of_output(root):
    out = shell_impl(_py("print('x' * 200000)"), root, timeout=30)
    assert out.display["truncated"] is True
    assert len(out.display["stdout"]) <= 30_000


def test_shell_timeout_kills_the_command_and_its_children(root):
    marker = root / "alive.txt"
    # The shell starts a python that sleeps then writes the marker. If only
    # the shell died, the grandchild would survive and write it.
    child = ("import time; time.sleep(3); "
             f"open(r'{marker}', 'w').write('x')")
    started = time.monotonic()
    # "&& echo" stops sh from exec-ing python directly: python must be a
    # CHILD of the shell, or killing the shell would kill it by accident.
    out = shell_impl(f'"{sys.executable}" -c "{child}" && echo done', root,
                     timeout=1)
    assert _is_error(out) and "timed out after 1 s" in out
    assert time.monotonic() - started < 2.9
    time.sleep(3.5)
    assert not marker.exists()


def test_shell_cancel_kills_the_command(root):
    stop = threading.Event()
    threading.Timer(0.5, stop.set).start()
    started = time.monotonic()
    out = shell_impl(_py("import time; time.sleep(30)"), root, timeout=60,
                     stop=stop)
    assert time.monotonic() - started < 10
    assert out == "Error: cancelled by the caller."


def test_shell_already_cancelled_does_not_start(root):
    stop = threading.Event()
    stop.set()
    assert shell_impl("echo hi", root, stop=stop).startswith("Error:")


def test_shell_timeout_is_clamped(root):
    # A huge timeout is accepted and clamped, a bogus one falls back.
    assert not _is_error(shell_impl(_py("print(1)"), root, timeout=99999))
    assert not _is_error(shell_impl(_py("print(1)"), root, timeout="soon"))
    assert "empty" in shell_impl("  ", root)


# ---- wiring: schemas, arg models, permissions, the factory ---------------

def _cfg(tools, **extra):
    return WorkflowConfig(model={"name": "m"}, tools=tools, **extra)


def test_the_five_tools_validate_as_builtins_and_build(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tools = factory.build_tools(_cfg([{"name": n} for n in NAMES]))
    assert list(tools) == NAMES
    assert all(t["kind"] == "builtin" for t in tools.values())
    assert set(NAMES) == set(CODING_TOOLS)


@pytest.mark.parametrize("name", NAMES)
def test_every_engine_can_derive_arguments_from_the_schema(name):
    schema = factory.BUILTIN_TOOL_SCHEMAS[name]
    assert schema["function"]["name"] == name
    model = args_model_from_schema(name, schema)
    required = schema["function"]["parameters"]["required"]
    assert all(model.model_fields[r].is_required() for r in required)
    raw = json_schema_for_tool(schema)
    assert raw["type"] == "object" and set(required) <= set(raw["properties"])


def test_args_models_accept_the_model_calling_with_only_required_fields():
    for name in NAMES:
        schema = factory.BUILTIN_TOOL_SCHEMAS[name]
        model = args_model_from_schema(name, schema)
        needed = {r: "x" for r in schema["function"]["parameters"]["required"]}
        assert model(**needed)


def test_default_permissions_ask_for_the_three_that_change_things():
    assert default_permission("builtin", None, "read_file") == "allow"
    assert default_permission("builtin", None, "grep") == "allow"
    assert default_permission("builtin", None, "list_files") == "allow"
    for name in ("write_file", "edit", "shell"):
        assert default_permission("builtin", None, name) == "ask"
    # Callers that do not pass a name, and other kinds, are as before.
    assert default_permission("builtin") == "allow"
    assert default_permission("mcp_stdio", None, "shell") == "allow"


def test_the_factory_applies_the_defaults_and_a_workflow_can_override(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tools = factory.build_tools(_cfg([
        {"name": "read_file"}, {"name": "edit"},
        {"name": "shell", "permission": "allow"},
        {"name": "write_file", "permission": "deny"}]))
    assert {n: t["permission"] for n, t in tools.items()} == {
        "read_file": "allow", "edit": "ask", "shell": "allow",
        "write_file": "deny"}


def test_headless_ask_is_a_refusal_and_nothing_is_written(tmp_path,
                                                          monkeypatch):
    monkeypatch.chdir(tmp_path)
    bus = EventBus()
    tools = factory.observe_tools(
        factory.build_tools(_cfg([{"name": "write_file"}, {"name": "shell"}]),
                            events=bus), bus)
    refused = tools["write_file"]["function"](file_path="a.txt", content="x")
    assert "needs a person's approval" in refused
    assert not (tmp_path / "a.txt").exists()
    assert "needs a person's approval" in tools["shell"]["function"](
        command="echo hi")
    bus.approver = lambda name, args, reason: True
    assert tools["write_file"]["function"](file_path="a.txt", content="x")
    assert (tmp_path / "a.txt").read_text() == "x"


def test_the_project_folder_is_the_working_directory_at_build_time(
        tmp_path, monkeypatch):
    (tmp_path / "proj").mkdir()
    (tmp_path / "proj" / "f.txt").write_text("in")
    (tmp_path / "f.txt").write_text("out")
    monkeypatch.chdir(tmp_path / "proj")
    tools = factory.build_tools(_cfg([{"name": "read_file"}]))
    monkeypatch.chdir(tmp_path)           # moving later changes nothing
    assert "1\u2192in" in tools["read_file"]["function"](file_path="f.txt")


def test_cancelling_the_bus_kills_a_running_shell_command(tmp_path,
                                                          monkeypatch):
    monkeypatch.chdir(tmp_path)
    bus = EventBus()
    tools = factory.build_tools(
        _cfg([{"name": "shell", "permission": "allow"}]), events=bus)
    threading.Timer(0.5, bus.stop.set).start()
    started = time.monotonic()
    out = tools["shell"]["function"](
        command=_py("import time; time.sleep(30)"), timeout=60)
    assert time.monotonic() - started < 10
    assert out.startswith("Error:")


def test_observed_reports_the_display_and_marks_failures():
    bus = EventBus()
    seen = []
    bus.subscribe(lambda e: seen.append(e) if e.type == TOOL_ENDED else None)
    good = observed("t", lambda: Shown("fine", {"kind": "x", "n": 1}), bus)
    bad = observed("t", lambda: Shown("Error: no", {"failed": True}), bus)
    plain = observed("t", lambda: "plain", bus)
    assert good() == "fine" and isinstance(good(), str)
    bad()
    plain()
    ok, _, failed, none = seen
    assert ok.data["display"] == {"kind": "x", "n": 1}
    assert failed.data["status"] == "error"
    assert "display" not in none.data and none.data["status"] == "ok"


def test_a_native_agent_edits_a_file_through_the_loop(tmp_path, monkeypatch):
    """The loop end to end: model asks for edit, the file changes."""
    from tests.conftest import FakeLLMProvider, make_tool_call, reply
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.txt").write_text("hello world")
    bus = EventBus()
    bus.approver = lambda name, args, reason: True
    tools = factory.observe_tools(
        factory.build_tools(_cfg([{"name": "edit"}]), events=bus), bus)
    from ovat.agent.loop import AgentLoop
    llm = FakeLLMProvider([
        reply("tool_calls", tool_calls=[make_tool_call("1", "edit", {
            "file_path": "a.txt", "old_string": "world",
            "new_string": "there"})]),
        reply("stop", content="done")])
    agent = AgentLoop(llm=llm, tools=tools, engine_name="native",
                      stop=bus.stop, events=bus)
    assert agent.run("fix it") == "done"
    assert (tmp_path / "a.txt").read_text() == "hello there"
    sent = str(llm.calls[1]["messages"])
    assert "replaced 1 occurrence" in sent


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on "
                                            "Windows runners")
def test_grep_does_not_read_a_symlinked_file_that_leaves_the_project(
        root, tmp_path_factory, monkeypatch):
    """The Python fallback walks the folder itself; a symlinked FILE inside
    the project that points out of it must not be opened."""
    import ovat.tools.grep as grep_module
    monkeypatch.setattr(grep_module.shutil, "which", lambda name: None)
    project = root / "proj"
    project.mkdir()
    other = tmp_path_factory.mktemp("elsewhere").resolve()
    (other / "id_rsa").write_text("PRIVATE KEY hush")
    (project / "notes.txt").write_text("nothing here")
    (project / "key").symlink_to(other / "id_rsa")
    assert "PRIVATE KEY" not in grep_impl("hush", project)


# ---- review finding: a failed write must not destroy the old file --------

def test_write_file_keeps_the_old_file_when_the_write_fails(root, monkeypatch):
    target = root / "a.txt"
    target.write_text("old text", encoding="utf-8")

    def boom(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr("ovat.agentic.atomic.os.replace", boom)
    out = write_file_impl("a.txt", "new text", root)
    assert _is_error(out)
    assert target.read_text(encoding="utf-8") == "old text"
    assert [p.name for p in root.iterdir()] == ["a.txt"]      # no temp left


def test_edit_keeps_the_old_file_when_the_write_fails(root, monkeypatch):
    target = root / "a.txt"
    target.write_text("one\ntwo\n", encoding="utf-8")

    def boom(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr("ovat.agentic.atomic.os.replace", boom)
    assert _is_error(edit_impl("a.txt", "two", "three", root=root))
    assert target.read_text(encoding="utf-8") == "one\ntwo\n"


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_an_edited_file_keeps_its_mode(root):
    target = root / "run.sh"
    target.write_text("echo a\n", encoding="utf-8")
    target.chmod(0o755)
    edit_impl("run.sh", "a", "b", root=root)
    assert target.stat().st_mode & 0o777 == 0o755


def test_sensitive_files_require_explicit_approval_even_when_tool_is_allowed(
        root):
    from ovat.agent.permissions import ApprovalBroker, ONCE, SESSION
    from ovat.tools.project import is_sensitive_path

    for p in (".env", ".env.local", "sub/.env.prod", ".git/config",
              ".git/hooks/pre-commit", ".ovat/permissions.json",
              "workflow.yml", "workflow.yaml"):
        assert is_sensitive_path(p) is True, p
    for p in ("src/main.py", ".env.example", "README.md"):
        assert is_sensitive_path(p) is False, p

    bus = EventBus()
    prompts = []

    def on_req(req):
        prompts.append((req.tool, req.arguments.get("file_path"), req.reason))
        # Try granting SESSION on a sensitive write; it must not bypass the next
        # sensitive file check.
        broker.resolve(req.id, SESSION if len(prompts) == 1 else ONCE)

    broker = ApprovalBroker(on_request=on_req, always=["write_file", "edit"])
    bus.approver = broker

    write_fn = observed(
        "write_file",
        lambda file_path, content: f"wrote {file_path}",
        bus,
        permission="allow",
    )
    read_fn = observed(
        "read_file",
        lambda file_path: f"read {file_path}",
        bus,
        permission="allow",
    )

    # Normal files do not prompt when permission is allow / in always_allow
    assert write_fn(file_path="src/app.py", content="ok") == "wrote src/app.py"
    assert read_fn(file_path="workflow.yml") == "read workflow.yml"
    assert prompts == []

    # Writing .env or .git/hooks/pre-commit or workflow.yml prompts every time
    assert write_fn(file_path=".env", content="SECRET=1") == "wrote .env"
    assert write_fn(file_path=".git/hooks/pre-commit", content="x") == (
        "wrote .git/hooks/pre-commit"
    )
    assert write_fn(file_path="workflow.yml", content="x") == (
        "wrote workflow.yml"
    )
    assert len(prompts) == 3

    # Reading .env also prompts
    assert read_fn(file_path=".env.local") == "read .env.local"
    assert len(prompts) == 4


def test_a_service_on_this_machine_asks_every_time_even_when_web_fetch_is_granted():
    """A page the model read could send it to OVMS or a dev server under the
    grant a person gave for web pages. Loopback is a question of its own."""
    from ovat.agent.permissions import ApprovalBroker, ONCE, SESSION

    bus = EventBus()
    prompts = []

    def on_req(req):
        prompts.append((req.arguments["url"], req.reason))
        broker.resolve(req.id, SESSION if len(prompts) == 1 else ONCE)

    broker = ApprovalBroker(on_request=on_req, always=["web_fetch"])
    bus.approver = broker
    fetch = observed("web_fetch", lambda url: f"got {url}", bus,
                     permission="allow")

    assert fetch(url="https://example.com/a") == "got https://example.com/a"
    assert prompts == []                           # the grant covers the web
    for url in ("http://localhost:8000/v3/models", "http://127.0.0.1:9/x",
                "http://[::1]:5/y",
                # the ways the fetch itself still reaches localhost
                "localhost:8000/v1/config", "//localhost:8000/x",
                "///localhost/x", "\u00a0http://localhost:8000/",
                "  http://LOCALHOST:8000/", "http://user@localhost:8/",
                "http://[::ffff:127.0.0.1]:8/", "http://localhost./x",
                "http://app.localhost:3000/"):
        assert fetch(url=url) == f"got {url}"
    assert len(prompts) == 12                      # a SESSION answer kept nothing
    assert all(r.startswith("fetching from this machine") for _, r in prompts)
    assert "localhost.example.com" not in "".join(u for u, _ in prompts)
    fetch(url="http://localhost.example.com/")     # not this machine
    assert len(prompts) == 12


def test_a_local_fetch_with_nobody_to_ask_is_refused():
    bus = EventBus()
    fetch = observed("web_fetch", lambda url: "got it", bus,
                     permission="allow")
    assert fetch(url="https://example.com") == "got it"
    refused = fetch(url="http://localhost:8000/v1/config")
    assert refused.startswith("Error:") and "approval" in refused


def test_ripgrep_command_passes_no_config_and_no_follow(root, monkeypatch):
    import io
    seen_cmd = []

    class FakeProc:
        def __init__(self, cmd, **kwargs):
            seen_cmd.extend(cmd)
            self.stdout = io.BytesIO(b"a.py:1:needle\n")
            self.stderr = io.BytesIO(b"")

        def kill(self):
            pass

        def wait(self):
            return 0

    (root / "a.py").write_text("needle\n")
    monkeypatch.setattr(grep_tool.shutil, "which", lambda name: "/usr/bin/rg")
    monkeypatch.setattr(
        grep_tool.subprocess,
        "Popen",
        lambda cmd, **kw: FakeProc(cmd, **kw),
    )
    grep_impl("needle", root)
    assert "--no-config" in seen_cmd
    assert "--no-follow" in seen_cmd



def test_the_ripgrep_branch_drops_secret_files_even_without_ripgrep(
        root, monkeypatch):
    """The ripgrep branch has its own secret-file filter, and the tests above
    only reach it on a machine that has ripgrep. Where it is missing, that
    filter could be deleted with every test still green. This one feeds the branch
    ripgrep's own output format (path, NUL, line:text) through a fake."""
    import io

    class FakeProc:
        def __init__(self, cmd, **kwargs):
            self.stdout = io.BytesIO(
                b".env\x001:TOKEN=hush1\n"
                b"./.env.local\x001:TOKEN=hush2\n"
                b".ovat/audit.jsonl\x004:TOKEN=hush3\n"
                b"src/a.py\x003:TOKEN=fine\n")
            self.stderr = io.BytesIO(b"")

        def kill(self):
            pass

        def wait(self):
            return 0

    monkeypatch.setattr(grep_tool.shutil, "which", lambda name: "/usr/bin/rg")
    monkeypatch.setattr(grep_tool.subprocess, "Popen",
                        lambda cmd, **kw: FakeProc(cmd, **kw))
    out = str(grep_impl("TOKEN", root))
    assert "src/a.py:3:TOKEN=fine" in out
    for secret in ("hush1", "hush2", "hush3"):
        assert secret not in out, secret


# ---- grep and symlinks must not get around the sensitive-file gate --------

def test_grep_does_not_search_secret_files_with_or_without_rg(
        root, monkeypatch):
    """read_file asks before opening .env or .ovat/*; grep is allowed by
    default, so it must not return their contents either."""
    (root / ".env").write_text("TOKEN=hush1\n")
    (root / ".env.local").write_text("TOKEN=hush2\n")
    (root / ".envrc").write_text("export TOKEN=hush3\n")
    (root / ".ovat").mkdir()
    (root / ".ovat" / "audit.jsonl").write_text('{"token": "hush4"}\n')
    (root / ".env.example").write_text("TOKEN=hush_example\n")
    for how, out in _grep_both_ways(monkeypatch, "hush", root).items():
        for secret in ("hush1", "hush2", "hush3", "hush4"):
            assert secret not in str(out), (how, secret)
    # the python walk sees hidden files; the example file is not a secret.
    assert ".env.example:1:" in str(grep_impl("hush", root))
    for how, out in _grep_both_ways(monkeypatch, "hush", root,
                                    path=".env").items():
        assert "hush1" not in str(out), how


@pytest.mark.skipif(os.name == "nt", reason="':' is not allowed in a name")
def test_a_colon_in_a_folder_name_does_not_hide_a_secret_file(
        root, monkeypatch):
    (root / "a:b").mkdir()
    (root / "a:b" / ".env").write_text("TOKEN=hush5\n")
    for how, out in _grep_both_ways(monkeypatch, "TOKEN", root,
                                    path="a:b/.env").items():
        assert "hush5" not in str(out), how


def test_a_symlink_to_a_secret_file_is_still_sensitive(root, monkeypatch):
    """The gate looks at where the path leads, not only at its name."""
    from ovat.tools.project import is_sensitive_path
    monkeypatch.chdir(root)
    (root / ".env").write_text("TOKEN=hush\n")
    (root / "notes.txt").symlink_to(root / ".env")
    (root / "docs").mkdir()
    (root / "docs" / "hooks").symlink_to(root / ".git", target_is_directory=True)
    assert is_sensitive_path("notes.txt", for_read=True) is True
    assert is_sensitive_path("docs/hooks/pre-commit") is True
    assert is_sensitive_path("README.md", for_read=True) is False


def test_windows_trailing_dots_and_spaces_do_not_hide_a_secret_file():
    """Windows drops trailing dots and spaces when it opens a file, so
    ".env " and ".git./config" name the real files there."""
    from ovat.tools.project import is_sensitive_path
    for p in (".env ", ".env.", ".git./config", ".ovat /x.json", "workflow.yml.",
              ".env::$DATA", "sub/.env:stream"):
        assert is_sensitive_path(p) is True, p


def test_output_cut_inside_a_character_keeps_the_rest_readable(monkeypatch):
    """The cap can fall inside a character. The whole text was then read as
    the console's code page, which on Windows made every accent noise."""
    from ovat.tools import shell
    monkeypatch.setattr(shell.locale, "getpreferredencoding",
                        lambda *a: "cp1252")
    data = "déjà vu, café".encode()
    assert shell._decode(data[:-1]) == "déjà vu, caf"
    assert shell._decode(b"caf\xe9 ok") == "café ok"      # really cp1252


def test_live_output_does_not_split_a_character_between_two_reads():
    import os
    import threading

    from ovat.cli.shell import iter_display_lines
    read, write = os.pipe()

    def feed():
        data = "prix: 5 €\n".encode()
        for byte in data:                  # one byte per read, the worst case
            os.write(write, bytes([byte]))
            time.sleep(0.005)
        os.close(write)

    threading.Thread(target=feed, daemon=True).start()
    with os.fdopen(read, "rb", buffering=0) as stream:
        assert list(iter_display_lines(stream)) == ["prix: 5 €"]


# ---- lines that stand for code -------------------------------------------------

@pytest.mark.parametrize("line", [
    "// ... (rest of the file)", "        // ... rest of the code",
    "# ... existing code ...", "/* ... other functions ... */",
    "<!-- rest of the page unchanged -->", "... rest of the function",
    "# (rest of the file remains unchanged)", "-- ... remaining columns",
    "// … existing imports"])
def test_an_edit_may_not_replace_code_with_a_line_that_stands_for_it(
        tmp_path, line):
    """Gemma 4 E4B, asked for one more feature, left such a line in a working
    game: everything it stood for was gone."""
    from ovat.tools.edit import edit_impl
    from ovat.tools.write_file import write_file_impl
    game = tmp_path / "game.js"
    code = "function a() {\n  return 1;\n}\nfunction b() {\n  return 2;\n}\n"
    game.write_text(code)
    said = str(edit_impl("game.js", "  return 1;\n}", f"  return 3;\n}}\n{line}",
                         tmp_path))
    assert "nothing was changed" in said and line.strip() in said
    said = str(write_file_impl("game.js", f"function a() {{}}\n{line}\n",
                               tmp_path))
    assert "nothing was changed" in said and "send all of it" in said
    assert game.read_text() == code
    # a line that was there before is not the model's doing
    game.write_text(code + line + "\n")
    assert "Edited" in str(edit_impl("game.js", "return 2;", "return 4;", tmp_path))
    assert "Overwrote" in str(write_file_impl("game.js", line + "\n", tmp_path))


@pytest.mark.parametrize("line", [
    "# the other branch handles errors", "// existing users keep their id",
    "print('... rest of the story')", "x = [...]  # the remaining items",
    "def f(*args): ...", "    ...", "# ...", "// Loading...",
    "#include <rest.h>", "const rest = {...existing};", "<!-- footer -->"])
def test_ordinary_code_is_not_taken_for_a_stand_in(tmp_path, line):
    from ovat.tools.write_file import write_file_impl
    assert "Created" in str(write_file_impl("a.py", line + "\n", tmp_path)), line
    assert "Created" in str(write_file_impl(
        "a.md", "// ... rest of the file\n", tmp_path))


def test_an_edit_shows_the_model_what_the_place_reads_now(tmp_path):
    from ovat.tools.edit import edit_impl
    cart = tmp_path / "cart.py"
    cart.write_text("class Cart:\n    def __init__(self, items=[]):\n"
                    "        self.items = items\n\n    def add(self):\n"
                    + "        pass\n" * 200)
    said = str(edit_impl(
        "cart.py", "    def __init__(self, items=[]):\n",
        "    def __init__(self, items=None):\n        self.items = items or []\n",
        tmp_path))
    assert "3→        self.items = items or []" in said
    assert "4→        self.items = items\n" in said     # the line left behind
    assert len(said.splitlines()) < 15
    said = str(edit_impl("cart.py", "        pass\n" * 200,
                         "        return 1\n" * 300, tmp_path))
    assert len(said.splitlines()) < 65 and "       ..." in said


def test_editing_a_secret_file_does_not_show_the_lines_next_to_it(tmp_path):
    """Reading .env asks the person first; an approved edit is not a read."""
    from ovat.tools.edit import edit_impl
    (tmp_path / ".env").write_text("KEY=very-secret\nDEBUG=0\nTOKEN=hidden\n")
    said = str(edit_impl(".env", "DEBUG=0", "DEBUG=1", tmp_path))
    assert said == "Edited .env: replaced 1 occurrence."
    if os.name != "nt":                         # nor under another name
        (tmp_path / "notes.txt").symlink_to(tmp_path / ".env")
        said = str(edit_impl("notes.txt", "DEBUG=1", "DEBUG=2", tmp_path))
        assert "secret" not in said and "hidden" not in said
