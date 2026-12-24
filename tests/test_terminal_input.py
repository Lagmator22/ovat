"""What the terminal sends, before the app sees a key.

The other TUI tests press keys inside the app and never pass here, so an Esc
that this layer swallowed went unnoticed until somebody used a real terminal.
"""
import time

import pytest

pytest.importorskip("textual")

from textual import events  # noqa: E402

from ovat.tui.vibe.cli.textual_ui.terminal_input_filter import (  # noqa: E402
    FilteringXTermParser)


def _wait(parser, seconds=0.6):
    """What the drivers do while no input comes."""
    out, end = [], time.monotonic() + seconds
    while time.monotonic() < end:
        out += parser.tick()
        time.sleep(0.01)
    return out


def _keys(messages):
    return [m.key for m in messages if isinstance(m, events.Key)]


def test_one_press_of_esc_arrives_without_another_key():
    parser = FilteringXTermParser()
    for _ in range(2):                      # and it is not a one-time thing
        assert _keys(parser.feed("\x1b")) == []
        started = time.monotonic()
        while not (got := _keys(parser.tick())):
            assert time.monotonic() - started < 2, "Esc never came"
            time.sleep(0.01)
        assert got == ["escape"]
        assert _wait(parser, 0.3) == []     # once, not twice


def test_typing_and_then_esc_keeps_both():
    parser = FilteringXTermParser()
    assert _keys(parser.feed("ab\x1b")) == ["a", "b"]
    assert _keys(_wait(parser)) == ["escape"]


def test_a_key_sequence_cut_after_esc_is_still_one_key():
    parser = FilteringXTermParser()
    assert _keys(parser.feed("\x1b")) == []
    assert _keys(parser.feed("[A")) == ["up"]
    assert _wait(parser, 0.3) == []


@pytest.mark.parametrize("cut", range(1, 24))
def test_a_colour_report_cut_in_two_is_never_typed_into_the_prompt(cut):
    """What the holding back is for; it has to keep working."""
    parser = FilteringXTermParser()
    report = "\x1b]11;rgb:1e1e/1e1e/1e1e\x07"
    got = list(parser.feed(report[:cut])) + list(parser.feed(report[cut:]))
    assert _keys(got + _wait(parser, 0.25)) == []
    assert _keys(parser.feed("x")) == ["x"]
