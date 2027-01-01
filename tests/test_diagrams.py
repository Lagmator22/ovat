"""The diagrams and charts, and the images the docs point at.

Every flowchart under docs/assets/diagrams/ is written by
scripts/gen_agent_diagrams.py from one spec, and the charts by
scripts/gen_charts.py. If someone edits an SVG by hand, or edits the spec and
forgets to run the script, the committed file no longer says what the spec
says; this test fails then.
"""
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DIAGRAM_DIR = ROOT / "docs" / "assets" / "diagrams"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen = _script("gen_agent_diagrams")
charts = _script("gen_charts")


@pytest.mark.parametrize("diagram", gen.DIAGRAMS, ids=lambda d: d["id"])
def test_the_committed_svg_is_what_the_script_writes(diagram):
    path = DIAGRAM_DIR / f"{diagram['id']}.svg"
    assert path.read_text(encoding="utf-8") == gen.build_svg(diagram), (
        f"{path.name} is stale: run python scripts/gen_agent_diagrams.py")


@pytest.mark.parametrize("name", charts.CHARTS)
def test_the_committed_chart_is_what_the_script_writes(name):
    path = DIAGRAM_DIR / f"{name}.svg"
    assert path.read_text(encoding="utf-8") == charts.CHARTS[name](), (
        f"{path.name} is stale: run python scripts/gen_charts.py")


def test_no_diagram_is_left_without_a_script():
    written = {d["id"] for d in gen.DIAGRAMS} | set(charts.CHARTS)
    assert {p.stem for p in DIAGRAM_DIR.glob("*.svg")} == written


@pytest.mark.parametrize("diagram", gen.DIAGRAMS, ids=lambda d: d["id"])
def test_every_step_names_cards_and_a_path_that_exist(diagram):
    nodes = {n["id"] for n in diagram.get("nodes") or []}
    edges = {e["id"] for e in diagram.get("edges") or []}
    for step in diagram.get("steps") or []:
        assert set(step.get("n") or []) <= nodes
        assert set(step.get("e") or []) <= edges


@pytest.mark.parametrize("diagram", gen.DIAGRAMS, ids=lambda d: d["id"])
def test_the_site_version_has_one_list_item_per_step(diagram):
    html = gen.build_site(diagram)
    steps = diagram.get("steps") or []
    assert html.count("<li ") == len(steps)
    assert f"1 / {len(steps)}" in html


def test_a_line_too_wide_for_its_card_is_refused():
    bad = dict(gen.DIAGRAMS[0])
    bad["nodes"] = [{
        "id": "x",
        "x": 0,
        "y": 0,
        "w": 100,
        "h": 100,
        "title": "t",
        "sub": ["this line is far too wide for a card"],
    }]
    with pytest.raises(AssertionError, match="too wide"):
        gen.check_fit(bad)


@pytest.mark.parametrize("diagram", gen.DIAGRAMS, ids=lambda d: d["id"])
def test_no_box_covers_the_words_on_an_arrow(diagram):
    """Boxes are drawn over the labels, so an overlap cuts the words off."""
    for b in gen.label_boxes(diagram):
        w, h = b["w"] - 8, b["h"] - 6          # the words, without their margin
        for n in diagram.get("nodes") or []:
            over_x = min(b["x"] + w / 2, n["x"] + n["w"]) - max(b["x"] - w / 2, n["x"])
            over_y = min(b["y"] + h / 2, n["y"] + n["h"]) - max(b["y"] - h / 2, n["y"])
            assert over_x < 1 or over_y < 1, (diagram["id"], n["id"], b)


def _docs_with_images():
    yield ROOT / "README.md"
    yield from sorted((ROOT / "docs").glob("*.md"))
    yield from sorted((ROOT / "examples").glob("*/README.md"))


@pytest.mark.parametrize("doc", list(_docs_with_images()), ids=lambda p: str(p.relative_to(ROOT)))
def test_every_local_image_a_doc_names_exists(doc):
    text = doc.read_text(encoding="utf-8")
    missing = []
    for ref in re.findall(r'(?:src|srcset)="([^"]+)"', text):
        if ref.startswith(("http://", "https://", "data:")):
            continue
        if not (doc.parent / ref).exists():
            missing.append(ref)
    assert not missing, f"{doc.name} points at files that are not there: {missing}"


@pytest.mark.parametrize("doc", list(_docs_with_images()), ids=lambda p: str(p.relative_to(ROOT)))
def test_every_image_is_centred_the_same_way(doc):
    """A bare <img> sits on the left on GitHub, next to centred ones, and a
    <div align="center"> leaves no space under the image. So every image is in
    its own <p align="center">. The README's header is the one exception."""
    text = doc.read_text(encoding="utf-8")
    if doc == ROOT / "README.md":
        text = text.split("</div>", 1)[1]
    outside = re.sub(r'^<p align="center">\n.*?^</p>$', "", text, flags=re.S | re.M)
    assert "<img" not in outside, f"{doc.name}: put this image in a <p align=\"center\">"
    widths = set(re.findall(r'<img src="[^"]+"([^>]*?) alt=', text))
    assert widths <= {' width="860px"', ' width="420px"'}, f"{doc.name}: {widths}"
