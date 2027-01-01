#!/usr/bin/env python3
"""Draw the two charts in docs/GSOC_2026.md, in the style of the flowcharts.

The scores are computed from evals/ovms-2026-10/, so a bar cannot disagree
with the published answers.

    python scripts/gen_charts.py
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


draw = _load("gen_agent_diagrams", ROOT / "scripts" / "gen_agent_diagrams.py")
evals = _load("ovms_evals", ROOT / "evals" / "ovms-2026-10" / "analyse.py")
OUT = draw.OUT

BLUE, LIGHT, GREY, GREEN, ORANGE = "#2563eb", "#93c5fd", "#94a3b8", "#16a34a", "#d97706"

# Median seconds for five questions that each need a document search, and how
# many were right. Core Ultra 7 258V, OVAT 1.6.0, OVMS 2026.4.1, 30 December 2026.
LATENCY = [("Qwen3.5-0.8B, GPU", 5, 3, LIGHT), ("Gemma 4 E4B, GPU", 7, 5, BLUE),
           ("Qwen3.5-4B, GPU (default)", 14, 5, BLUE), ("Qwen3-8B, GPU", 31, 4, BLUE),
           ("Qwen3-8B int4-cw, NPU", 44, 4, ORANGE), ("Qwen3.5-4B, CPU", 100, 5, GREY)]


def _page(w: int, h: int, title: str, body: list[str]) -> str:
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{draw.esc(title)}">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>', *body, "</svg>"]) + "\n"


def _bar(x: float, y: float, w: float, h: float, color: str) -> str:
    return f'<rect x="{draw.f(x)}" y="{draw.f(y)}" width="{draw.f(w)}" height="{draw.f(h)}" fill="{color}"/>'


def latency() -> str:
    body = [draw._text(440, 26, "Median seconds per document question (lower is better)", 15, weight=700, anchor="middle")]
    for i, (name, seconds, right, color) in enumerate(LATENCY):
        y = 44 + i * 34
        body += [draw._text(222, y + 17, name, 13.5, weight=600, anchor="end"),
                 _bar(232, y, seconds * 5, 24, color),
                 draw._text(240 + seconds * 5, y + 17, f"{seconds} s, {right} of 5 right", 13.5)]
    body.append(f'<path d="M232 38V{44 + len(LATENCY) * 34}" stroke="{draw.LINE}" stroke-width="1.4"/>')
    return _page(880, 58 + len(LATENCY) * 34, "Median seconds per document question", body)


def versions() -> str:
    new = evals.NEW
    bars = [(evals.OLD, "", GREY, evals.OLD), (new, "", BLUE, new),
            ("parser:", "auto", LIGHT, new + "+parser-auto"), ("guided", "generation", LIGHT, new + "+guided"),
            ("thinking", "off", LIGHT, new + "+thinking-off"), ("path fix,", "later run", GREEN, new + "+path-fix")]
    body = [draw._text(40, 26, "Right answers out of 60 (15 questions, 4 engines)", 15, weight=700)]
    for tick in (0, 20, 40, 60):
        y = 232 - tick * 3
        body += [f'<path d="M48 {y}H860" stroke="#e5e7eb"/>', draw._text(40, y + 5, tick, 13, anchor="end")]
    for i, (top, bottom, color, run) in enumerate(bars):
        score, x = sum(evals.cells(run).values()), 74 + i * 133
        body += [_bar(x, 232 - score * 3, 84, score * 3, color),
                 draw._text(x + 42, 252 - score * 3, score, 15, "#ffffff" if color in (BLUE, GREEN) else draw.INK, 700, anchor="middle"),
                 draw._text(x + 42, 251, top, 13, weight=600, anchor="middle"),
                 draw._text(x + 42, 267, bottom, 13, weight=600, anchor="middle")]
    body += [f'<path d="M48 232H860" stroke="{draw.LINE}" stroke-width="1.4"/>',
             draw._text(454, 290, "The light bars are OVMS 2026.4.1 with one option changed.", 12.5, draw.GREY, anchor="middle")]
    return _page(880, 304, "Right answers out of 60 for each setup", body)


CHARTS = {"chart-latency": latency, "chart-ovms-versions": versions}


def main() -> None:
    for name, build in CHARTS.items():
        (OUT / f"{name}.svg").write_text(build(), encoding="utf-8")
        print("wrote", f"{name}.svg")


if __name__ == "__main__":
    main()
