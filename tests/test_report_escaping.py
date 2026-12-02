"""The report's JavaScript must escape run data before inserting it as HTML."""

from __future__ import annotations

from pathlib import Path

from cellscreen import report

SRC = Path(report.__file__).read_text(encoding="utf-8")

# Labels and item ids come from user-supplied screen JSON; gene names from model assets.
# Each of these was once interpolated raw into innerHTML templates.
RAW_INTERPOLATIONS = [
    "${{p.gene}}",
    "${{item.label}}",
    "${{g.gene}}",
    "${{g}}",
    "${{lbl}}",
    "${{row.item_id}}",
    "${{row.label}}",
    "${{c.gene}}",
]


def test_report_js_defines_an_html_escaper() -> None:
    assert "const esc = " in SRC


def test_report_js_never_interpolates_raw_run_data_into_html() -> None:
    leftovers = [pattern for pattern in RAW_INTERPOLATIONS if pattern in SRC]
    assert leftovers == []
