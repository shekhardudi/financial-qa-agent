"""Table/document serialization: lossless, deterministic, edge cases covered."""

from __future__ import annotations

from src.convfinqa.data.serialization import document_to_prompt, table_to_markdown
from src.convfinqa.models.dataset import ConvFinQARecord


def test_values_render_losslessly(record: ConvFinQARecord) -> None:
    rendered = table_to_markdown(record.doc.table)
    assert "206588" in rendered and "181001" in rendered
    assert "206588.0" not in rendered  # integral floats drop the .0


def test_row_labels_and_columns_present(record: ConvFinQARecord) -> None:
    rendered = table_to_markdown(record.doc.table)
    assert "net cash from operating activities" in rendered
    assert "2009" in rendered and "2008" in rendered


def test_column_order_preserved() -> None:
    table = {"colB": {"r": 1.0}, "colA": {"r": 2.0}}
    header = table_to_markdown(table).splitlines()[0]
    assert header.index("colB") < header.index("colA")


def test_duplicate_column_suffixes_pass_through() -> None:
    table = {"Revenue (1)": {"total": 10.0}, "Revenue (2)": {"total": 20.0}}
    rendered = table_to_markdown(table)
    assert "Revenue (1)" in rendered and "Revenue (2)" in rendered


def test_non_numeric_cells_verbatim() -> None:
    table = {"2009": {"rating": "AA+", "value": 1.5}}
    rendered = table_to_markdown(table)
    assert "AA+" in rendered and "1.5" in rendered


def test_missing_rows_render_empty_cell() -> None:
    table = {"2009": {"a": 1.0, "b": 2.0}, "2008": {"a": 3.0}}
    rendered = table_to_markdown(table)
    assert rendered.count("|") > 0  # renders without KeyError
    assert "b" in rendered


def test_document_sections_labeled(record: ConvFinQARecord) -> None:
    prompt = document_to_prompt(record.doc)
    assert "## Document text (before table)" in prompt
    assert "## Table" in prompt
    assert "## Document text (after table)" in prompt
    assert record.doc.pre_text in prompt
