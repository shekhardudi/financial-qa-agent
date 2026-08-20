"""Deterministic, lossless text rendering of documents for the prompt.

The table renders as GitHub markdown with row labels down and the JSON's
column keys across. Numbers render without rounding (integral floats drop
the trailing ``.0``); non-numeric cells and dedup suffixes like ``(1)``
pass through verbatim.
"""

from __future__ import annotations

from src.convfinqa.models.dataset import Document


def _format_cell(value: float | str | int) -> str:
    """Render a cell losslessly: 103102.0 -> '103102', strings verbatim."""
    if isinstance(value, bool):  # bool is an int subclass; be explicit
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def table_to_markdown(table: dict[str, dict[str, float | str | int]]) -> str:
    """Render ``{column: {row_label: value}}`` as a markdown table.

    Column order is preserved; row order follows first appearance across
    columns, so rows missing from some columns still render (empty cell).
    """
    columns = list(table.keys())
    rows: list[str] = []
    for col_values in table.values():
        for row_label in col_values:
            if row_label not in rows:
                rows.append(row_label)

    header = "| |" + "|".join(f" {c} " for c in columns) + "|"
    divider = "|---|" + "|".join("---" for _ in columns) + "|"
    lines = [header, divider]
    for row_label in rows:
        cells = [
            _format_cell(table[col][row_label]) if row_label in table[col] else ""
            for col in columns
        ]
        lines.append(f"| {row_label} |" + "|".join(f" {c} " for c in cells) + "|")
    return "\n".join(lines)


def document_to_prompt(doc: Document) -> str:
    """Wrap pre_text / table / post_text in labeled sections."""
    return (
        "## Document text (before table)\n"
        f"{doc.pre_text}\n\n"
        "## Table\n"
        f"{table_to_markdown(doc.table)}\n\n"
        "## Document text (after table)\n"
        f"{doc.post_text}"
    )
