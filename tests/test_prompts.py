"""Prompt registry: version discovery, template contract, rendering."""

from __future__ import annotations

import pytest

from src.convfinqa.data.serialization import document_to_prompt
from src.convfinqa.models.dataset import ConvFinQARecord
from src.convfinqa.prompts import (
    UnknownPromptVersion,
    available_prompt_versions,
    load_template,
    render_system_prompt,
)


def test_v1_is_registered() -> None:
    assert "v1" in available_prompt_versions()


def test_unknown_version_raises() -> None:
    with pytest.raises(UnknownPromptVersion, match="v999"):
        load_template("v999")


def test_template_contract_placeholder_present() -> None:
    for version in available_prompt_versions():
        assert "{document}" in load_template(version)


def test_render_injects_document(record: ConvFinQARecord) -> None:
    document = document_to_prompt(record.doc)
    rendered = render_system_prompt(document, version="v1")
    assert "206588" in rendered  # table values made it in
    assert record.doc.pre_text in rendered
    assert "{document}" not in rendered  # placeholder resolved


def test_render_defaults_to_v1(record: ConvFinQARecord) -> None:
    document = document_to_prompt(record.doc)
    assert render_system_prompt(document) == render_system_prompt(document, version="v1")
