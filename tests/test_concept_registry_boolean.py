"""Check producer_missing on concepts and in registry YAML."""

import json
from pathlib import Path

import pytest

from axiom_encode.concepts.registry import (
    REGISTRY_FORMAT,
    Concept,
    load_concept_registry,
)

ANCHOR = "us:example/1"
INVALID_FLAGS = ["false", "true", 0, 1, 0.5, None, [], {}]


def _write_registry(tmp_path: Path, **fields) -> Path:
    path = tmp_path / "example.yaml"
    path.write_text(
        f"format: {REGISTRY_FORMAT}\n"
        "concepts:\n"
        "  - id: example.amount\n"
        "    canonical_name: example_amount\n"
        + "".join(f"    {key}: {json.dumps(value)}\n" for key, value in fields.items())
    )
    return path


@pytest.mark.parametrize("anchor", [ANCHOR, None])
@pytest.mark.parametrize("value", INVALID_FLAGS)
def test_concept_rejects_non_boolean_producer_missing(value, anchor):
    with pytest.raises(ValueError, match="producer_missing"):
        Concept("example.amount", "example_amount", anchor, producer_missing=value)


@pytest.mark.parametrize("value", INVALID_FLAGS)
def test_registry_rejects_non_boolean_producer_missing(tmp_path: Path, value):
    path = _write_registry(tmp_path, producer_anchor=ANCHOR, producer_missing=value)

    with pytest.raises(ValueError, match="producer_missing") as exc:
        load_concept_registry(tmp_path)
    for detail in (str(path), "example.amount", repr(value)):
        assert detail in str(exc.value)


@pytest.mark.parametrize(
    "anchor, fields, missing, has_producer",
    [
        (ANCHOR, {}, False, True),
        (ANCHOR, {"producer_missing": False}, False, True),
        (ANCHOR, {"producer_missing": True}, True, False),
        (None, {"producer_missing": True}, True, False),
    ],
)
def test_valid_producer_missing(tmp_path: Path, anchor, fields, missing, has_producer):
    direct = Concept("example.amount", "example_amount", anchor, **fields)
    _write_registry(tmp_path, producer_anchor=anchor, **fields)
    loaded = load_concept_registry(tmp_path).concepts_by_id["example.amount"]

    for concept in (direct, loaded):
        assert concept.producer_missing is missing
        assert concept.has_producer is has_producer
