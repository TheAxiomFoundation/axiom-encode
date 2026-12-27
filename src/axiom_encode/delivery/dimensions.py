"""The dimension block of one unit: one function, used at the source and in backfill.

Deterministic, no model. The block is written with the versions of the
inputs it used (scope version, corpus release), so a later reader never
recomputes it against different inputs. Values that cannot be known are the
string ``unknown``, never a guess.
"""

from __future__ import annotations

import re
from typing import Mapping, Sequence

from ..harness.encodebench_tags import UNKNOWN, compute_tags, path_doc_class_of

SCHEMA = "axiom-encode/unit-dimensions/v1"
_STATE = re.compile(r"^us-[a-z]{2}$")
_LOCAL = re.compile(r"^us-[a-z]{2}-[a-z0-9-]+$")
SIZE_BANDS = ((800, "s"), (2000, "m"))


def jurisdiction_level(citation: str) -> tuple[str, str]:
    """(level, jurisdiction code): federal / state / local / unknown."""
    head = citation.split("/", 1)[0]
    if head == "us":
        return "federal", "us"
    if _STATE.match(head):
        return "state", head
    if _LOCAL.match(head):
        return "local", head
    return UNKNOWN, head or UNKNOWN


def size_band(chars: int | None) -> str:
    if chars is None:
        return UNKNOWN
    for bound, band in SIZE_BANDS:
        if chars < bound:
            return band
    return "l"


def unit_dimensions(
    citation: str,
    *,
    chars: int | None = None,
    text: str | None = None,
    programs: Sequence[str] = (),
    tier: str | None = None,
    scope_version: str | None = None,
    corpus_release: str | None = None,
) -> dict:
    """Dimension block of one unit.

    ``text`` adds the structure features (tables, cross-references, numbers);
    without it only path and size are known and the features are ``unknown``.
    """
    level, jurisdiction = jurisdiction_level(citation)
    source_kind = path_doc_class_of(citation)
    block: dict = {
        "schema": SCHEMA,
        "citation": citation,
        "level": level,
        "jurisdiction": jurisdiction,
        "source_kind": source_kind,
        "programs": sorted(set(programs)),
        "tier": tier or UNKNOWN,
        "scope_version": scope_version or UNKNOWN,
        "corpus_release": corpus_release or UNKNOWN,
        "size_band": size_band(chars if text is None else len(text)),
        "table_shaped": UNKNOWN,
        "xrefs": UNKNOWN,
        "numbers": UNKNOWN,
    }
    if text is not None:
        tags = compute_tags(citation, text, programs=programs, with_obligations=False)
        block["table_shaped"] = bool(tags.table_shaped)
        block["xrefs"] = tags.xrefs
        block["numbers"] = tags.numbers
        if tags.table_shaped:
            block["source_kind"] = "table"
    return block


def mix_cell(block: Mapping) -> tuple[str, str, str]:
    """The cell of the reference mix: level x source kind x size band."""
    return (str(block["level"]), str(block["source_kind"]), str(block["size_band"]))
