"""Reviewed duty rows for tests of the deferral check."""

from __future__ import annotations

from axiom_encode.harness import source_completeness as sc
from axiom_encode.reviewed_unit_rows import UnitDutyRows, text_sha256


def duty_rows(citation_path, source_text, *paths, branches=None) -> UnitDutyRows:
    """Rows that say: each of these branches, as it reads here, is a duty."""

    source_text = source_text.strip()
    if branches is None:
        branches = sc.recognize_source_structure(
            source_text, corpus_citation_path=citation_path
        )
    rows = {}
    for path in paths:
        text = sc._deferred_source_scope_text(
            path, source_text=source_text, branches=branches
        )
        assert text, f"the source has no branch {path}"
        rows[path] = frozenset({text_sha256(text)})
    return UnitDutyRows(citation_path, rows)
