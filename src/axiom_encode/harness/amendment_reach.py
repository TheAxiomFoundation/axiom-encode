"""Which bound amendment documents can speak about the unit itself (#2212).

Discovery binds documents to a unit by the document that they amend. The start
that a reviewed replacement carries needs a narrower answer: does one of them
reach the unit?
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from axiom_encode.corpus_resolver import (
    CorpusResolutionError,
    LocalCorpusRelease,
    resolve_local_corpus_source,
)

# jurisdiction, document class, document, provision: "us/statute/7/2014".
_PROVISION_DEPTH = 4


def _release_has_row(citation_path: str, release: LocalCorpusRelease) -> bool:
    try:
        resolved = resolve_local_corpus_source(citation_path, release, _exact_only=True)
    except (CorpusResolutionError, OSError, TypeError, ValueError):
        return False
    return resolved.row.citation_path == citation_path


def _names_other_provisions_only(
    document: Any,
    unit_paths: Sequence[str],
    release: LocalCorpusRelease,
) -> bool:
    """Whether each target that a bound document declares is another provision.

    Every declared value (``amends`` too) must be a citation path that is not
    the unit, above it or below it, and that the release knows: the path or one
    above it, below the document level, is a row. A misspelled target, the name
    of an act and a document with no provision target show nothing.
    """

    from axiom_encode.harness import evals

    if document.required_for_target or document.match_tier != "structured":
        return False
    if not any(True for _ in evals._amendment_provision_targets(document.metadata)):
        return False
    units = [evals._normalized_citation_path_segments(path) for path in unit_paths]
    if not units or not all(units):
        return False
    for value in evals._amendment_target_values(document.metadata):
        target = evals._normalized_citation_path_segments(value)
        if not target or any(
            unit[: len(target)] == target or target[: len(unit)] == unit
            for unit in units
        ):
            return False
        segments = value.strip().strip("/").split("/")
        if not any(
            _release_has_row("/".join(segments[:depth]), release)
            for depth in range(len(segments), _PROVISION_DEPTH - 1, -1)
        ):
            return False
    return True


def amend_other_provisions_only(
    documents: Sequence[Any],
    unit_paths: Sequence[str],
    release: object,
) -> bool:
    """Whether the bound amendment documents all amend other provisions.

    Discovery binds each section of an act that amends any provision of the
    unit's document (``evals._discover_amendment_documents``): one act that
    amends 7 U.S.C. 2015(f) is then bound to every unit of title 7. Such a
    document says nothing about the unit when all its targets are other
    provisions (:func:`_names_other_provisions_only`). The same holds for the
    commencement section of such documents only, when it declares no target of
    its own. Every other document can speak about the unit.
    """

    from axiom_encode.harness import evals

    if (
        not documents
        or not isinstance(release, LocalCorpusRelease)
        or not all(isinstance(x, evals.CorpusAmendmentDocument) for x in documents)
    ):
        return False
    others = [
        document
        for document in documents
        if _names_other_provisions_only(document, unit_paths, release)
    ]
    rest = [document for document in documents if document not in others]

    def commencement_sections(items: Sequence[Any]) -> set[str]:
        return {str(item.metadata.get("commencement_citation_path")) for item in items}

    of_others = commencement_sections(others) - commencement_sections(rest)
    return not any(
        document.required_for_target
        or document.match_tier != "structured"
        or document.citation_path not in of_others
        or "commencement_date" in document.metadata
        or "amendment" in str(document.metadata.get("document_type") or "").casefold()
        or any(True for _ in evals._amendment_target_values(document.metadata))
        for document in rest
    )
