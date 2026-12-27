"""Which bound amendment documents can speak about the unit itself (#2212).

Discovery binds documents to a unit by the document that they amend: one act
that amends 7 U.S.C. 2015(f) is bound to every unit of title 7. The start that
a reviewed replacement carries needs a narrower answer: does one of them reach
the unit? Only units of the U.S. Code are read. Everything unclear counts as
reaching.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from axiom_encode.corpus_resolver import (
    CorpusResolutionError,
    LocalCorpusRelease,
    iter_active_local_corpus_rows,
    resolve_local_corpus_source,
)

_USC_UNIT = re.compile(r"us/statute/(\d+[a-z]?)/([0-9][0-9a-z-]*)(?:/[0-9a-z]+)*", re.I)
# jurisdiction, document class, title, section: "us/statute/7/2014".
_SECTION_DEPTH = 4
# An act that moves a provision changes the number of a provision that it does
# not name as its target. This word list only keeps the bar.
_MOVES = re.compile(r"re-?designat|re-?number|re-?letter|transfer", re.I)
_DESIGNATORS = r"(?:\s*\([0-9A-Za-z]+\))*"
# "July 4, 2025" and "fiscal year 2025" are no section 2025.
_YEAR_BEFORE = re.compile(
    r"(?:\b(?:January|February|March|April|May|June|July|August|September|October"
    r"|November|December)(?:\s+\d{1,2},)?|\b(?:fiscal|calendar)\s+year)\s+$"
)
_USC_RANGE = re.compile(
    r"U\.?\s*S\.?\s*C\.?\s*(?:§+\s*)?\d[0-9A-Za-z]*"
    + _DESIGNATORS
    + r"\s*(?:through\b|to\b|et\s+seq|[-\u2013\u2014]\s*[0-9(])",
    re.I,
)


def _related(first: tuple[str, ...], second: tuple[str, ...]) -> bool:
    """One path is the other, above it or below it."""

    width = min(len(first), len(second))
    return first[:width] == second[:width]


def _leaves(
    value: object, target_keys: frozenset[str], declared: bool = False
) -> Iterator[tuple[bool, object]]:
    """Each value of the metadata, and whether a target field holds it."""

    if isinstance(value, Mapping):
        for key, item in value.items():
            name = str(key).casefold().replace("-", "_")
            yield from _leaves(item, target_keys, declared or name in target_keys)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _leaves(item, target_keys, declared)
    else:
        yield declared, value


def _release_has_row(citation_path: str, release: LocalCorpusRelease) -> bool:
    try:
        resolved = resolve_local_corpus_source(citation_path, release, _exact_only=True)
    except (CorpusResolutionError, OSError, TypeError, ValueError):
        return False
    return resolved.row.citation_path == citation_path


def _is_another_provision(
    target: object, unit: tuple[str, ...], release: LocalCorpusRelease
) -> bool:
    """Whether a declared target certainly is not the unit, above it or below it.

    The target, or the nearest path above it from the section on, must be a row
    of the release. When that row also holds the unit, the target can be a
    misspelling of the unit.
    """

    from axiom_encode.harness.evals import _normalized_citation_path_segments

    path = _normalized_citation_path_segments(target) if isinstance(target, str) else ()
    if not path or _related(path, unit):
        return False
    segments = str(target).strip().strip("/").split("/")
    for depth in range(len(segments), _SECTION_DEPTH - 1, -1):
        if _release_has_row("/".join(segments[:depth]), release):
            return depth == len(segments) or path[:depth] != unit[:depth]
    return False


def _text_can_reach(
    text: str, unit: tuple[str, ...], targets: Sequence[tuple[str, ...]]
) -> bool:
    """Whether the text of a document can speak about the unit.

    It can when it moves provisions in the unit's section, when it names a range
    of the Code, and when it prints the number of the unit's section and no
    declared target explains that place.
    """

    section = unit[:_SECTION_DEPTH]
    if _MOVES.search(text) and any(
        path[:_SECTION_DEPTH] == section for path in targets
    ):
        return True
    if _USC_RANGE.search(text):
        return True
    number = re.compile(
        rf"(?<![\w.-]){re.escape(section[-1])}(?![\w-])({_DESIGNATORS})", re.I
    )
    for match in number.finditer(text):
        if not match.group(1) and _YEAR_BEFORE.search(text[: match.start()][-40:]):
            continue
        cited = section + tuple(
            item.casefold() for item in re.findall(r"\w+", match.group(1))
        )
        if not any(_related(cited, path) for path in targets):
            return True
    return False


def _hidden_act(
    unit_path: str, bound: frozenset[str], release: LocalCorpusRelease
) -> bool:
    """Whether the unit's own scope holds an amending act that is not bound and
    that names its target in words. Discovery drops some of these acts."""

    from axiom_encode.harness import evals

    row = resolve_local_corpus_source(unit_path, release).row
    return any(
        item.row.citation_path not in bound
        and evals._is_amendment_row(item)
        and any(
            declared
            and not (
                isinstance(value, str)
                and evals._normalized_citation_path_segments(value)
            )
            for declared, value in _leaves(item.metadata, evals._AMENDMENT_TARGET_KEYS)
        )
        for item in iter_active_local_corpus_rows(
            release,
            jurisdiction=row.jurisdiction,
            document_class=row.document_class,
            include_bodyless=True,
        )
        if item.row.version == row.version
    )


def amend_other_provisions_only(
    documents: Sequence[Any], unit_path: str, release: object
) -> bool:
    """Whether the bound amendment documents all amend other provisions.

    Each document must have a provision target, and each target that it declares
    must be another provision (:func:`_is_another_provision`). The commencement
    section of such documents only declares none, and no date. No other
    metadata field may name the unit, a provision above it or one below it,
    except as the place of a declared target, and no text may speak about the
    unit (:func:`_text_can_reach`).
    """

    from axiom_encode.harness import evals

    if (
        not documents
        or not isinstance(release, LocalCorpusRelease)
        or not all(isinstance(x, evals.CorpusAmendmentDocument) for x in documents)
        or not _USC_UNIT.fullmatch(unit_path)
    ):
        return False
    unit = evals._normalized_citation_path_segments(unit_path)
    acts: list[Any] = []
    others: list[Any] = []
    for document in documents:
        if document.required_for_target or document.match_tier != "structured":
            return False
        declared = []
        named = []
        for is_target, value in _leaves(
            document.metadata, evals._AMENDMENT_TARGET_KEYS
        ):
            if is_target:
                if not _is_another_provision(value, unit, release):
                    return False
                declared.append(evals._normalized_citation_path_segments(value))
            elif isinstance(value, str):
                named.append(evals._normalized_citation_path_segments(value))
        # 7 U.S.C. 2012 is above the target 2012(u), so it can stand beside it.
        if any(
            path
            and _related(path, unit)
            and not any(_related(path, target) for target in declared)
            for path in named
        ):
            return False
        if _text_can_reach(document.body, unit, declared):
            return False
        has_target = any(evals._amendment_provision_targets(document.metadata))
        (acts if has_target else others).append(document)
        if declared and not has_target:
            return False
    commencing = {str(item.metadata.get("commencement_citation_path")) for item in acts}
    if any(
        item.citation_path not in commencing
        or "commencement_date" in item.metadata
        or "amendment" in str(item.metadata.get("document_type") or "").casefold()
        for item in others
    ):
        return False
    try:
        bound = frozenset(item.citation_path for item in documents)
        return not _hidden_act(unit_path, bound, release)
    except (CorpusResolutionError, OSError, TypeError, ValueError):
        return False
