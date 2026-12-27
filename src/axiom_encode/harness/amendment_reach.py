"""Which bound amendment documents can speak about the unit itself (#2212).

Discovery binds documents to a unit by the document that they amend: one act
that amends 7 U.S.C. 2015(f) is bound to every unit of title 7. The start that
a reviewed replacement carries needs a narrower answer: can one of them speak
about the unit? Only units of the U.S. Code are read, and the answer is given for
the whole section of the unit: an act that amends 2015(o) can move or rewrite any
part of 2015. Everything unclear counts as yes.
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

_USC_UNIT = re.compile(
    r"us/statute/(?P<title>\d+[a-z]?)/(?P<section>\d+[0-9a-z]*(?:-[0-9a-z]+)*)"
    r"(?:/[0-9a-z]+)*",
    re.I,
)
# jurisdiction, document class, title, section: "us/statute/7/2014".
_SECTION_DEPTH = 4
_DASHES = str.maketrans(dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2212", "-"))
_DESIGNATORS = r"(?:\s*\([0-9A-Za-z]+\))*"
# "December 31, 2028" and "fiscal year 2028" are no section 2028.
_YEAR_BEFORE = re.compile(
    r"(?:\b(?:January|February|March|April|May|June|July|August|September|October"
    r"|November|December)(?:\s+\d{1,2},)?|\b(?:fiscal|calendar)\s+year)\s+$"
)
_ISO_DATE = re.compile(r"(?<![\w-])\d{4}-\d\d-\d\d(?!\d)")
_RANGE = re.compile(
    rf"(?<![\w-])(\d+)[A-Za-z]*(?:-\d+[a-z]*)?{_DESIGNATORS}"
    r"\s*(?:-+|\b(?:through|thru|to)\b)\s*(?:and\s+including\s+)?(?:sections?\s+)?(\d+)",
    re.I,
)
# Words for a law or a part of it that no section number bounds.
_WHOLE_PART = re.compile(
    r"\bet\.?\s+seq|\band\s+(?:the\s+)?following\s+sections?\b|\d\)*\s+and\s+following\b"
    r"|\bU\.?\s*S\.?\s*C\.?\s*(?:ch|pt|subch)"
    r"|\b(?:chapter|part|subtitle)s?\s+[^.;]{1,60}?\s+of\s+(?:such\s+)?(?:title|Code|Act)\b"
    r"|\b(?:chapter|part|subtitle)s?\s+[^.;]{1,60}?\s+of\s+the\s+Internal\s+Revenue\s+Code\b"
    r"|\bsub(?:chapter|part)s?\s+[0-9IVXA-Z]+\s+of\b"
    r"|\b(?:Act|Code|title)(?:\s+of\s+\d{4})?,?\s+(?:is|are)\s+(?:further\s+)?amended",
    re.I,
)


def _leaves(
    value: object, target_keys: frozenset[str], declared: bool = False
) -> Iterator[tuple[bool, object]]:
    """Each key and value of the metadata, and whether a target field holds it."""

    if isinstance(value, Mapping):
        for key, item in value.items():
            name = str(key).casefold().replace("-", "_")
            yield declared, str(key)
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


def _is_in_another_section(
    target: object, unit_path: str, release: LocalCorpusRelease
) -> bool:
    """Whether a declared target certainly is in another section than the unit.

    The release must have a row at the target or above it, from the section on:
    a misspelled section has none.
    """

    from axiom_encode.harness.evals import _normalized_citation_path_segments

    path = _normalized_citation_path_segments(target) if isinstance(target, str) else ()
    unit = _normalized_citation_path_segments(unit_path)
    if not path or path[:_SECTION_DEPTH] == unit[:_SECTION_DEPTH]:
        return False
    segments = str(target).strip().strip("/").split("/")
    return any(
        _release_has_row("/".join(segments[:depth]), release)
        for depth in range(len(segments), _SECTION_DEPTH - 1, -1)
    )


def _speaks_about(text: str, unit: re.Match[str]) -> bool:
    """Whether a text can speak about the section of the unit.

    It can when it prints the number of the section in any form but a date, when
    a range of numbers holds it, and when it names a part of the Code, or amends
    a whole act or title, without a number of a section.
    """

    text = _ISO_DATE.sub(" ", text.translate(_DASHES))
    # The forms of a link: "/us/usc/t7/s2017/a", "USC-prelim-title7-section2017".
    text = re.sub(r"(/[ts]|section|sec)(?=\d)", r"\1 ", text, flags=re.I)
    section = unit["section"]
    number = re.compile(rf"(?<![\w-]){re.escape(section)}(?!\w|-\w|\.\d)(\s*\()?", re.I)
    if any(
        match.group(1) or not _YEAR_BEFORE.search(text[: match.start()][-40:])
        for match in number.finditer(text)
    ):
        return True
    base = int(re.match(r"\d+", section).group())
    for first, last in _RANGE.findall(text):
        if len(last) < len(first):  # "2017-18" ends in 2018.
            last = first[: -len(last)] + last
        if int(first) <= base <= int(last):
            return True
    return bool(_WHOLE_PART.search(text))


def _hidden_act(unit_path: str, release: LocalCorpusRelease) -> bool:
    """Whether the unit's own scope holds an amending act that names its target in
    words. Discovery drops some of these acts."""

    from axiom_encode.harness import evals

    row = resolve_local_corpus_source(unit_path, release).row
    return any(
        evals._is_amendment_row(item)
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
    """Whether the bound amendment documents all amend other sections.

    Each document must have a provision target, and each target that it declares
    must be in another section (:func:`_is_in_another_section`). The commencement
    section of such documents only declares none, and no date. Neither the
    metadata nor the text of a document may speak about the section of the unit
    (:func:`_speaks_about`).
    """

    from axiom_encode.harness import evals

    unit = _USC_UNIT.fullmatch(unit_path)
    if (
        unit is None
        or not documents
        or not isinstance(release, LocalCorpusRelease)
        or not all(isinstance(x, evals.CorpusAmendmentDocument) for x in documents)
    ):
        return False
    title = evals._normalized_citation_path_segments(f"us/statute/{unit['title']}")
    acts: list[Any] = []
    others: list[Any] = []
    for document in documents:
        if document.required_for_target or document.match_tier != "structured":
            return False
        has_target = any(evals._amendment_provision_targets(document.metadata))
        for is_target, value in _leaves(
            document.metadata, evals._AMENDMENT_TARGET_KEYS
        ):
            if is_target and not (
                has_target and _is_in_another_section(value, unit_path, release)
            ):
                return False
            if (
                _speaks_about(str(value), unit)
                or evals._normalized_citation_path_segments(value) == title
            ):
                return False
        if _speaks_about(document.body, unit) or _speaks_about(document.title, unit):
            return False
        (acts if has_target else others).append(document)
    commencing = {str(item.metadata.get("commencement_citation_path")) for item in acts}
    if any(
        item.citation_path not in commencing
        or "commencement_date" in item.metadata
        or "amendment" in str(item.metadata.get("document_type") or "").casefold()
        for item in others
    ):
        return False
    try:
        return not _hidden_act(unit_path, release)
    except (CorpusResolutionError, OSError, TypeError, ValueError):
        return False
