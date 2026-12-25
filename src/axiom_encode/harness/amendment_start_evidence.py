"""The start dates that a unit's bound amendment documents support (#2212).

A run that binds amendment documents can date a rule by them, so its starts may
come from outside the unit. Before this module such a run accepted every date
but the scaffold. Now a start that has no basis of its own
(``start_date_evidence.start_basis``) needs one of two supports:

- the ``commencement_date`` of a bound document that targets the unit by its
  citation (authenticated row metadata);
- an ``effective_period`` proof atom of the same version that quotes a bound
  document, or another manual page of the same publisher in the bound release,
  where the quote and the page's own text both print the date as an effective
  date (:func:`prints_effective_date`).

Known limits: the code sees that the page dates something by that day, not that
the day belongs to this rule, or that it is a start ("The waiver ended. Effective
01/31/2026"). The proof names the text for a reader. "Takes effect" and "comes
into force" are not read: such a unit needs a ``commencement_date``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from axiom_encode.corpus_resolver import (
    CorpusResolutionError,
    LocalCorpusRelease,
    resolve_local_corpus_source,
)
from axiom_encode.harness.amendment_timing import normalize_proof_location
from axiom_encode.harness.proof_validator import (
    proof_source_evidence_texts,
    rule_proof_atoms,
)

_ATOM_KIND = "effective_period"
_VERSION_INDEX = re.compile(r"versions\[(\d+)\](?:\.|$)")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
# jurisdiction, document class and publisher ("us-az/manual/des").
_PUBLISHER_DEPTH = 3
_SCAFFOLD_START = date(1, 1, 1)

# "Effective" (or "for the benefit month of") must open its statement: with a
# capital at the start of a paragraph or after the end of a clause, or after "is",
# "shall be" or another plain form. After any other word the date is not read, so
# "no longer effective", "will not be effective" and "is repealed, effective" date
# no start. Many right headings ("Income Limits Effective October 1, 2025") are not
# read either: the strict side.
_CLAUSE_OPENS = re.compile(
    r"\b(?:is|are|was|were|becomes?|became|(?:shall|will) be)\s*$", re.IGNORECASE
)
_STATEMENT_STARTS = re.compile(r"(?:^|[.;:\u2022\u25cf\u25aa])\s*$")


@dataclass(frozen=True)
class AmendmentStarts:
    """What the bound amendment documents of a run offer for its starts."""

    # Citation path and authenticated text of each bound document.
    texts: tuple[tuple[str, str], ...] = ()
    commencement_dates: tuple[date, ...] = ()
    # The text of a page of the bound release, or None when it has none.
    page_text: Callable[[str], str | None] | None = None

    def text_of(self, citation_path: str, unit_paths: Sequence[str]) -> str | None:
        """The text that a proof may quote for a start, or ``None``.

        A bound document, or another manual page of the unit's publisher. The
        unit itself, or the stored parent of a slice, is read by the ordinary
        bases only.
        """

        if citation_path in unit_paths:
            return None
        for path, text in self.texts:
            if path == citation_path and text.strip():
                return text
        manuals = citation_path.split("/")[:_PUBLISHER_DEPTH]
        if (
            self.page_text is None
            or manuals[1:2] != ["manual"]
            or not any(
                path.split("/")[:_PUBLISHER_DEPTH] == manuals for path in unit_paths
            )
        ):
            return None
        return self.page_text(citation_path)


def release_page_text(release: object, citation_path: str) -> str | None:
    """The text of one page of the bound corpus release, or ``None``."""

    if not isinstance(release, LocalCorpusRelease):
        return None
    try:
        return resolve_local_corpus_source(citation_path, release).body
    except (CorpusResolutionError, OSError, TypeError, ValueError):
        return None


def amendment_starts(
    documents: Sequence[object],
    texts: Mapping[str, str],
    page_text: Callable[[str], str | None] | None,
) -> AmendmentStarts:
    """Collect the evidence of the run's bound amendment documents.

    Discovery also binds other provisions of the same act, and documents that
    match by name only. Their ``commencement_date`` can date another provision,
    so it counts only for a document that targets this unit by its citation.
    """

    found = dict(texts)
    commencement: list[date] = []
    for document in documents:
        path = str(getattr(document, "citation_path", "") or "").strip(" /")
        body = getattr(document, "body", None)
        if path and isinstance(body, str) and body.strip():
            found.setdefault(path, body)
        metadata = getattr(document, "metadata", None)
        value = (
            metadata.get("commencement_date")
            if isinstance(metadata, Mapping)
            and getattr(document, "required_for_target", False)
            and getattr(document, "match_tier", None) != "name"
            else None
        )
        if isinstance(value, date):
            value = value.isoformat()
        if isinstance(value, str) and _ISO_DATE.fullmatch(value.strip()):
            try:
                commencement.append(date.fromisoformat(value.strip()))
            except ValueError:
                pass
    return AmendmentStarts(
        tuple(sorted(found.items())),
        tuple(sorted(set(commencement))),
        page_text,
    )


def prints_effective_date(text: str, value: date) -> bool:
    """Whether ``text`` prints ``value`` as the day something is effective.

    "Effective" directly before the full date (``effective_date_phrases``), or
    for the first day of a month ``effective 03/2026`` and ``benefit month of
    03/2026 and ongoing``. The words must open their clause. A printed date
    without them ("updated as of 03/23/2026") dates no start.
    """

    from axiom_encode.harness import start_date_evidence as dates

    for paragraph in re.split(r"\n\s*\n", text):
        folded = " ".join(paragraph.split())
        for match in dates._EFFECTIVE_FULL_DATE.finditer(folded):
            if (
                _opens(folded, match.start())
                and dates._phrase_states(match.group(), value)
                and _year_window(match.group(), value)
            ):
                return True
        if value.day == 1:
            name = dates._month_alternatives(value.month)
            month = (
                rf"(?:0?{value.month}/{value.year:04d}(?![\d/-])"
                rf"|(?-i:{name}),? {value.year:04d}(?!\d))"
            )
            for match in re.finditer(
                rf"\b(?:effective(?: dates?)? ?:? ?(?:(?:in|with|for) )?"
                rf"(?:the month of )?{month}"
                rf"|(?:for the )?benefit month of {month} and ongoing\b)",
                folded,
                re.IGNORECASE,
            ):
                if _opens(folded, match.start()):
                    return True
    return False


def _year_window(phrase: str, value: date) -> bool:
    """A two-digit year ("3/1/26") is a year of this window, of no other century."""

    return f"{value.year:04d}" in phrase or 1950 <= value.year < 2050


def _opens(text: str, start: int) -> bool:
    if _STATEMENT_STARTS.search(text[:start]):
        # A lower-case word can be the rest of a sentence ("130% F.P.L. effective").
        return text[start].isupper()
    return _CLAUSE_OPENS.search(text[:start]) is not None


def amendment_start_supported(
    starts: AmendmentStarts | None,
    rule: object,
    *,
    field: str,
    start: str,
    unit_paths: Sequence[str],
) -> bool:
    """Whether the bound documents support ``start`` of the version ``field``."""

    if starts is None or not _ISO_DATE.fullmatch(start):
        return False
    try:
        value = date.fromisoformat(start)
    except ValueError:
        return False
    if value == _SCAFFOLD_START:
        return False
    if value in starts.commencement_dates:
        return True
    if not isinstance(rule, Mapping):
        return False
    for atom in rule_proof_atoms(rule):
        if str(atom.get("kind") or "").strip() != _ATOM_KIND:
            continue
        source = atom.get("source")
        path = (
            source.get("corpus_citation_path") if isinstance(source, Mapping) else None
        )
        if not isinstance(path, str) or not _names_version(atom, rule, field):
            continue
        quotes = [
            text
            for _name, text in proof_source_evidence_texts(source)
            if prints_effective_date(text, value)
        ]
        if not quotes:
            continue
        page = starts.text_of(path.strip(), unit_paths)
        # The page itself too: a quote can cut "no longer" away.
        if page is not None and prints_effective_date(page, value):
            return True
    return False


def _names_version(
    atom: Mapping[str, Any], rule: Mapping[str, Any], field: str
) -> bool:
    """Whether the atom proves the start of the version of ``field``.

    An atom without a version index proves the start of a rule that has one
    version only.
    """

    location = normalize_proof_location(str(atom.get("path") or ""))
    if location.rpartition(".")[2] in {"effective_to", "to"}:
        return False
    named = _VERSION_INDEX.match(location)
    version = _VERSION_INDEX.match(field)
    if named is not None:
        return version is not None and named.group(1) == version.group(1)
    versions = rule.get("versions")
    return not isinstance(versions, list) or len(versions) <= 1
