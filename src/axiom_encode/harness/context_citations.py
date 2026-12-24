"""Named pages of the pinned corpus release, as context of one encode.

Some units need a page that stands elsewhere in the corpus: the unit states
"200% of the limit" and another page prints from which date. ``encode
--context-citation <corpus citation path>`` (repeatable) names such a page.

**Where the text comes from.** The operator gives a corpus citation path and
nothing else. The text is resolved in the pinned, signature-checked release of
the run with the resolver that resolves the unit (:func:`given_pages`). A file
path is no citation path and is refused.

**Who gets it.** The encoder prompt, and every generalist review of the
candidate. A review inside the encode knows the citations. A later review
(``review-record create``, a promotion, the replacement lane) holds the
candidate only, so :func:`quoted_pages` reads from the candidate which other
units its proof atoms and interpretation texts quote, and shows those. A page
that a review needs and cannot show raises :class:`ContextCitationError`; it is
never left out in silence. The same holds for a quote under a path that contains
the unit, when the quote is in no text that the reviewer gets.

**What the encode records.** ``context-manifest.json`` names each page with its
corpus row and the digest of its text (:func:`manifest_payload`), and the signed
apply manifest binds the context manifest by its digest. After the model call
the encode compares the record with the text of the release again
(:func:`require_recorded`).

**When a number from a page counts.** The encode's number check reads the unit
text. A number that only a page states counts when a proof atom at that number's
own path gives verified text of a given page (or, without an excerpt, cites it):
``ValidatorPipeline._given_page_source_texts``. All other numbers are refused as
not grounded.

What is NOT checked:

- That a rule takes from a page only what the page says, or that the page was
  needed. That is the work of the reviewer.
- That a date or a condition from a page has a proof atom. Only numbers are
  checked, see above.
- In an encode that also has amendment documents: that a quoted page was given.
  There each cited provision of the release can ground a number, as before.
- In a promotion: which pages the encode got. The context manifest is not part
  of a candidate, so a page that was given and not quoted leaves no trace there.
- Amendment documents that a candidate quotes. The unit's own resolution finds
  them, the reviewer does not get them today, and this module does not change it.
- The start date of a rule. ``start_date_evidence.py`` decides it and does not
  know these pages. In a unit without amendment documents, a start that only a
  page prints has no basis there and is refused. In a unit with amendment
  documents that check refuses the scaffold date only.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING

from axiom_encode.corpus_resolver import (
    CorpusResolutionError,
    LocalCorpusRelease,
    ResolvedCorpusSource,
    require_canonical_corpus_citation_path,
    resolve_local_corpus_source,
)

from .proof_validator import (
    proof_source_citation_paths,
    proof_source_quotes,
    source_contains_proof_evidence,
)
from .surrounding_context import PAGE_BLOCK_TEXT_LIMIT, SurroundingContext

if TYPE_CHECKING:
    from .evals import CorpusSourceUnit

OPTION = "--context-citation"
CONTEXT_PAGES_FILE_NAME = "context-pages.txt"
#: The key of the record in ``context-manifest.json``.
MANIFEST_KEY = "context_pages"


class ContextCitationError(ValueError):
    """A page cannot be given, or is not the page that was recorded."""


@dataclass(frozen=True)
class ContextPage:
    """One resolved page: text of the pinned release, whole."""

    source: ResolvedCorpusSource

    @property
    def citation_path(self) -> str:
        """The named path. A paragraph that is cut out of a longer row keeps its
        own path here; ``source.citation_path`` is then the path of the row."""

        return self.source.requested

    @property
    def body(self) -> str:
        return self.source.body

    @property
    def labelled(self) -> str:
        record = self.source.selected_record
        heading = " ".join(((record.heading if record else None) or "").split())
        label = f"\n[heading: {heading}]" if heading else ""
        return f"--- {self.citation_path} ---{label}\n{self.body.strip()}"


def _inside(path: str, container: str) -> bool:
    """Whether ``path`` is ``container`` or stands below it.

    By whole path segments: ``a/b/c`` is inside ``a/b``, ``a/bc`` is not.
    """

    return (path + "/").startswith(container + "/")


def overlaps(one: str, two: str) -> bool:
    """Whether two citation paths are equal or one contains the other.

    Two blocks of one page, or two paragraphs of one section, do not overlap.
    """

    return _inside(one, two) or _inside(two, one)


def _resolve(citation: str, release: LocalCorpusRelease) -> ContextPage:
    """The page of one citation in ``release``, or a refusal."""

    try:
        path = require_canonical_corpus_citation_path(citation)
        page = ContextPage(resolve_local_corpus_source(path, release))
    except CorpusResolutionError as exc:
        raise ContextCitationError(
            f"context page {citation!r} is not in the pinned corpus release "
            f"{release.name}: {exc}"
        ) from exc
    if not page.body.strip():
        raise ContextCitationError(f"context page {path} has no text in the release")
    return page


def _require_room(pages: Sequence[ContextPage], context: SurroundingContext) -> None:
    """Refuse pages that are too long; a page is never cut."""

    characters = len(context.text) + sum(len(page.body) for page in pages)
    if characters > PAGE_BLOCK_TEXT_LIMIT:
        raise ContextCitationError(
            f"the context pages {', '.join(page.citation_path for page in pages)} "
            f"and the text around the unit have {characters} characters "
            f"(limit {PAGE_BLOCK_TEXT_LIMIT})"
        )


def _is_unit_text(path: str, unit: CorpusSourceUnit) -> bool:
    """Whether ``path`` is the unit, contains it, is a part of it, or stores it."""

    stored = (unit.citation_path, unit.resolved_source.row.citation_path)
    return overlaps(path, unit.requested) or path in stored


def given_pages(
    citations: Iterable[str],
    unit: CorpusSourceUnit,
    context: SurroundingContext,
    release: LocalCorpusRelease,
) -> tuple[ContextPage, ...]:
    """The pages that the operator names for ``unit``, in the given order.

    Every refusal is here, so it is the same before the first model call, in
    each try, and for each review: a path that is malformed or not in
    ``release``, a page without text, a page that overlaps the unit, another
    given page, an amendment document or a block of the text around the unit,
    and pages that are too long. The paths decide (:func:`overlaps`), so a
    sibling paragraph of the unit is a page like any other. An ancestor of the
    unit is refused as text that contains the unit.
    """

    documents = [document.citation_path for document in unit.amendment_documents]
    pages: list[ContextPage] = []
    for citation in citations:
        page = _resolve(citation, release)
        path = page.citation_path
        if _is_unit_text(path, unit):
            reason = "is this unit, contains it, or is a part of it"
        elif any(overlaps(path, other.citation_path) for other in pages):
            reason = "is given twice, or overlaps another given page"
        elif any(overlaps(path, document) for document in documents):
            reason = "is an amendment document that this encode already gets"
        elif any(_inside(path, block) for block in _shown_blocks(context)):
            reason = "is text around the unit that this encode already gets"
        else:
            pages.append(page)
            continue
        raise ContextCitationError(f"context page {path} {reason}")
    _require_room(pages, context)
    return tuple(pages)


def _shown_blocks(context: SurroundingContext) -> list[str]:
    """The blocks that the surrounding context shows whole."""

    return [block.citation_path for block in context.page_blocks]


def quoted_pages(
    rulespec: bytes | str,
    requested: str,
    context: SurroundingContext,
    release: LocalCorpusRelease,
    *,
    given: Sequence[ContextPage] = (),
) -> tuple[ContextPage, ...]:
    """The pages that a candidate quotes and that its review does not yet get.

    A quoted path counts when it does not overlap the unit ``requested``, is in
    no block around it and in no ``given`` page, and in no amendment document of
    the unit. A quote under a path that contains the unit is no page: it must
    stand in the text that the reviewer gets, or this refuses.
    """

    text = rulespec if isinstance(rulespec, str) else rulespec.decode("utf-8")
    known = [*_shown_blocks(context), *(page.citation_path for page in given)]
    paths = proof_source_citation_paths(text)
    outside = [
        path
        for path in paths
        if not overlaps(path, requested)
        and not any(_inside(path, shown) for shown in known)
    ]
    containers = [
        path for path in paths if path != requested and _inside(requested, path)
    ]
    if not outside and not containers:
        return ()
    from .evals import resolve_corpus_source_unit

    unit = resolve_corpus_source_unit(requested, release)
    documents = [document.citation_path for document in unit.amendment_documents]
    pages = tuple(
        _resolve(path, release)
        for path in outside
        if not any(_inside(path, document) for document in documents)
    )
    _require_room((*given, *pages), context)
    shown = [unit.body, *_context_texts(context)]
    shown += [page.body for page in (*given, *pages)]
    _require_shown_quotes(text, containers, shown)
    return pages


def _context_texts(context: SurroundingContext) -> list[str]:
    """Each text around the unit, as the corpus has it."""

    pieces = [piece for item in context.ancestors for piece in item.pieces]
    return pieces + [block.body for block in context.page_blocks]


def _require_shown_quotes(
    rulespec: str, paths: Sequence[str], shown: Sequence[str]
) -> None:
    """Refuse a quote under one of ``paths`` that no ``shown`` text has.

    A citation of such a path without a quote is refused too: nobody can see
    which part of that text it means.
    """

    for path, quote in proof_source_quotes(rulespec):
        if path in paths and not any(
            source_contains_proof_evidence(source_text=text, evidence_text=quote)
            for text in shown
        ):
            raise ContextCitationError(
                f"the candidate cites {path}, which contains this unit, and the "
                f"review does not get the text that it relies on: {quote[:80]!r}"
            )


def with_pages(
    context: SurroundingContext, pages: Iterable[ContextPage]
) -> SurroundingContext:
    """``context`` that also carries ``pages``; the same object without any."""

    pages = tuple(pages)
    return replace(context, cited_pages=pages) if pages else context


def pages_text(pages: Sequence[ContextPage]) -> str:
    return "\n\n".join(page.labelled for page in pages) + "\n" if pages else ""


def manifest_payload(pages: Sequence[ContextPage]) -> dict[str, object]:
    """The record for ``context-manifest.json``; a pure function of the pages."""

    release = pages[0].source
    return {
        "file": CONTEXT_PAGES_FILE_NAME,
        "sha256": hashlib.sha256(pages_text(pages).encode("utf-8")).hexdigest(),
        "corpus_release": {
            "name": release.release_name,
            "content_sha256": release.release_content_sha256,
            "selector_sha256": release.release_selector_sha256,
        },
        "pages": [
            {
                "corpus_citation_path": page.citation_path,
                "row": asdict(page.source.row),
                "text_sha256": page.source.resolved_text_sha256,
            }
            for page in pages
        ],
    }


def require_recorded(record: object, pages: Sequence[ContextPage]) -> None:
    """Refuse a manifest record that is not the record of exactly ``pages``."""

    expected = manifest_payload(pages) if pages else None
    if record != expected:
        raise ContextCitationError(
            f"the context manifest does not record under {MANIFEST_KEY} the "
            "pages of this run with the text of the pinned corpus release"
        )


def recorded_pages(
    record: object, release: LocalCorpusRelease
) -> tuple[ContextPage, ...]:
    """The pages that a manifest record names, resolved again and compared."""

    if record is None:
        return ()
    entries = record.get("pages") if isinstance(record, Mapping) else None
    if not isinstance(entries, list) or not all(
        isinstance(entry, Mapping)
        and isinstance(entry.get("corpus_citation_path"), str)
        for entry in entries
    ):
        raise ContextCitationError(f"the manifest record {MANIFEST_KEY} is malformed")
    pages = tuple(_resolve(entry["corpus_citation_path"], release) for entry in entries)
    require_recorded(record, pages)
    return pages


def encoder_guidance(context: SurroundingContext | None) -> str:
    """The encoder prompt section; empty when no page is given."""

    pages = context.cited_pages if context is not None else ()
    if not pages:
        return ""
    return f"""
Context pages (`./{CONTEXT_PAGES_FILE_NAME}`): other pages of the same corpus release
that were named for this unit. Each stands under its corpus citation path. A page
can state the value, the period or the condition that this unit refers to, and it
can also have nothing for this unit.
- The unit to encode is still `./source.txt` alone. Do not encode the rules of a
  page, and do not add a rule because only a page states it.
- A rule of this unit may take a value or a date from a page only with a source
  proof atom that quotes the page verbatim, with `corpus_citation_path` set to that
  page's path below. Never quote a page under this unit's own path. The rule still
  needs its own proof excerpt from this unit. Text in square brackets on a line of
  its own is a label, not source text.
- Do not defer a rule, and do not require an import, only because its value, date
  or condition is printed on a page and not in `./source.txt`.
- For these pages, the lines above decide where a later rule of this prompt says
  that another unit gives evidence for a bound or an `else: 0` only. The start-date
  rules of this prompt still decide each `effective_from`: a date that a page
  prints is a start only where those rules permit it.
- When a page and this unit state different values for the same thing, use the
  unit's value for the period that the unit covers.
=== BEGIN {CONTEXT_PAGES_FILE_NAME} ===
{pages_text(pages).rstrip()}
=== END {CONTEXT_PAGES_FILE_NAME} ===
"""


def reviewer_guidance(context: SurroundingContext | None) -> str:
    """The reviewer's section on the pages; empty when there is none."""

    pages = context.cited_pages if context is not None else ()
    if not pages:
        return ""
    return f"""

Context pages: other pages of the same corpus release that were named for this source slice or that the RuleSpec quotes, each under its corpus citation path. They are authoritative text, and they are NOT part of the slice.
- BLOCKING: a rule takes a value, a date or a condition from a page that the page does not state, or that the page states for another case than the slice's; or it does so without a proof atom that quotes the page under the page's path.
- NOT blocking: the RuleSpec does not encode the other rules, amounts or conditions of a page, or does not use a page at all.
- For these points, this section decides over a general rule on text outside the slice.
=== BEGIN CONTEXT PAGES ===
{pages_text(pages).rstrip()}
=== END CONTEXT PAGES ==="""
