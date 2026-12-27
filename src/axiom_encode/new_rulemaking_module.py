"""The conditions of ``encode --new-rulemaking-module``.

A page of the class ``rulemaking`` (``<jurisdiction>/rulemaking/...``: a Federal
Register document, a state register notice) has no default module path, so
``encode`` stops. The switch allows one new module for such a page, at exactly
the path that :func:`rulespec_citation_paths.citation_rulespec_path` derives from
the citation (``<jurisdiction>/policies/rulemaking/...``). Promotion, the merge
guard and the review records derive the same path.

The stop is there for a reason: a register prints proposed rules too, and a
proposed rule is not law. So the page's own corpus row has to state a first day in
force, and no row of the document may say that it is only proposed. Both are read
from row metadata, never from sentences. Whether the document is in force remains
a question for the judge who reads the encoding.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from .harness.start_date_evidence import INSTRUMENT_DATE_FIELDS, metadata_start_dates
from .rulespec_citation_paths import citation_rulespec_path

OPTION = "--new-rulemaking-module"

#: The metadata fields that say what kind of document a rulemaking row belongs to.
#: The corpus ingest writes the first two; the last two are the Federal Register's.
RULEMAKING_STATUS_FIELDS = ("document_subtype", "rule_status", "type", "action")
#: The one value that names a proposed rule and an emergency rule in force at once.
#: "Proposed emergency rule" is only proposed, so no word is an exception here.
EMERGENCY_AND_PROPOSED_SUBTYPE = "state_register_emergency_and_proposed_rule_notice"


def proposed_status_fields(metadata: Mapping[str, Any] | None) -> tuple[str, ...]:
    """The status fields of one row that call the document proposed."""

    found = []
    for name in RULEMAKING_STATUS_FIELDS:
        value = (metadata or {}).get(name)
        if value is None:
            continue
        if name == "document_subtype" and value == EMERGENCY_AND_PROPOSED_SUBTYPE:
            continue
        if "propos" in str(value).casefold():
            found.append(name)
    return tuple(found)


def states_one_first_day(metadata: Mapping[str, Any] | None) -> bool:
    """Whether the row states exactly one readable first day in force.

    The fields are those from which the start-date check reads the date of a rule
    itself (:data:`start_date_evidence.INSTRUMENT_DATE_FIELDS`).
    """

    read = metadata_start_dates(metadata)
    days = {day for name, day in read.dates if name in INSTRUMENT_DATE_FIELDS}
    return len(days) == 1 and not set(INSTRUMENT_DATE_FIELDS).intersection(
        read.unreadable_fields
    )


def _is_above(path: str, other: str) -> bool:
    return other.startswith(f"{path}/")


def new_rulemaking_module_path(
    source_unit: Any,
    *,
    rows: Iterable[Any],
    policy_repo_name: str,
    path_exists: Callable[[PurePosixPath], bool],
    citing_modules: Callable[[Sequence[str]], Sequence[str]],
    companion_path: Callable[[Path], Path],
    manifest_path: Callable[[Path], Path],
) -> Path:
    """The new module's path in its content root, or a ``ValueError``.

    ``rows`` are the active corpus rows of the page's jurisdiction and class,
    containers included. ``path_exists`` probes one checkout-relative path and
    refuses a link in it. ``citing_modules`` returns the modules that cite the
    page, a page under it, or one of the given pages above it.
    """

    page = str(source_unit.requested)
    refuse = f"encode {OPTION} cannot write a module for {page}: "
    if source_unit.amendment_request:
        raise ValueError(refuse + "its corpus row routes it as an amendment")
    row = source_unit.resolved_source.selected_record
    if row is None or row.row.citation_path != page:
        raise ValueError(
            refuse + "the corpus release has no row of its own for this page"
        )
    # The rows above and below belong to the same document.
    document = [
        item
        for item in rows
        if _is_above(item.row.citation_path, page)
        or _is_above(page, item.row.citation_path)
    ]
    for item in (row, *document):
        fields = proposed_status_fields(item.metadata)
        if fields:
            raise ValueError(
                refuse + f"the corpus row {item.row.citation_path} says in "
                f"{', '.join(fields)} that the document is only proposed"
            )
    if not states_one_first_day(row.metadata):
        raise ValueError(
            refuse + "its corpus row has to state exactly one first day in force "
            f"({' or '.join(INSTRUMENT_DATE_FIELDS)}, YYYY-MM-DD)"
        )

    module = Path(citation_rulespec_path(page))
    if module.parts[0] != policy_repo_name:
        raise ValueError(refuse + f"{module.as_posix()} is not in {policy_repo_name}/")
    present = [
        path.as_posix()
        for path in (module, companion_path(module), manifest_path(module))
        if path_exists(PurePosixPath(path.as_posix()))
    ]
    if present:
        raise ValueError(
            refuse + f"{', '.join(present)} exists already; re-encode an existing "
            "module with --replace-rulespec-path"
        )
    above = tuple(
        item.row.citation_path
        for item in document
        if _is_above(item.row.citation_path, page)
    )
    citing = tuple(citing_modules(above))
    if citing:
        raise ValueError(
            refuse + f"it is cited already by {', '.join(citing)}; re-encode an "
            "existing module with --replace-rulespec-path"
        )
    return Path(*module.parts[1:])
