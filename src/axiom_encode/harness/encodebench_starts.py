"""Start dates of a reference unit: what is expected, and the audit of a module.

A gate pass can state an ``effective_from`` that nothing in the unit supports.
The audit of reference v1 does not see it. This module adds three findings:

* ``start_without_basis``: the validator's own start-basis rule
  (:func:`~axiom_encode.harness.start_date_evidence.start_basis_issues`)
  refuses the start;
* ``start_forbidden``: a start is on a date the unit forbids. ``0001-01-01``
  is forbidden for every unit;
* ``start_outside_only``: the unit lists its only right dates, and a start is
  on another one.

The basis rule needs what the encode had: the source attestation, the unit
text and the context manifest of the attempt's workspace, and the corpus
release. When one of them is gone or differs, the audit is *not measured* and
says why. It is never a pass.

The expectations stand in ``expect.starts`` of a v2 reference file. For the
frozen v1 file they stand in a second file that names the digest of the first
(:func:`load_starts`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from datetime import date
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import yaml

from axiom_encode import __version__
from axiom_encode.corpus_resolver import CorpusResolutionError, LocalCorpusRelease
from axiom_encode.harness import (
    amendment_start_evidence,
    start_date_evidence,
    surrounding_context,
    text_number_forms,
    text_unchanged_since,
)
from axiom_encode.harness.amendment_start_evidence import (
    amendment_starts,
    release_page_text,
)
from axiom_encode.harness.publisher_history_notes import corpus_publisher_history_notes

if TYPE_CHECKING:
    from axiom_encode.harness.encodebench_reference import Reference

#: The bound corpus release, or the reason why there is none.
BoundRelease = LocalCorpusRelease | str
NO_RELEASE = "no corpus release was given"

STARTS_SCHEMA = "axiom-encode/encodebench-starts/v1"
SCAFFOLD = start_date_evidence.SCAFFOLD_START.isoformat()

CHECK_WITHOUT_BASIS = "start_without_basis"
CHECK_FORBIDDEN = "start_forbidden"
CHECK_OUTSIDE_ONLY = "start_outside_only"


class StartsError(ValueError):
    """Start expectations, or a corpus release, that cannot be used."""


# -- expectations ----------------------------------------------------------------


@dataclass(frozen=True)
class StartExpectation:
    """What the starts of one unit must be."""

    basis_required: bool
    only: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = (SCAFFOLD,)


def default_starts(computed: bool) -> StartExpectation:
    """A unit that says nothing: a computed unit needs a basis for every start."""
    return StartExpectation(basis_required=computed)


def is_calendar_date(value: Any) -> bool:
    """A real date as the string ``YYYY-MM-DD``, in no other ISO form."""
    try:
        return isinstance(value, str) and date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _dates(value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise StartsError(f"{where}: needs a non-empty list of dates")
    for item in value:
        if not is_calendar_date(item):
            raise StartsError(f"{where}: {item!r} is not a YYYY-MM-DD date")
    if len(set(value)) != len(value):
        raise StartsError(f"{where}: a date repeats")
    return tuple(value)


def parse_starts(
    value: Any, where: str, *, present: Sequence[str] = ()
) -> StartExpectation:
    """Read one ``starts`` mapping. ``present``: the dates that must appear.

    ``basis: required`` is the only value of ``basis``, so that no unit can
    switch the rule off.
    """
    if not isinstance(value, dict):
        raise StartsError(f"{where}: expected a mapping")
    unknown = set(value) - {"basis", "only", "forbidden"}
    if unknown:
        raise StartsError(f"{where}: unknown keys {sorted(unknown)}")
    if value.get("basis") != "required":
        raise StartsError(f"{where}.basis: must be 'required'")
    only = _dates(value["only"], f"{where}.only") if "only" in value else ()
    forbidden = (
        _dates(value["forbidden"], f"{where}.forbidden") if "forbidden" in value else ()
    )
    every = (SCAFFOLD, *(d for d in forbidden if d != SCAFFOLD))
    both = sorted((set(only) | set(present)) & set(every))
    if both:
        raise StartsError(f"{where}: {both} is expected and forbidden")
    if only and set(present) - set(only):
        raise StartsError(
            f"{where}.only: leaves out {sorted(set(present) - set(only))}, which "
            "the unit expects"
        )
    return StartExpectation(basis_required=True, only=only, forbidden=every)


def expected_dates(expect: Mapping[str, Any]) -> list[str]:
    """Every date on which ``expect`` asks for a rule version."""
    dates = list(expect.get("effective_from") or [])
    dates += [v.get("effective_from") for v in expect.get("values") or []]
    return sorted({d for d in dates if d})


def load_starts(
    path: Path, reference: "Reference"
) -> tuple[dict[str, StartExpectation], str]:
    """Start expectations of a frozen v1 file, and the digest of this file.

    The file names the digest of the reference file and every unit of it, in
    its order: a unit cannot be left out by accident.
    """
    raw = Path(path).read_bytes()
    data = yaml.safe_load(raw)
    if not isinstance(data, dict) or set(data) != {
        "schema",
        "reference_sha256",
        "units",
    }:
        raise StartsError(f"{path}: needs schema, reference_sha256 and units")
    if data["schema"] != STARTS_SCHEMA:
        raise StartsError(
            f"{path}: schema {data['schema']!r}, expected {STARTS_SCHEMA}"
        )
    if data["reference_sha256"] != reference.sha256:
        raise StartsError(f"{path}: written for another reference file")
    units = data["units"]
    if not isinstance(units, list) or not all(
        isinstance(u, dict) and set(u) == {"citation", "starts"} for u in units
    ):
        raise StartsError(f"{path}: each unit needs citation and starts")
    if [u["citation"] for u in units] != reference.citations:
        raise StartsError(f"{path}: the units differ from the reference units")
    return {
        entry["citation"]: parse_starts(
            entry["starts"],
            f"{path}: {entry['citation']}",
            present=expected_dates(unit["expect"]),
        )
        for entry, unit in zip(units, reference.units)
    }, hashlib.sha256(raw).hexdigest()


# -- audit -------------------------------------------------------------------------


@dataclass(frozen=True)
class StartAudit:
    """Findings on the starts of one module.

    ``not_measured`` says why the basis rule could not run. The findings on
    listed dates stand also then.
    """

    findings: list[dict[str, str]] = field(default_factory=list)
    not_measured: str | None = None


def bind_release(
    corpus: Path, pins: Mapping[str, Any], trust_roots: Path
) -> LocalCorpusRelease:
    """The pinned release of a corpus clone, checked with the runtime's key."""
    try:
        roots = json.loads(Path(trust_roots).read_text(encoding="utf-8"))
        key = roots["corpus_release_ed25519_public_key"]
        return LocalCorpusRelease(
            Path(corpus), pins["release"], pins["release_content_sha256"], key
        )
    except (CorpusResolutionError, OSError, KeyError, TypeError, ValueError) as exc:
        raise StartsError(f"the corpus release cannot be bound: {exc}") from exc


def basis_code() -> dict[str, str]:
    """The code that decides the basis: package version and digest of the rule."""
    digest = hashlib.sha256()
    for module in (
        start_date_evidence,
        amendment_start_evidence,
        surrounding_context,
        text_number_forms,
        text_unchanged_since,
    ):
        digest.update(Path(module.__file__).read_bytes())
    return {"folded_with": __version__, "rule_sha256": digest.hexdigest()}


def _amendment_documents(
    workspace: Path, citation: str, release: LocalCorpusRelease
) -> tuple[Any, ...]:
    """The amendment documents that the validator had, bound as it binds them.

    Only the documents in the workspace count. The validator does not get the
    ones that the size limit dropped (``dropped_amendment_documents``). A
    document that the release or the workspace does not confirm raises
    ``ValueError``. So does a workspace whose documents all show no text: the
    encode still had a context there, and a re-check has none.
    """
    from axiom_encode.harness import evals

    path = workspace / "context-manifest.json"
    visible = evals._amendment_documents_visible_in_context_manifest(
        evals.resolve_corpus_source_unit(citation, release).amendment_documents,
        path,
        expected_manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    if not visible:
        raise ValueError("no amendment document shows its text")
    return visible


def _workspace(module_path: Path) -> Path | None:
    """The one kept workspace of the attempt that wrote this module.

    An attempt encodes one unit. The attestation in the workspace names it, and
    the rule refuses to read another one, so the folder name is not compared.
    """
    attempt = next(
        (p for p in Path(module_path).parents if (p / "timing.json").is_file()), None
    )
    if attempt is None:
        return None
    found = list(attempt.glob("generated/_eval_workspaces/*/*/workspace"))
    return found[0] if len(found) == 1 else None


def _basis_findings(
    payload: Mapping[str, Any],
    raw: str,
    citation: str,
    source: str,
    module_path: Path,
    release: LocalCorpusRelease,
) -> tuple[list[dict[str, str]], str | None]:
    workspace = _workspace(module_path)
    if workspace is None:
        return [], "the attempt kept no workspace, or several"
    metadata = json.loads(
        (workspace / "source-metadata.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (workspace / "context-manifest.json").read_text(encoding="utf-8")
    )
    documents: tuple[Any, ...] = ()
    if any(i["kind"] == "corpus_amendment_act" for i in manifest["context_files"]):
        try:
            documents = _amendment_documents(workspace, citation, release)
        except (OSError, KeyError, TypeError, ValueError):
            return [], "the amendment documents cannot be bound"
    text = (workspace / "source.txt").read_text(encoding="utf-8").strip()
    if text != source.strip():
        return [], "the encode saw another source text"
    evidence = start_date_evidence.candidate_start_date_evidence(
        citation, metadata, release, amendment_context=bool(documents)
    )
    if documents:
        evidence = replace(
            evidence,
            amendment_starts=amendment_starts(
                documents, {}, partial(release_page_text, release)
            ),
        )
    if evidence.stated_metadata is None:
        # The rule would refuse a start that the unread row metadata supports.
        return [], "the attested row is not in the bound release"
    if corpus_publisher_history_notes(citation, release) is not None:
        # The validator does not apply the rule here: the start comes from the
        # publisher's amendment notes. The listed dates are still checked.
        return [], None
    issues = start_date_evidence.start_basis_issues(
        payload,
        text,
        corpus_citation_path=citation,
        evidence=evidence,
        raw_content=raw,
    )
    return [
        {
            "check": CHECK_WITHOUT_BASIS,
            "id": str(issue.found),
            "detail": str(issue.check),
        }
        for issue in issues
    ], None


def audit_starts(
    module_path: Path,
    citation: str,
    expectation: StartExpectation,
    *,
    source: str | None,
    release: BoundRelease,
) -> StartAudit:
    """Audit every stated start of one gate-pass module."""
    try:
        raw = Path(module_path).read_text(encoding="utf-8")
        payload = yaml.safe_load(raw)
        if not isinstance(payload, dict):
            return StartAudit(not_measured="the module is no mapping")
        # The starts as the engine reads them; without evidence no basis.
        starts = sorted(
            {
                str(record.effective_from)
                for record in start_date_evidence.module_start_bases(
                    payload,
                    source or "",
                    evidence=start_date_evidence.StartDateEvidence(None, None),
                    raw_content=raw,
                )
            }
        )
    except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        return StartAudit(not_measured=f"the starts cannot be read: {exc}")
    findings = [
        {"check": CHECK_FORBIDDEN, "id": start, "detail": ""}
        for start in starts
        if start in expectation.forbidden
    ]
    if expectation.only:
        findings += [
            {"check": CHECK_OUTSIDE_ONLY, "id": start, "detail": ""}
            for start in starts
            if start not in expectation.only
        ]
    if not expectation.basis_required:
        return StartAudit(findings)
    if isinstance(release, str):
        return StartAudit(findings, release)
    if source is None:
        return StartAudit(findings, "no source text was given")
    try:
        baseless, reason = _basis_findings(
            payload, raw, citation, source, Path(module_path), release
        )
    except (
        CorpusResolutionError,
        OSError,
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
    ) as exc:
        return StartAudit(findings, f"the basis rule failed: {type(exc).__name__}")
    return StartAudit(findings + baseless, reason)
