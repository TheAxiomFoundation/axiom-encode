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
from named fields of the row metadata, never from titles or text. Whether the
document is in force remains a question for the judge who reads the encoding.

In doubt the switch stops, as ``encode`` does without it. That goes for every file
that :func:`modules_citing` can't read, too. With ``--apply``, :func:`require_new`
runs again under the lock of the installation, because somebody else can write to
the checkout while the draft is made.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from .constants import RULESPEC_ATOMIC_MODULE_ROOTS, RULESPEC_TEST_FILE_SUFFIX
from .corpus_resolver import (
    CorpusResolutionError,
    normalize_corpus_identifier,
    read_bounded_regular_file,
)
from .harness.start_date_evidence import INSTRUMENT_DATE_FIELDS, metadata_start_dates
from .rulespec_citation_paths import citation_rulespec_path

OPTION = "--new-rulemaking-module"

#: The metadata fields that say what kind of document a rulemaking row belongs to,
#: and at which stage it is.
RULEMAKING_STATUS_FIELDS = (
    "document_subtype",
    "document_type",
    "rule_status",
    "status",
    "type",
    "action",
)
#: The one value that names a proposed rule and an emergency rule in force at once.
#: "Proposed emergency rule" is only proposed, so no word is an exception here.
EMERGENCY_AND_PROPOSED_SUBTYPE = "state_register_emergency_and_proposed_rule_notice"
#: Whole words, so "Proposition 65" is none. ``PRORULE`` is the Federal Register's
#: code for a proposed rule; an ANPRM or SNPRM is a notice of proposed rulemaking.
_PROPOSED = re.compile(
    r"(?<![a-z])(?:(?:re)?propos(?:e|ed|es|ing|al|als)|prorule|a?nprm|snprm)(?![a-z])"
)

_MAX_MODULE_BYTES = 10 * 1024 * 1024


def proposed_status_fields(metadata: Mapping[str, Any] | None) -> tuple[str, ...]:
    """The status fields of one row that call the document proposed."""

    found = []
    for name in RULEMAKING_STATUS_FIELDS:
        value = (metadata or {}).get(name)
        if value is None:
            continue
        if name == "document_subtype" and value == EMERGENCY_AND_PROPOSED_SUBTYPE:
            continue
        # "ProposedRule" is two words.
        words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(value)).casefold()
        if _PROPOSED.search(words):
            found.append(name)
    return tuple(found)


def states_one_first_day(metadata: Mapping[str, Any] | None) -> bool:
    """Whether the row states exactly one readable first day in force.

    The fields are those from which the start-date check reads the date of a rule
    itself (:data:`start_date_evidence.INSTRUMENT_DATE_FIELDS`). No other field is
    handed to it.
    """

    stated = {
        name: (metadata or {})[name]
        for name in INSTRUMENT_DATE_FIELDS
        if name in (metadata or {})
    }
    read = metadata_start_dates(stated)
    return len({day for _name, day in read.dates}) == 1 and not read.unreadable_fields


def _is_above(path: str, other: str) -> bool:
    return other.startswith(f"{path}/")


def _pairs(node: yaml.Node, *, depth: int = 0) -> Iterator[tuple[str, yaml.Node]]:
    """Every key and value of a mapping, repeated and merged keys included."""

    if depth > 20:
        raise ValueError("its merge keys are nested too deeply")
    if isinstance(node, yaml.SequenceNode) and depth:
        for item in node.value:
            yield from _pairs(item, depth=depth + 1)
    if not isinstance(node, yaml.MappingNode):
        return
    for key, value in node.value:
        if not isinstance(key, yaml.ScalarNode):
            continue
        if key.value == "<<":
            yield from _pairs(value, depth=depth + 1)
        else:
            yield key.value, value


def _under(nodes: Iterable[yaml.Node], key: str) -> list[yaml.Node]:
    return [value for node in nodes for name, value in _pairs(node) if name == key]


def _mappings(nodes: Iterable[yaml.Node], key: str) -> list[yaml.Node]:
    """The mappings under a key; ``null`` is none, another value is an error."""

    found = [
        node
        for node in _under(nodes, key)
        if not isinstance(node, yaml.ScalarNode) or node.value not in ("", "~", "null")
    ]
    if not all(isinstance(node, yaml.MappingNode) for node in found):
        raise ValueError(f"its `{key}` is no mapping")
    return found


def _cited_documents(text: str) -> tuple[str, ...]:
    """The rulemaking citations in a module's ``source_verification``.

    Raises ``ValueError`` when the file can't be read for sure.
    """

    # A citation of the class holds the word. An escape can hide it.
    if "rulemaking" not in text.casefold() and "\\" not in text:
        return ()
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    try:
        root = yaml.compose(text, Loader=loader)
    except (yaml.YAMLError, ValueError, RecursionError) as exc:
        raise ValueError("it is not valid YAML") from exc
    if not isinstance(root, yaml.MappingNode):
        raise ValueError("it is not a mapping")
    sources = _mappings(_mappings([root], "module"), "source_verification")
    values = _under(sources, "corpus_citation_path")
    for listed in _under(sources, "corpus_citation_paths"):
        values += listed.value if isinstance(listed, yaml.SequenceNode) else [listed]
    cited = []
    for value in values:
        if not isinstance(value, yaml.ScalarNode):
            raise ValueError("a corpus citation in it is not text")
        if "rulemaking" not in value.value.casefold():
            continue
        try:
            path = normalize_corpus_identifier(value.value)
        except (CorpusResolutionError, ValueError):
            path = ""
        # Free text can come out as the path of some other document.
        if path != value.value and path.split("/")[1:2] != ["rulemaking"]:
            raise ValueError(f"its citation {value.value[:200]!r} is unclear")
        cited.append(path)
    return tuple(cited)


def _rule_files(
    checkout: Path, *, is_rule_file: Callable[[Path], bool]
) -> Iterator[Path]:
    """The primary rule files of a checkout, each relative to it.

    A link on the way stops the search. The caller's reader refuses a rule file
    that is a link or another special file itself.
    """

    def refuse(path: Path, reason: str) -> ValueError:
        return ValueError(
            f"{path.relative_to(checkout).as_posix()} can't be searched: {reason}"
        )

    def fail(error: OSError) -> None:
        raise error

    parents = [checkout, *checkout.iterdir()]
    for base in sorted(
        parent / root for parent in parents for root in RULESPEC_ATOMIC_MODULE_ROOTS
    ):
        if not base.parent.is_dir() or not os.path.lexists(base):
            continue
        if base.parent.is_symlink() or base.is_symlink() or not base.is_dir():
            raise refuse(base, "it is no plain folder")
        for folder, folders, names in os.walk(base, onerror=fail):
            folders.sort()
            for name in folders:
                if (path := Path(folder, name)).is_symlink():
                    raise refuse(path, "it is a link")
            for name in sorted(names):
                relative = Path(folder, name).relative_to(checkout)
                if not name.endswith(RULESPEC_TEST_FILE_SUFFIX) and is_rule_file(
                    relative
                ):
                    yield relative


def modules_citing(
    checkout: Path, page: str, *, is_rule_file: Callable[[Path], bool]
) -> tuple[str, ...]:
    """The rule files of a checkout that cite a page of the class ``rulemaking``.

    That is every primary file under the four roots of any jurisdiction whose
    ``source_verification`` names the page, a page under it or a citation above it.
    Raises ``ValueError`` when one of the files can't be read for sure.
    """

    checkout = Path(os.path.abspath(checkout))
    citing = []
    try:
        for relative in _rule_files(checkout, is_rule_file=is_rule_file):
            try:
                raw = read_bounded_regular_file(
                    checkout,
                    checkout / relative,
                    label="rule file",
                    max_bytes=_MAX_MODULE_BYTES,
                )
                cited = _cited_documents(raw.decode("utf-8"))
            except (OSError, ValueError, CorpusResolutionError) as exc:
                raise ValueError(
                    f"{relative.as_posix()} can't be searched: {exc}"
                ) from exc
            if any(
                path == page or _is_above(path, page) or _is_above(page, path)
                for path in cited
            ):
                citing.append(relative.as_posix())
    except OSError as exc:
        raise ValueError(f"the rule files can't be searched: {exc}") from exc
    return tuple(citing)


@dataclass(frozen=True)
class NewRulemakingModule:
    """The page and the three files that a run writes, relative to the checkout."""

    page: str
    module: Path
    companion: Path
    manifest: Path

    @property
    def files(self) -> tuple[Path, Path, Path]:
        return self.module, self.companion, self.manifest


def _refused(page: str, reason: str) -> ValueError:
    return ValueError(f"encode {OPTION} cannot write a module for {page}: {reason}")


def require_new(
    new: NewRulemakingModule,
    *,
    path_exists: Callable[[PurePosixPath], bool],
    citing_modules: Callable[[str], Sequence[str]],
) -> None:
    """Refuse unless none of the files exists and no rule file cites the page."""

    present = [
        path.as_posix()
        for path in new.files
        if path_exists(PurePosixPath(path.as_posix()))
    ]
    if present:
        raise _refused(
            new.page,
            f"{', '.join(present)} exists already; re-encode an existing module "
            "with --replace-rulespec-path",
        )
    try:
        citing = tuple(citing_modules(new.page))
    except ValueError as exc:
        raise _refused(new.page, str(exc)) from exc
    if citing:
        named = ", ".join(citing[:10])
        more = f" and {len(citing) - 10} more" if len(citing) > 10 else ""
        raise _refused(
            new.page,
            f"it is cited already by {named}{more}; re-encode an existing module "
            "with --replace-rulespec-path",
        )


def new_rulemaking_module(
    source_unit: Any,
    *,
    rows: Iterable[Any],
    policy_repo_name: str,
    path_exists: Callable[[PurePosixPath], bool],
    citing_modules: Callable[[str], Sequence[str]],
    companion_path: Callable[[Path], Path],
    manifest_path: Callable[[Path], Path],
) -> NewRulemakingModule:
    """The new module of a page, or a ``ValueError``.

    ``rows`` are the active corpus rows of the page's jurisdiction and class,
    containers included. ``path_exists`` probes one checkout-relative path and
    refuses a link in it. ``citing_modules`` is :func:`modules_citing` for the
    checkout.
    """

    page = str(source_unit.requested)
    if source_unit.amendment_request:
        raise _refused(page, "its corpus row routes it as an amendment")
    row = source_unit.resolved_source.selected_record
    if row is None or row.row.citation_path != page:
        raise _refused(page, "the corpus release has no row of its own for this page")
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
            raise _refused(
                page,
                f"the corpus row {item.row.citation_path} says in "
                f"{', '.join(fields)} that the document is only proposed",
            )
    if not states_one_first_day(row.metadata):
        raise _refused(
            page,
            "its corpus row has to state exactly one first day in force "
            f"({' or '.join(INSTRUMENT_DATE_FIELDS)}, YYYY-MM-DD)",
        )

    module = Path(citation_rulespec_path(page))
    if module.parts[0] != policy_repo_name:
        raise _refused(page, f"{module.as_posix()} is not in {policy_repo_name}/")
    new = NewRulemakingModule(
        page, module, companion_path(module), manifest_path(module)
    )
    require_new(new, path_exists=path_exists, citing_modules=citing_modules)
    return new
