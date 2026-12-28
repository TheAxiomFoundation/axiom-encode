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
runs again right before the first file is created, because somebody else can write
to the checkout while the draft is made. :func:`create_new_files` replaces nothing.
"""

from __future__ import annotations

import os
import re
import stat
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
        # As it stands, and with "ProposedRule" and "NPRMNotice" as two words.
        split = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", str(value))
        if any(_PROPOSED.search(text.casefold()) for text in (str(value), split)):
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


def _under(nodes: Iterable[yaml.Node], key: str) -> list[yaml.Node]:
    """Every value under a key, a repeated key included. A merge is an error."""

    found = []
    for node in nodes:
        for name, value in node.value if isinstance(node, yaml.MappingNode) else ():
            if name.tag == "tag:yaml.org,2002:merge" or name.value == "<<":
                raise ValueError("it merges YAML mappings")
            if name.value == key:
                found.append(value)
    return found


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


def _is_folder(path: Path) -> bool:
    """Whether a plain folder is there. Only "not found" is absence."""

    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(mode):
        raise ValueError(f"{path} can't be searched: it is no plain folder")
    return True


def _rule_files(
    checkout: Path, *, is_rule_file: Callable[[Path], bool]
) -> Iterator[Path]:
    """The primary rule files of a checkout, each relative to it.

    A link on the way stops the search. The caller's reader refuses a rule file
    that is a link or another special file itself.
    """

    def fail(error: OSError) -> None:
        raise error

    for parent in (checkout, *sorted(checkout.iterdir())):
        # Only folders in which a rule file may lie; `docs/policies` is none.
        bases = [
            base
            for root in sorted(RULESPEC_ATOMIC_MODULE_ROOTS)
            if is_rule_file((base := parent / root).relative_to(checkout) / "a.yaml")
        ]
        if not bases or not _is_folder(parent):
            continue
        for base in bases:
            if not _is_folder(base):
                continue
            for folder, folders, names in os.walk(base, onerror=fail):
                folders.sort()
                for name in folders:
                    _is_folder(Path(folder, name))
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
            f"there is already a file at {', '.join(present)}. Look at it by hand: "
            "somebody else wrote it, or an earlier run was stopped halfway",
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
            f"it is cited already by {named}{more}. If one of them is the module of "
            "this page, name it with --replace-rulespec-path",
        )


def require_only_its_files(new: NewRulemakingModule, planned: Iterable[Path]) -> None:
    """Refuse a draft that brings another file, or not both of its own."""

    paths = {path.as_posix() for path in planned}
    own = {new.module.as_posix(), new.companion.as_posix()}
    if paths != own:
        raise _refused(
            new.page,
            "a run writes the module and its companion test and nothing else; "
            f"besides: {', '.join(sorted(paths - own)) or 'none'}, "
            f"missing: {', '.join(sorted(own - paths)) or 'none'}",
        )


def _is_ours(target: Path, descriptor: int) -> bool:
    """Whether a name still leads to the file that this run has created.

    The open descriptor keeps its inode from being given to another file.
    """

    try:
        return os.path.samestat(target.lstat(), os.fstat(descriptor))
    except FileNotFoundError:
        return False


def _create(target: Path, raw: bytes, created: list[tuple[Path, int]]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    created.append((target, descriptor))
    rest = memoryview(raw)
    while rest:
        rest = rest[os.write(descriptor, rest) :]
    os.fchmod(descriptor, 0o644)
    os.fsync(descriptor)


def create_new_files(
    files: Sequence[tuple[Path, bytes]],
    *,
    before: Callable[[], None],
    after: Callable[[], None],
) -> None:
    """Create the files in their order, each only where nothing is, or none of them.

    ``before`` runs right before the first one, ``after`` when all are there. If a
    file can't be created or a check refuses, the files that this call has created
    are removed again: those whose name still leads to the inode that it holds open.
    Their content plays no part. New folders stay.

    Nothing is written down for a later run. After a killed run its files stay, and
    the next run stops at them.
    """

    before()
    created: list[tuple[Path, int]] = []
    try:
        for target, raw in files:
            _create(target, raw, created)
        after()
        for (target, raw), (_target, descriptor) in zip(files, created, strict=True):
            if not _is_ours(target, descriptor) or target.read_bytes() != raw:
                raise RuntimeError(f"{target} changed while it was installed")
    except BaseException as exc:
        stay = []
        for target, descriptor in reversed(created):
            try:
                if _is_ours(target, descriptor):
                    target.unlink()
                    continue
            except OSError:
                pass
            stay.append(target)
        if not isinstance(exc, Exception):
            raise
        reason = (
            f"there is already a file at {exc.filename}"
            if isinstance(exc, FileExistsError)
            else str(exc)
        )
        look = (
            f". This run doesn't remove {', '.join(map(str, stay))}; look at it by hand"
            if stay
            else ""
        )
        raise RuntimeError(f"No new module was installed: {reason}{look}") from exc
    finally:
        for _target, descriptor in created:
            os.close(descriptor)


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
                f"{', '.join(fields)} that something is proposed",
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
