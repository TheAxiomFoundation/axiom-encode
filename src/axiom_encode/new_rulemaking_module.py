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
to the checkout while the draft is made. :func:`create_new_files` replaces nothing
and deletes only its own unpublished files. One ``encode`` at a time should run in a
checkout.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from .constants import RULESPEC_ATOMIC_MODULE_ROOTS, RULESPEC_TEST_FILE_SUFFIX
from .corpus_materialize import _identity, _identity_at_path, _open_directories
from .corpus_resolver import (
    CorpusResolutionError,
    normalize_corpus_identifier,
    read_bounded_regular_file,
)
from .harness.proof_validator import _typographic_excerpt_text
from .harness.start_date_evidence import (
    INSTRUMENT_DATE_FIELDS,
    MONTH_ONLY_SUFFIX,
    metadata_start_dates,
)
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
#: Parts of words, looked for in the letters alone, so "PROPOSEDRULE" and "pro-posed"
#: count; "Proposition 65" holds none of them. ``PRORULE`` is the Federal Register's
#: code for a proposed rule.
_PROPOSED = ("propose", "proposal", "proposing", "prorule")
#: A notice of proposed rulemaking (ANPRM and SNPRM are others).
_NPRM = "nprm"
#: What a line of a status field may hold, after the normal form of an excerpt.
_PLAIN = re.compile(r"[A-Za-z0-9 _.,;:()/'\"&-]*")

_MAX_MODULE_BYTES = 10 * 1024 * 1024


def proposed_status_fields(metadata: Mapping[str, Any] | None) -> tuple[str, ...]:
    """The status fields of one row that call the document proposed."""

    found = []
    for name in RULEMAKING_STATUS_FIELDS:
        value = (metadata or {}).get(name)
        if not isinstance(value, str):
            continue
        if name == "document_subtype" and value == EMERGENCY_AND_PROPOSED_SUBTYPE:
            continue
        # Without soft hyphens and other characters that nobody sees.
        text = _typographic_excerpt_text(value).casefold()
        letters = re.sub(r"[^a-z]", "", text)
        if _NPRM in text or any(word in letters for word in _PROPOSED):
            found.append(name)
    return tuple(found)


def _is_plain(value: Any) -> bool:
    """Whether a value is text that can be read for sure.

    It holds only plain letters, digits, blanks and common signs, and no line of it
    ends with a hyphen, which can divide a word.
    """

    return isinstance(value, str) and all(
        _PLAIN.fullmatch(_typographic_excerpt_text(line))
        and not _typographic_excerpt_text(line.replace("\u00ad", "-"))
        .rstrip()
        .endswith("-")
        for line in value.splitlines()
    )


def unread_status_fields(metadata: Mapping[str, Any] | None) -> tuple[str, ...]:
    """The status fields of one row whose value can't be read for sure."""

    return tuple(
        name
        for name in RULEMAKING_STATUS_FIELDS
        if (value := (metadata or {}).get(name)) is not None and not _is_plain(value)
    )


def states_one_first_day(metadata: Mapping[str, Any] | None) -> bool:
    """Whether the row states exactly one readable first day in force.

    The fields are those from which the start-date check reads the date of a rule
    itself (:data:`start_date_evidence.INSTRUMENT_DATE_FIELDS`), each with its marker
    for a month without a day, which has to fit. No other field is handed to it.
    """

    stated = {
        name: (metadata or {})[name]
        for field in INSTRUMENT_DATE_FIELDS
        for name in (field, field + MONTH_ONLY_SUFFIX)
        if name in (metadata or {})
    }
    read = metadata_start_dates(stated)
    return len({day for _name, day in read.dates}) == 1 and not read.unreadable_fields


def _is_above(path: str, other: str) -> bool:
    return other.startswith(f"{path}/")


def _citations(root: yaml.Node) -> Iterator[str]:
    """Every value of a citation field, wherever the field stands in a module.

    So a citation in a proof or an interpretation counts as one in
    ``source_verification`` does, and no list of places can fall behind the
    validator's. A repeated key counts each time.
    """

    todo, seen = [root], set()
    while todo:
        node = todo.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, yaml.SequenceNode):
            todo += node.value
        if not isinstance(node, yaml.MappingNode):
            continue
        for key, value in node.value:
            if key.tag == "tag:yaml.org,2002:merge" or key.value == "<<":
                raise ValueError("it merges YAML mappings")
            todo += (key, value)
            if key.value not in ("corpus_citation_path", "corpus_citation_paths"):
                continue
            for item in (
                value.value if isinstance(value, yaml.SequenceNode) else [value]
            ):
                if not isinstance(item, yaml.ScalarNode):
                    raise ValueError("a corpus citation in it is not text")
                yield item.value


def _cited_documents(text: str) -> tuple[str, ...]:
    """The rulemaking citations of a module.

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
    cited = []
    for value in _citations(root):
        if "rulemaking" not in value.casefold():
            continue
        try:
            path = normalize_corpus_identifier(value)
        except (CorpusResolutionError, ValueError):
            path = ""
        # A path, or RuleSpec's other spelling of one (`us:statutes/...`). Free text
        # can come out as the path of some other document. A file name keeps its
        # ending here, and other readers take it off.
        text = value.strip().strip("/")
        clear = path == text or ":" in text.split("/")[0]
        if not path or not clear or text.casefold().endswith(".yaml"):
            raise ValueError(f"its citation {value[:200]!r} is unclear")
        cited.append(path)
    return tuple(cited)


def _is_folder(path: Path, *, or_file: bool = False) -> bool:
    """Whether a plain folder is there. Only "not found" is absence.

    With ``or_file`` a plain file is none either; else it is an error, as a link is.
    """

    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    if or_file and stat.S_ISREG(mode):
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
        if not bases or not _is_folder(parent, or_file=True):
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

    That is every primary file under the four roots of any jurisdiction that names
    the page, a page under it or a citation above it in a citation field.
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


def _require_as_written(checkout: Path, files: Iterable[tuple[Path, bytes]]) -> None:
    """Read the files again, from the root of the checkout on."""

    for path, raw in files:
        try:
            there = read_bounded_regular_file(
                checkout,
                checkout / path,
                label="installed file",
                max_bytes=max(len(raw), _MAX_MODULE_BYTES),
            )
        except (OSError, CorpusResolutionError) as exc:
            raise ValueError(f"{path.as_posix()} can't be read again: {exc}") from exc
        if there != raw:
            raise ValueError(f"somebody else has changed {path.as_posix()}")


def _create(
    checkout: Path,
    path: Path,
    raw: bytes,
    *,
    earlier: Sequence[tuple[Path, bytes]],
    created: list[str],
) -> None:
    """Create one file, only where nothing is, without following a link.

    The file is written whole under a private name in its folder. Its own name is
    then a hard link, which fails where something stands. So no bytes of anybody
    else are replaced, and no half file stands at ``path``.
    """

    private = f".{path.name[:40]}.{os.getpid()}.{os.urandom(6).hex()}.part"
    made: list[tuple[int, str]] = []
    # Runs every step, the last one first, also when one of them fails.
    with ExitStack() as cleanup:
        try:
            folder = _open_directories(checkout, PurePosixPath(path.parent), made)
        finally:
            for descriptor, _name in made:
                cleanup.callback(os.close, descriptor)
        cleanup.callback(os.close, folder)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        with os.fdopen(os.open(private, flags, 0o600, dir_fd=folder), "wb") as file:
            cleanup.callback(os.unlink, private, dir_fd=folder)
            file.write(raw)
            file.flush()
            os.fchmod(file.fileno(), 0o644)
            os.fsync(file.fileno())
        _require_as_written(checkout, earlier)
        if _identity_at_path(checkout, PurePosixPath(path.parent)) != _identity(
            os.fstat(folder)
        ):
            raise ValueError(f"the folder of {path.as_posix()} has been moved")
        try:
            os.link(
                private,
                path.name,
                src_dir_fd=folder,
                dst_dir_fd=folder,
                follow_symlinks=False,
            )
        except FileExistsError as exc:
            raise ValueError(f"there is already a file at {path.as_posix()}") from exc
        created.append(path.as_posix())


def create_new_files(
    checkout: Path,
    files: Sequence[tuple[Path, bytes]],
    *,
    before: Callable[[], None],
    after: Callable[[], None],
) -> None:
    """Create the files in their order, each only where nothing is.

    ``files`` are relative to the checkout. ``before`` runs right before the first
    one, ``after`` when all are there. Right before each file gets its name, the
    earlier ones are read again.

    No file of anybody else is replaced or deleted. If a step fails, the files that
    are there stay, the error names them, and the next run stops at them. The next run
    stops at the files of a killed run, too. Such a run can also leave its private
    file (``.<name>.<number>.<random>.part``), which is no rule file.
    """

    before()
    created: list[str] = []
    try:
        for number, (path, raw) in enumerate(files):
            _create(checkout, path, raw, earlier=files[:number], created=created)
        after()
    except Exception as exc:
        left = (
            f"This run has created {', '.join(created)} and removes nothing. Look at "
            "each of them by hand, and delete it before the next run only if nobody "
            "else has changed it."
            if created
            else "This run has created no file."
        )
        raise RuntimeError(f"The installation stopped: {exc}. {left}") from exc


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
        unread = unread_status_fields(item.metadata)
        if unread:
            raise _refused(
                page,
                f"the corpus row {item.row.citation_path} holds a value in "
                f"{', '.join(unread)} that can't be read for sure: only text of plain "
                "letters, digits, blanks and common signs, with no hyphen at the end "
                "of a line",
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
