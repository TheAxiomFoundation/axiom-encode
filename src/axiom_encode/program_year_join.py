"""Give the composer and the engine the corpus that the program build gives them.

A program can import two fiscal years of one document. Both years use the same
rule names, so the engine refuses the program as it stands. The rulespec-us
program build (``tools/build_program_artifacts.py``, rulespec-us#4027) joins the
two years into one rule with dated versions in a staged copy of the corpus. A
validator that composes a program must do the same; without it, it refuses a
program that the build accepts.

The rule of the join, and every refusal, is ``dated_rule_join``. That file is a
byte copy of ``tools/dated_rule_join.py`` in rulespec-us. The code comes from
this package and never from the checkout, because a checkout under validation is
data. A checkout whose own copy differs is refused: the build would join by
another rule than the one checked here.

A program that reaches at most one year of each declared series is not touched:
``stage_joined_checkout`` returns None and nothing is written. What such a
program gets wrong is reported by the composer or the engine, as before. Only
when two years are reached must every module of the program be readable here,
because the engine could otherwise load a module that the join did not check.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import yaml

from . import dated_rule_join
from .dated_rule_join import DatedRuleJoinError
from .yaml_serialization import safe_dump_yaml

# The build's own copy of the rule, relative to a country checkout.
CHECKOUT_RULE_PATH: Final = Path("tools") / "dated_rule_join.py"
# The staged checkout sits beside the composed program, under this directory.
STAGE_DIRECTORY: Final = "year-joined"
_SCOPE_FILTERS: Final = frozenset({"jurisdictions", "include", "exclude"})
_MODULE_SUFFIX: Final = ".yaml"
# One spelling for a module, and no way out of a root: the target comes from the
# checkout, and a joined module is written to the path it names.
_JURISDICTION: Final = re.compile(r"[a-z]{2}(?:-[a-z0-9]+)*")
_PATH_PART: Final = re.compile(r"""(?!\.{1,2}$)[^/\\#"'\x00-\x1f]+""")


@dataclass(frozen=True)
class JoinedCheckout:
    """A staged copy of the checkout in which the years are joined."""

    root: Path
    spec: Path
    scope: frozenset[str]
    # Every rule name that a module of a joined year defines.
    year_names: frozenset[str]
    report: tuple[Mapping[str, Any], ...]


def stage_joined_checkout(
    checkout: Path,
    spec: Path,
    work: Path,
    *,
    dependency_roots: Sequence[Path] = (),
) -> JoinedCheckout | None:
    """Stage the checkout for one ProgramSpec, or None when nothing is joined.

    Raises ``DatedRuleJoinError`` when the program reaches two years and the
    rule does not allow the join. ``work`` holds at most one staged checkout;
    one of an earlier program is removed first. A ``spec`` outside the checkout
    stays where it is, and then no program file of the checkout is read.
    """
    checkout, spec = Path(checkout).resolve(), Path(spec).resolve()
    # The engine refuses a root that is an alias of its own path.
    stage_parent = Path(work).resolve() / STAGE_DIRECTORY
    if stage_parent.is_symlink():
        raise DatedRuleJoinError(f"{STAGE_DIRECTORY} is a symbolic link")
    if stage_parent.exists():
        shutil.rmtree(stage_parent)

    declaration = checkout / dated_rule_join.SERIES_PATH
    if not declaration.exists() and not declaration.is_symlink():
        return None
    try:
        series = dated_rule_join.load_series(checkout)
    except (OSError, ValueError) as error:
        raise DatedRuleJoinError(f"{dated_rule_join.SERIES_PATH}: {error}") from error

    modules = _Modules((checkout, *dependency_roots))
    scope = dated_rule_join.import_closure(_spec_targets(spec), _Imports(modules))
    join = _join_scope(checkout, series, scope, modules)
    if join is None:
        return None

    for target in join.payloads:
        source = modules.files[target]
        if source != _module_file(checkout, target):
            raise DatedRuleJoinError(f"{target} is not a module of this checkout")
        dated_rule_join.refuse_scalars_a_rewrite_changes(source)

    # The engine resolves a checkout by its name, so the copy keeps it.
    root = stage_parent / checkout.name
    _copy_yaml_tree(checkout, root, programs=checkout in spec.parents)
    for target in scope:
        source, destination = modules.files[target], _module_file(root, target)
        if source == _module_file(checkout, target) and not destination.exists():
            # Below a directory that the tree copy leaves out.
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
    for target, payload in join.payloads.items():
        _module_file(root, target).write_text(
            safe_dump_yaml(dict(payload), sort_keys=False, width=4096)
        )
    return JoinedCheckout(
        root=root,
        spec=root / spec.relative_to(checkout) if checkout in spec.parents else spec,
        scope=frozenset(scope),
        year_names=frozenset(
            str(rule["name"])
            for target in join.payloads
            for rule in modules[target].get("rules") or ()
        ),
        report=join.report,
    )


def join_program_years(
    checkout: Path, series: Sequence[dated_rule_join.Series], scope: Sequence[str]
) -> dated_rule_join.Join | None:
    """The years that ``scope`` joins, for a caller that writes no staged copy.

    It is the join of ``stage_joined_checkout``, with the same refusals.
    ``scope`` is the import closure of the program.
    """
    return _join_scope(checkout, series, scope, _Modules((Path(checkout),)))


def _join_scope(
    checkout: Path,
    series: Sequence[dated_rule_join.Series],
    scope: Sequence[str],
    modules: _Modules,
) -> dated_rule_join.Join | None:
    if not any(
        sum(not period_modules.isdisjoint(scope) for period_modules in periods) > 1
        for periods in (
            [frozenset(period.modules) for period in item.periods] for item in series
        )
    ):
        return None

    _require_same_rule_as_the_build(checkout)
    _require_every_module_is_read(scope, modules)
    try:
        return dated_rule_join.join_dated_rules(series, scope, modules)
    except TypeError as error:
        raise DatedRuleJoinError(f"a module has a malformed rule: {error}") from error


def check_composed_program(joined: JoinedCheckout, composed: Path) -> None:
    """Refuse a composed program that the join did not cover."""
    payload = yaml.safe_load(Path(composed).read_text())
    if not isinstance(payload, Mapping):
        raise DatedRuleJoinError("the composed program is not a mapping")
    own = {
        rule.get("name")
        for rule in payload.get("rules") or ()
        if isinstance(rule, Mapping)
    }
    both = sorted(joined.year_names & own)
    if both:
        # The engine lets a parameter win over a derived rule with its name.
        raise DatedRuleJoinError(
            f"the program itself defines names of a joined series: {both}"
        )
    outside = sorted(
        {dated_rule_join.module_id(str(item)) for item in payload.get("imports") or ()}
        - joined.scope
    )
    if outside:
        # The join was decided on the scope; these modules were not checked.
        raise DatedRuleJoinError(
            f"composed imports are outside the joined scope: {outside}"
        )


def imported_files(imports: Iterable[object], root: Path) -> dict[str, Any]:
    """Each file that ``imports`` load, also through another one, with what it says.

    One that isn't there or can't be read is refused.
    """
    modules = _Modules((root,))
    scope = dated_rule_join.import_closure(map(str, imports), _Imports(modules))
    _require_every_module_is_read(scope, modules)
    return {name: modules[name] for name in scope}


def require_each_name_once(composed: Path, root: Path) -> None:
    """Refuse a program with a parameter or a derived rule whose name is there twice.

    The engine finds the two kinds by the name alone. Of a table and an amount with one
    name it keeps the table, and gives it the address of the file that it reads last.
    Relations may share a name, because the engine names each one with its file.
    """
    program = yaml.safe_load(composed.read_text())
    if not isinstance(program, Mapping):
        raise DatedRuleJoinError("the composed program is not a mapping")
    imported = imported_files(program.get("imports") or (), root)
    for target in imported:
        # The engine looks here before it looks in the folder of the jurisdiction.
        prefix, _, path = target.partition(":")
        own, whole = f"rulespec-{prefix}", f"rulespec-{prefix.partition('-')[0]}"
        before = [root if root.name == own else root / own]
        if root.name != whole:
            before.append(root / whole / prefix)
        for folder in before:
            if (first := folder / f"{path}{_MODULE_SUFFIX}").exists():
                raise DatedRuleJoinError(
                    f"{first.relative_to(root)} stands before the file of {target}"
                )
    stated: dict[str, tuple[str, bool]] = {}
    files = {"the program file": program, **imported}
    for file, payload in files.items():
        for rule in payload.get("rules") or ():
            relation = str(rule.get("kind")).endswith("_relation")
            other, too = stated.get(name := str(rule.get("name")), (None, True))
            if other and not (relation and too):
                raise DatedRuleJoinError(f"{other} and {file} both state {name}")
            stated[name] = (file, relation)


def composed_program_roots(
    composed: Path, checkout: Path, roots: Sequence[Path]
) -> tuple[Path, ...]:
    """The RuleSpec roots to compile ``composed`` with.

    These are ``roots``, with the staged checkout in place of ``checkout`` when
    ``composed`` was written from a joined program.
    """
    parent = Path(composed).parent.resolve()
    staged = parent / STAGE_DIRECTORY / Path(checkout).resolve().name
    if not staged.is_dir():
        return tuple(Path(root) for root in roots)
    source = Path(checkout).resolve()
    if source not in {Path(root).resolve() for root in roots}:
        raise DatedRuleJoinError("the checkout is not one of the RuleSpec roots")
    return tuple(
        staged if Path(root).resolve() == source else Path(root) for root in roots
    )


def _is_module_target(target: str) -> bool:
    """True for the one spelling of a target that the engine reads as written.

    The engine drops a file suffix and outer spaces, and it looks at the top of
    the checkout before it looks in the jurisdiction. So a target with a suffix
    or an outer space, or a path that starts with the name of a copied top
    directory, names another file for the engine than for the join.
    """
    jurisdiction, _, path = target.partition(":")
    parts = path.split("/")
    return (
        bool(_JURISDICTION.fullmatch(jurisdiction))
        and not _is_top_directory(parts[0].lower())
        and all(
            _PATH_PART.fullmatch(part)
            and part == part.strip()
            and not part.lower().endswith((".yaml", ".yml"))
            for part in parts
        )
    )


def _is_top_directory(name: str) -> bool:
    """True for a directory that the stage has at the top of the checkout."""
    return name == "programs" or bool(_JURISDICTION.fullmatch(name))


def _module_file(root: Path, target: str) -> Path:
    if not _is_module_target(target):
        raise DatedRuleJoinError(f"{target!r} is not a module target")
    jurisdiction, _, path = target.partition(":")
    return root / jurisdiction / f"{path}{_MODULE_SUFFIX}"


def _load_mapping(source: Path) -> Mapping[str, Any] | None:
    """The parsed file, or None when it holds no readable mapping.

    PyYAML raises a plain ValueError for a date such as 2026-13-45, and other
    plain errors for a value whose tag does not fit it.
    """
    try:
        payload = yaml.safe_load(source.read_text())
    except (AttributeError, LookupError, OSError, ValueError, yaml.YAMLError):
        return None
    return payload if isinstance(payload, Mapping) else None


def _require_every_module_is_read(
    scope: Sequence[str], modules: Mapping[str, Mapping[str, Any]]
) -> None:
    """Refuse a joined program with a module that the join cannot see.

    The engine follows other spellings of an import and ``extends``, and it also
    searches the directories above an importing file. A module it finds that way
    would be compiled without a check of its names.
    """
    for target in scope:
        payload = modules.get(target)
        if payload is None:
            raise DatedRuleJoinError(f"{target} has no readable module")
        if payload.get("extends"):
            raise DatedRuleJoinError(f"{target} has extends, which a join cannot check")
        imports = payload.get("imports") or []
        if not isinstance(imports, list) or not all(
            isinstance(item, str) for item in imports
        ):
            raise DatedRuleJoinError(
                f"{target} has imports that are not a list of text"
            )


def _spec_targets(spec: Path) -> tuple[str, ...]:
    """The module targets a ProgramSpec scopes, as axiom-compose reads them."""
    payload = _load_mapping(spec) or {}
    program, scopes = payload.get("program"), payload.get("scope")
    if not isinstance(program, str) or not isinstance(scopes, Mapping):
        # Not a readable ProgramSpec: the composer reports it.
        return ()
    state = program.split("/", 1)[0]
    prefixes = {"federal": state.split("-", 1)[0], "state": state}
    return tuple(
        entry if ":" in entry else f"{prefixes.get(scope, scope)}:{entry.strip('/')}"
        for scope, entries in scopes.items()
        if scope not in _SCOPE_FILTERS and isinstance(entries, list)
        for entry in (item.strip() for item in entries if isinstance(item, str))
    )


class _Modules(Mapping[str, Mapping[str, Any]]):
    """The modules of the RuleSpec roots by target, each read on first use.

    A target without a readable module is absent. The composer or the engine
    reports it, as it does for a program that is not joined.
    """

    def __init__(self, roots: Sequence[Path]) -> None:
        self._roots = tuple(Path(root) for root in roots)
        self._payloads: dict[str, Mapping[str, Any] | None] = {}
        self.files: dict[str, Path] = {}

    def __getitem__(self, target: str) -> Mapping[str, Any]:
        if target not in self._payloads:
            self._payloads[target] = self._read(target)
        payload = self._payloads[target]
        if payload is None:
            raise KeyError(target)
        return payload

    def __iter__(self) -> Iterator[str]:
        return iter(self.files)

    def __len__(self) -> int:
        return len(self.files)

    def _read(self, target: str) -> Mapping[str, Any] | None:
        if not _is_module_target(target):
            return None
        for root in self._roots:
            source = _module_file(root, target)
            if source.is_file():
                payload = _load_mapping(source)
                if payload is not None:
                    self.files[target] = source
                return payload
        return None


class _Imports(Mapping[str, Mapping[str, Any]]):
    """The modules with only the imports that can be read, for the closure."""

    def __init__(self, modules: _Modules) -> None:
        self._modules = modules

    def __getitem__(self, target: str) -> Mapping[str, Any]:
        imports = self._modules[target].get("imports")
        return {
            "imports": [item for item in imports if isinstance(item, str)]
            if isinstance(imports, list)
            else []
        }

    def __iter__(self) -> Iterator[str]:
        return iter(self._modules)

    def __len__(self) -> int:
        return len(self._modules)


def _require_same_rule_as_the_build(checkout: Path) -> None:
    """Refuse a checkout whose build would join by another rule than this one."""
    packaged = Path(dated_rule_join.__file__).read_bytes()
    try:
        used_by_build = (checkout / CHECKOUT_RULE_PATH).read_bytes()
    except OSError as error:
        raise DatedRuleJoinError(
            f"the program reaches two years of one series, but {CHECKOUT_RULE_PATH} "
            f"of the checkout cannot be read: {error.strerror}"
        ) from error
    if used_by_build != packaged:
        raise DatedRuleJoinError(
            f"{CHECKOUT_RULE_PATH} of the checkout (sha256 "
            f"{hashlib.sha256(used_by_build).hexdigest()[:12]}) is not the rule that "
            f"this validator applies ({hashlib.sha256(packaged).hexdigest()[:12]})"
        )


def is_copied(file: Path) -> bool:
    """True if the staged copy has this file, given by its place in the checkout."""
    top, *folders = file.parts[:-1] or ("",)
    kept = _is_top_directory(top) and _is_copied_name(file.name)
    return kept and not any(folder.startswith((".", "_")) for folder in folders)


def _is_copied_name(name: str) -> bool:
    return name.endswith((".yaml", ".yml")) and not name.endswith(
        (".test.yaml", ".test.yml")
    )


def _copy_yaml_tree(checkout: Path, root: Path, *, programs: bool) -> None:
    """Copy the program specs and the modules of each jurisdiction, byte for byte.

    Nothing else at the top of the checkout is copied: the engine also looks for
    a module there, before it looks in the jurisdiction. Companion tests stay out.
    Hidden directories and directories whose name starts with ``_`` hold no
    RuleSpec module of this checkout; CI puts its tools and dependency checkouts
    there. A symbolic link in a copied directory is refused, as in every other
    RuleSpec tree.
    """
    for directory, names, file_names in os.walk(checkout):
        source = Path(directory)
        names[:] = sorted(name for name in names if not name.startswith((".", "_")))
        if source == checkout:
            names[:] = [name for name in names if _is_top_directory(name)]
            names[:] = [name for name in names if programs or name != "programs"]
            file_names = []
        for name in (*names, *file_names):
            if name.endswith((".yaml", ".yml")) or name in names:
                if (source / name).is_symlink():
                    raise DatedRuleJoinError(
                        f"{(source / name).relative_to(checkout)} is a symbolic link"
                    )
        kept = [name for name in file_names if _is_copied_name(name)]
        if kept:
            destination = root / source.relative_to(checkout)
            destination.mkdir(parents=True, exist_ok=True)
            for name in kept:
                shutil.copyfile(source / name, destination / name)
