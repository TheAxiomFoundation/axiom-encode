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
``stage_joined_checkout`` returns None and nothing is written.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

import yaml

from . import dated_rule_join
from .dated_rule_join import DatedRuleJoinError

# The build's own copy of the rule, relative to a country checkout.
CHECKOUT_RULE_PATH: Final = Path("tools") / "dated_rule_join.py"
# The staged checkout sits beside the composed program, under this directory.
STAGE_DIRECTORY: Final = "year-joined"
_SCOPE_FILTERS: Final = frozenset({"jurisdictions", "include", "exclude"})
_MODULE_SUFFIX: Final = ".yaml"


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
    one of an earlier program is removed first.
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
    scope = dated_rule_join.import_closure(_spec_targets(spec), modules)
    try:
        join = dated_rule_join.join_dated_rules(series, scope, modules)
    except KeyError as error:
        raise DatedRuleJoinError(f"{error.args[0]} cannot be read") from error
    if join is None:
        return None

    _require_same_rule_as_the_build(checkout)
    for target in join.payloads:
        source = modules.files[target]
        if source != _module_file(checkout, target):
            raise DatedRuleJoinError(f"{target} is not a module of this checkout")
        refuse_scalars_a_rewrite_changes(source)

    # The engine resolves a checkout by its name, so the copy keeps it.
    root = stage_parent / checkout.name
    _copy_yaml_tree(checkout, root)
    for target, payload in join.payloads.items():
        _module_file(root, target).write_text(
            yaml.safe_dump(dict(payload), sort_keys=False, width=4096)
        )
    return JoinedCheckout(
        root=root,
        spec=root / spec.relative_to(checkout),
        scope=frozenset(scope),
        year_names=frozenset(
            str(rule["name"])
            for target in join.payloads
            for rule in modules[target].get("rules") or ()
        ),
        report=join.report,
    )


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


def refuse_scalars_a_rewrite_changes(source: Path) -> None:
    """Refuse a module whose parsed values can differ from what the engine reads.

    The engine reads YAML 1.2; the parser here reads 1.1. For example ``0777``
    is 777 there and 511 here, and ``yes`` is a string there and true here. The
    same test as in rulespec-us ``tools/build_program_artifacts.py``.
    """
    text = source.read_text()
    for token in yaml.scan(text, Loader=yaml.SafeLoader):
        if isinstance(token, yaml.TagToken):
            raise DatedRuleJoinError(
                f"{source.name}:{token.start_mark.line + 1}: explicit YAML tag"
            )
    pending = [yaml.compose(text, Loader=yaml.SafeLoader)]
    while pending:
        node = pending.pop()
        if isinstance(node, yaml.MappingNode):
            keys = [
                key.value for key, _ in node.value if isinstance(key, yaml.ScalarNode)
            ]
            if (
                len(keys) != len(set(keys))
                or len(keys) != len(node.value)
                or "<<" in keys
            ):
                raise DatedRuleJoinError(
                    f"{source.name}:{node.start_mark.line + 1}: unclear mapping keys"
                )
            pending += [item for pair in node.value for item in pair]
        elif isinstance(node, yaml.SequenceNode):
            pending += node.value
        elif isinstance(node, yaml.ScalarNode) and not _plain_scalar(node):
            raise DatedRuleJoinError(
                f"{source.name}:{node.start_mark.line + 1}: {node.value} can change "
                "when the module is rewritten for a join; quote it or write it in "
                "plain form"
            )


def _plain_scalar(node: yaml.ScalarNode) -> bool:
    kind, text = node.tag.rsplit(":", 1)[-1], node.value
    if kind == "str":
        # A 1.2 number that the 1.1 writer leaves without its quotes.
        return not re.fullmatch(
            r"[-+]?([0-9]+\.?[0-9]*|\.[0-9]+)[eE][-+]?[0-9]+|0o[0-7]+", text
        )
    if kind == "int":
        return bool(re.fullmatch(r"-?(0|[1-9][0-9]*)", text))
    if kind == "float":
        return bool(re.fullmatch(r"-?[0-9]+\.[0-9]+", text)) and Decimal(
            repr(float(text))
        ) == Decimal(text)
    if kind == "bool":
        return text in ("true", "false")
    if kind == "timestamp":
        return bool(re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", text))
    return True


def _module_file(root: Path, target: str) -> Path:
    jurisdiction, _, path = target.partition(":")
    parts = (jurisdiction, *path.split("/"))
    if not path or any(part in ("", ".", "..") or "\\" in part for part in parts):
        raise DatedRuleJoinError(f"{target!r} is not a module target")
    return root / jurisdiction / f"{path}{_MODULE_SUFFIX}"


def _spec_targets(spec: Path) -> tuple[str, ...]:
    """The module targets a ProgramSpec scopes, as axiom-compose reads them."""
    payload = yaml.safe_load(Path(spec).read_text())
    program = payload.get("program") if isinstance(payload, Mapping) else None
    scopes = payload.get("scope") if isinstance(payload, Mapping) else None
    if not isinstance(program, str) or not isinstance(scopes, Mapping):
        # Not a ProgramSpec: the composer reports it.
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
        for root in self._roots:
            source = _module_file(root, target)
            if source.is_file():
                try:
                    payload = yaml.safe_load(source.read_text())
                except (UnicodeDecodeError, yaml.YAMLError):
                    return None
                if not isinstance(payload, Mapping):
                    return None
                self.files[target] = source
                return payload
        return None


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


def _copy_yaml_tree(checkout: Path, root: Path) -> None:
    """Copy each YAML file of the checkout but the companion tests, byte for byte.

    Hidden directories and directories whose name starts with ``_`` hold no
    RuleSpec module of this checkout; CI puts its tools and dependency checkouts
    there. A symbolic link is refused, as in every other RuleSpec tree.
    """
    for directory, names, file_names in os.walk(checkout):
        source = Path(directory)
        names[:] = sorted(name for name in names if not name.startswith((".", "_")))
        for name in (*names, *file_names):
            if name.endswith((".yaml", ".yml")) or name in names:
                if (source / name).is_symlink():
                    raise DatedRuleJoinError(
                        f"{(source / name).relative_to(checkout)} is a symbolic link"
                    )
        kept = [
            name
            for name in file_names
            if name.endswith((".yaml", ".yml"))
            and not name.endswith((".test.yaml", ".test.yml"))
        ]
        if kept:
            destination = root / source.relative_to(checkout)
            destination.mkdir(parents=True, exist_ok=True)
            for name in kept:
                shutil.copyfile(source / name, destination / name)
