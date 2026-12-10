"""Refuse imports that cannot work for a generated module, with a typed hint.

Two kinds of import cannot work for a candidate the encoder generates:

* An import of a module that does not load on the pinned rules engine. The
  engine loads the imports of a module with the module, so no module that
  imports it can compile. The bare engine message names the imported module,
  but not what the encoder must do instead.
* An import of the module of the candidate's own ancestor unit, for example a
  module for 7 CFR 273.7(a)(1) that imports the whole-section module of
  7 CFR 273.7. The paragraph modules are meant to replace the ancestor
  module, so a paragraph that reads from it keeps the module it replaces and
  makes a cycle when the ancestor becomes a composition of its paragraphs.

In both cases the fix is the same, and it keeps the module connectable: drop
the import and declare each needed quantity as an input whose name equals the
imported name. A later module that states the quantity, or a program slot that
binds names, fills the input by name.

Loading is decided by the engine (a compile probe of the imported module),
never by a list of known failures: such a list can go stale. Probe results are
cached per process by the module's content hash, the engine identity and the
compile roots.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check

_SITE = "axiom_encode/harness/import_load_guard.py"

CHECK_IMPORT_ANCESTOR_MODULE = declare_check(
    "compile:import/ancestor-module",
    title="Generated module imports the module of its own ancestor unit",
    requires=(
        "A module for a sub-unit (such as a paragraph) does not import the "
        "module of a unit that contains it."
    ),
    why=(
        "The sub-unit modules replace the ancestor module; a sub-unit that "
        "reads from it keeps the module it replaces and makes a cycle when "
        "the ancestor becomes a composition of its sub-units."
    ),
    fix=(
        "Remove the import and its proof import atoms. Declare each needed "
        "quantity as an input whose name equals the imported name, so that "
        "the module that states it fills it by name."
    ),
    cause="encoder_output",
    gate="compile",
    site=f"{_SITE}:ancestor_import_issues",
)
CHECK_IMPORT_TARGET_DOES_NOT_LOAD = declare_check(
    "compile:import/target-does-not-load",
    title="Generated module imports a module that does not load",
    requires=(
        "Each module that a generated module imports loads on the pinned "
        "Axiom rules engine."
    ),
    why=(
        "The engine loads the imports of a module with the module, so no "
        "module that imports a module that does not load can compile."
    ),
    fix=(
        "Remove the import and its proof import atoms. Declare each needed "
        "quantity as an input whose name equals the imported name, so that a "
        "loadable module that states it fills it by name."
    ),
    cause="encoder_output",
    gate="compile",
    site=f"{_SITE}:unloadable_import_issues",
)

#: Bound of the engine detail kept in one issue.
MAX_ENGINE_DETAIL_CHARS = 600
#: Bound of the imported names listed in one issue.
MAX_LISTED_NAMES = 12

_MACHINE_PATH_RE = re.compile(
    r"(?:[A-Za-z]:)?(?:/(?:Users|home|private|tmp|var|opt|root|Volumes|mnt)"
    r"(?:/[^\s`'\":;,()]+)+)"
)


def sanitize_engine_detail(detail: str, *, limit: int = MAX_ENGINE_DETAIL_CHARS) -> str:
    """One bounded line of engine output with machine paths replaced."""

    text = " ".join(str(detail or "").split())
    text = _MACHINE_PATH_RE.sub("<path>", text)
    if len(text) > limit:
        text = text[: limit - 3].rstrip() + "..."
    return text


def sanitize_paths(value: Any) -> Any:
    """A copy of a JSON value with machine paths in its strings replaced."""

    if isinstance(value, str):
        return _MACHINE_PATH_RE.sub("<path>", value)
    if isinstance(value, list):
        return [sanitize_paths(item) for item in value]
    if isinstance(value, dict):
        return {key: sanitize_paths(item) for key, item in value.items()}
    return value


def import_items(payload: Any) -> list[str]:
    """The scalar import strings of a parsed RuleSpec module, in order."""

    if not isinstance(payload, dict):
        return []
    imports = payload.get("imports")
    if not isinstance(imports, list):
        return []
    return [item.strip() for item in imports if isinstance(item, str) and item.strip()]


def imported_names_by_base(items: Iterable[str]) -> dict[str, list[str]]:
    """Map each imported module (``prefix:path``) to its imported names."""

    names: dict[str, list[str]] = {}
    for item in items:
        base, _, name = item.partition("#")
        base = base.strip()
        if not base:
            continue
        listed = names.setdefault(base, [])
        name = name.strip()
        if name and name not in listed:
            listed.append(name)
    return names


def ancestor_module_bases(target_rel: Path, prefix: str) -> set[str]:
    """The import bases of every unit that contains the target unit.

    For ``regulations/7-cfr/273/7/a/1.yaml`` with prefix ``us`` these are
    ``us:regulations/7-cfr/273/7/a``, ``us:regulations/7-cfr/273/7`` and the
    shorter paths above them. A module path is the unit path, so a strict
    path prefix of the target is a containing unit.
    """

    parts = Path(target_rel).with_suffix("").parts
    if not prefix or len(parts) < 2:
        return set()
    return {f"{prefix}:{'/'.join(parts[:length])}" for length in range(1, len(parts))}


def _names_text(names: Sequence[str]) -> str:
    if not names:
        return "the names it imports"
    shown = ", ".join(f"`{name}`" for name in names[:MAX_LISTED_NAMES])
    more = len(names) - MAX_LISTED_NAMES
    return shown + (f" and {more} more" if more > 0 else "")


def named_input_hint(names: Sequence[str]) -> str:
    """The shared instruction: replace the import by same-name inputs."""

    return (
        "Remove the import and its proof `import` atoms. A value that this "
        "source states, encode here with a proof excerpt from this source. "
        f"Declare each other needed quantity ({_names_text(names)}) as an "
        "input whose name equals the imported name, with the same entity, "
        "dtype and period, so that the module that states it fills it by name."
    )


def ancestor_import_issues(
    payload: Any, *, target_rel: Path, prefix: str, module: str
) -> list[str]:
    """Typed issues for each import of a module of the target's ancestor unit."""

    ancestors = ancestor_module_bases(target_rel, prefix)
    issues: list[str] = []
    for base, names in imported_names_by_base(import_items(payload)).items():
        if base not in ancestors:
            continue
        issues.append(
            ValidationIssue(
                f"[compile:import] `{module}` imports `{base}`, the module of a "
                "unit that contains this unit. The modules of its sub-units "
                "replace that module, so a sub-unit must not read from it. "
                + named_input_hint(names),
                check=CHECK_IMPORT_ANCESTOR_MODULE,
                subject=IssueSubject(module=module),
                expected="no import of an ancestor unit's module",
                found=base,
            )
        )
    return issues


@dataclass(frozen=True)
class LoadProbe:
    """The engine's verdict on one module: it loads, or the bounded reason."""

    loads: bool
    detail: str = ""


#: Process cache: (engine identity, roots, module content sha256) -> probe.
_PROBE_CACHE: dict[tuple[str, tuple[str, ...], str], LoadProbe] = {}


def clear_probe_cache() -> None:
    _PROBE_CACHE.clear()


def probe_module_loads(
    module_file: Path,
    *,
    engine_identity: str,
    roots: Sequence[Path],
    compile_module: Callable[[Path], tuple[int, str]],
) -> LoadProbe:
    """Compile one module alone; cache the verdict by its content hash.

    ``compile_module`` returns the engine exit code and its output. An error
    while probing is not a verdict: it raises, and the caller keeps the plain
    engine failure.
    """

    content = Path(module_file).read_bytes()
    key = (
        engine_identity,
        tuple(str(root) for root in roots),
        hashlib.sha256(str(module_file).encode() + b"\0" + content).hexdigest(),
    )
    cached = _PROBE_CACHE.get(key)
    if cached is not None:
        return cached
    returncode, output = compile_module(Path(module_file))
    probe = (
        LoadProbe(True)
        if returncode == 0
        else LoadProbe(False, sanitize_engine_detail(output))
    )
    _PROBE_CACHE[key] = probe
    return probe


def unloadable_import_issues(
    payload: Any,
    *,
    module: str,
    resolve: Callable[[str], Path | None],
    probe: Callable[[Path], LoadProbe],
    skip_bases: Iterable[str] = (),
) -> list[str]:
    """Typed issues for each imported module that the engine cannot load.

    ``resolve`` maps an import base to its file or ``None`` (not resolvable:
    the engine message stays the only issue). ``skip_bases`` are bases that
    another issue already refuses.
    """

    skipped = set(skip_bases)
    issues: list[str] = []
    for base, names in imported_names_by_base(import_items(payload)).items():
        if base in skipped:
            continue
        module_file = resolve(base)
        if module_file is None:
            continue
        verdict = probe(module_file)
        if verdict.loads:
            continue
        issues.append(
            ValidationIssue(
                f"[compile:import] `{module}` imports `{base}`, which does not "
                "load on the pinned rules engine, so no module that imports it "
                f"can compile. Engine: {verdict.detail or 'load failed'} "
                + named_input_hint(names),
                check=CHECK_IMPORT_TARGET_DOES_NOT_LOAD,
                subject=IssueSubject(module=module),
                expected="an imported module that loads",
                found=base,
                evidence=verdict.detail or None,
            )
        )
    return issues


def parse_module(text: str) -> Any:
    """The parsed module, or ``None`` when it is not a YAML mapping."""

    try:
        payload = yaml.safe_load(text)
    except yaml.YAMLError:
        return None
    return payload if isinstance(payload, dict) else None


def exported_rule_names(payload: Any) -> list[str]:
    """The rule names a module exports, in order."""

    if not isinstance(payload, dict) or not isinstance(payload.get("rules"), list):
        return []
    names: list[str] = []
    for rule in payload["rules"]:
        if isinstance(rule, dict):
            name = str(rule.get("name") or "").strip()
            if name and name not in names:
                names.append(name)
    return names


def format_excluded_import_note(exclusions: Mapping[str, tuple[str, list[str]]]) -> str:
    """The workspace note for context modules left out as import targets.

    ``exclusions`` maps an import base to ``(reason, exported names)``.
    """

    if not exclusions:
        return ""
    lines = [
        "These modules exist in the policy repository but are not import "
        "targets for this module. Do not import them. When this source needs "
        "a quantity that one of them names, declare it as an input whose name "
        "equals that name, so that the module that states it fills it by name.",
        "",
    ]
    for base, (reason, names) in sorted(exclusions.items()):
        lines.append(f"- `{base}`: {reason}.")
        if names:
            lines.append(f"  Names: {_names_text(names)}.")
    return "\n".join(lines) + "\n"
