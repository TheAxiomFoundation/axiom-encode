"""Deterministic, minimal-diff updates for axiom-compose ProgramSpec scopes."""

from __future__ import annotations

import bisect
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml
from yaml.nodes import MappingNode, ScalarNode, SequenceNode

from .constants import RULESPEC_ATOMIC_MODULE_ROOTS, RULESPEC_TEST_FILE_SUFFIX
from .repo_routing import is_composition_policy_repo_root


class ProgramScopeError(ValueError):
    """Raised when a requested ProgramSpec scope update is unsafe or invalid."""


_SCOPE_KEY_PATTERN = re.compile(r"^[a-z][a-z0-9_-]*$")
_NON_IMPORT_SCOPE_KEYS = frozenset({"exclude", "include", "jurisdictions"})


@dataclass(frozen=True)
class ProgramScopeSyncResult:
    program_spec: str
    scope: str
    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: bool
    # Set only when a reference replacement was requested.
    replaced_reference: tuple[str, str] | None = None
    reference_line_number: int | None = None
    reference_line_before: str | None = None
    reference_line_after: str | None = None


def _mapping_value(node: MappingNode, key: str):
    matches = [
        value_node
        for key_node, value_node in node.value
        if isinstance(key_node, ScalarNode) and key_node.value == key
    ]
    if len(matches) > 1:
        raise ProgramScopeError(f"ProgramSpec contains duplicate {key!r} keys")
    return matches[0] if matches else None


def _node_reference_count(root, target) -> int:
    """Count graph references to a composed node without following cycles twice."""

    references = 0
    expanded: set[int] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if node is target:
            references += 1
        identity = id(node)
        if identity in expanded:
            continue
        expanded.add(identity)
        if isinstance(node, MappingNode):
            for key_node, value_node in node.value:
                stack.extend((key_node, value_node))
        elif isinstance(node, SequenceNode):
            stack.extend(node.value)
    return references


def _normalize_scope_path(value: str) -> str:
    raw = str(value).strip()
    path = PurePosixPath(raw)
    if (
        not raw
        or not path.parts
        or ":" in raw
        or path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts)
        or path.suffix in {".yaml", ".yml"}
        or f"{path.as_posix()}.yaml".endswith(RULESPEC_TEST_FILE_SUFFIX)
    ):
        raise ProgramScopeError(
            f"scope paths must be safe repo-relative module paths without a YAML suffix: {value!r}"
        )
    return path.as_posix()


def _scope_prefix(program: str, scope: str) -> str:
    if not _SCOPE_KEY_PATTERN.fullmatch(scope):
        raise ProgramScopeError(f"scope must be a lowercase identifier: {scope!r}")
    program_path = _normalize_scope_path(program)
    jurisdiction = program_path.split("/", 1)[0]
    if scope == "federal":
        return jurisdiction.split("-", 1)[0]
    if scope == "state":
        return jurisdiction
    return scope


def _updated_scope_text(
    *,
    text: str,
    target_node: SequenceNode,
    existing: tuple[str, ...],
    desired: tuple[str, ...],
) -> str:
    """Update item lines while retaining comments and unrelated formatting."""

    indent = " " * target_node.start_mark.column
    lines = text.splitlines(keepends=True)
    sample_line = lines[target_node.start_mark.line]
    newline = "\r\n" if sample_line.endswith("\r\n") else "\n"
    if target_node.flow_style:
        if target_node.value:
            raise ProgramScopeError("non-empty scope sequences must use block style")
        line_prefix = sample_line[: target_node.start_mark.column]
        if line_prefix.strip():
            line_start = target_node.start_mark.index - target_node.start_mark.column
            line_body = sample_line.removesuffix(newline)
            line_end = line_start + len(line_body)
            key_indent = len(sample_line) - len(sample_line.lstrip(" \t"))
            item_indent = " " * (key_indent + 2)
            suffix = text[target_node.end_mark.index : line_end]
            prefix = text[: target_node.start_mark.index].rstrip(" \t")
            entries = newline.join(f"{item_indent}- {item}" for item in desired)
            return prefix + suffix + newline + entries + text[line_end:]
        replacement = f"- {desired[0]}" + "".join(
            f"{newline}{indent}- {item}" for item in desired[1:]
        )
        return (
            text[: target_node.start_mark.index]
            + replacement
            + text[target_node.end_mark.index :]
        )

    item_lines: dict[str, int] = {}
    for value, node in zip(existing, target_node.value, strict=True):
        if node.start_mark.line != node.end_mark.line:
            raise ProgramScopeError("scope entries must occupy one line each")
        item_lines[value] = node.start_mark.line

    first_item_line = min(item_lines.values())
    removed_lines = {line for value, line in item_lines.items() if value not in desired}
    insertions: dict[int, list[str]] = {}

    if not desired:
        insertions[first_item_line] = [f"{indent}  []{newline}"]
    else:
        survivors = [
            (value, item_lines[value]) for value in existing if value in desired
        ]
        new_items = [value for value in desired if value not in existing]
        for value in new_items:
            if survivors and list(existing) == sorted(existing):
                following = [line for item, line in survivors if item > value]
                anchor = following[0] if following else survivors[-1][1] + 1
                while anchor > 0 and lines[anchor - 1].lstrip().startswith("#"):
                    anchor -= 1
            elif survivors:
                anchor = survivors[-1][1] + 1
            else:
                anchor = first_item_line
            insertions.setdefault(anchor, []).append(f"{indent}- {value}{newline}")

    updated_lines: list[str] = []
    for index, line in enumerate(lines):
        pending = insertions.get(index, ())
        if pending and updated_lines and not updated_lines[-1].endswith(("\n", "\r")):
            updated_lines[-1] += newline
        updated_lines.extend(pending)
        if index not in removed_lines:
            updated_lines.append(line)
    pending = insertions.get(len(lines), ())
    if pending and updated_lines and not updated_lines[-1].endswith(("\n", "\r")):
        updated_lines[-1] += newline
    updated_lines.extend(pending)
    return "".join(updated_lines)


_RULE_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
_NAME_TOKEN = r"(?<![A-Za-z0-9_]){}(?![A-Za-z0-9_])"


def _parse_reference_replacement(value: str) -> tuple[str, str]:
    old, separator, new = str(value).partition("=")
    if (
        not separator
        or not _RULE_NAME_PATTERN.fullmatch(old)
        or not (_RULE_NAME_PATTERN.fullmatch(new))
    ):
        raise ProgramScopeError(
            f"--replace-reference must be OLD=NEW with two bare rule names: {value!r}"
        )
    if old == new:
        raise ProgramScopeError("--replace-reference OLD and NEW must differ")
    return old, new


def _token_count(text: str, name: str) -> int:
    return len(re.findall(_NAME_TOKEN.format(re.escape(name)), text))


def _scalar_token_count(root, name: str) -> int:
    """Occurrences of ``name`` in the decoded value of every scalar node.

    A quoted scalar can spell a name with escapes or a line continuation
    that the raw text does not show, so the counts read decoded values.
    """

    count = 0
    stack = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, ScalarNode):
            count += _token_count(node.value, name)
        elif isinstance(node, MappingNode):
            for key_node, value_node in node.value:
                stack.extend((key_node, value_node))
        elif isinstance(node, SequenceNode):
            stack.extend(node.value)
    return count


def _module_signatures(module_file: Path) -> dict[str, tuple[object, object, object]]:
    """Rule name -> (entity, period, dtype) for one RuleSpec module file."""

    try:
        payload = yaml.safe_load(module_file.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ProgramScopeError(
            f"cannot read scope module {module_file}: {exc}"
        ) from exc
    rules = payload.get("rules") if isinstance(payload, dict) else None
    if rules is None:
        return {}
    if not isinstance(rules, list):
        raise ProgramScopeError(f"scope module {module_file} has malformed rules")
    signatures: dict[str, tuple[object, object, object]] = {}
    for rule in rules:
        if isinstance(rule, dict) and isinstance(rule.get("name"), str):
            signatures[rule["name"]] = (
                rule.get("entity"),
                rule.get("period"),
                rule.get("dtype"),
            )
    return signatures


def _definers(
    *,
    repo: Path,
    program: str,
    scopes: dict[str, tuple[str, ...]],
    name: str,
) -> list[tuple[str, tuple[object, object, object]]]:
    """Every scope module that defines ``name``, with its rule signature."""

    found: list[tuple[str, tuple[object, object, object]]] = []
    for key, items in sorted(scopes.items()):
        prefix = _scope_prefix(program, key)
        for item in items:
            module_file = repo / prefix / f"{item}.yaml"
            if not module_file.is_file():
                raise ProgramScopeError(
                    f"scope module does not resolve: {prefix}/{item}.yaml"
                )
            signature = _module_signatures(module_file).get(name)
            if signature is not None:
                found.append((f"{prefix}/{item}", signature))
    return found


def _import_scopes(payload: dict, *, override: tuple[str, tuple[str, ...]] | None):
    raw_scopes = payload.get("scope")
    scopes: dict[str, tuple[str, ...]] = {}
    for key, items in (raw_scopes or {}).items():
        if key in _NON_IMPORT_SCOPE_KEYS:
            continue
        if not isinstance(items, list) or not all(isinstance(i, str) for i in items):
            raise ProgramScopeError(
                f"ProgramSpec scope {key!r} must contain only strings"
            )
        scopes[str(key)] = tuple(_normalize_scope_path(item) for item in items)
    if override is not None:
        scopes[override[0]] = override[1]
    return scopes


def _splice_reference(text: str, node: ScalarNode, new: str) -> str:
    return text[: node.start_mark.index] + new + text[node.end_mark.index :]


def _replace_reference_text(
    *,
    text: str,
    repo: Path,
    program: str,
    scopes_before: dict[str, tuple[str, ...]],
    scopes_after: dict[str, tuple[str, ...]],
    old: str,
    new: str,
) -> tuple[str, int, str, str]:
    """Swap the one bare condition reference ``old`` for ``new``.

    Returns the new text, the 1-based line number, and the line before and
    after. Refuses anything that is not exactly that one token.
    """

    try:
        events = list(yaml.parse(text))
    except yaml.YAMLError as exc:
        raise ProgramScopeError(f"invalid ProgramSpec YAML: {exc}") from exc
    if any(
        isinstance(event, yaml.AliasEvent) or getattr(event, "anchor", None)
        for event in events
    ):
        # An anchor, alias or merge key can make one text token stand for
        # several references, so the one-token guarantee needs none.
        raise ProgramScopeError(
            "--replace-reference refuses a ProgramSpec with a YAML anchor, "
            "alias or merge key"
        )
    root = yaml.compose(text)
    old_count = max(_token_count(text, old), _scalar_token_count(root, old))
    if old_count != 1:
        raise ProgramScopeError(
            f"{old} must occur exactly once in the ProgramSpec text, as a "
            f"condition name; it occurs {old_count} times"
        )
    if _token_count(text, new) or _scalar_token_count(root, new):
        raise ProgramScopeError(f"{new} is already referenced in the ProgramSpec")

    transformations = (
        _mapping_value(root, "transformations")
        if isinstance(root, MappingNode)
        else None
    )
    matches: list[ScalarNode] = []
    if isinstance(transformations, SequenceNode):
        for item in transformations.value:
            if not isinstance(item, MappingNode):
                continue
            conditions = _mapping_value(item, "conditions")
            if not isinstance(conditions, SequenceNode):
                continue
            for node in conditions.value:
                if (
                    isinstance(node, ScalarNode)
                    and node.tag == "tag:yaml.org,2002:str"
                    and node.value == old
                ):
                    matches.append(node)
    if len(matches) != 1:
        raise ProgramScopeError(
            f"{old} is not a bare condition name of a transformation"
        )
    node = matches[0]
    if (
        node.style is not None
        or node.start_mark.line != node.end_mark.line
        or text[node.start_mark.index : node.end_mark.index] != old
    ):
        raise ProgramScopeError(
            f"{old} must be a plain, unquoted, one-line condition scalar"
        )

    before_definers = _definers(
        repo=repo, program=program, scopes=scopes_before, name=old
    )
    if len(before_definers) != 1:
        raise ProgramScopeError(
            f"{old} must be defined by exactly one scope module before the "
            f"change, to compare entity and period; found {len(before_definers)}"
        )
    left = _definers(repo=repo, program=program, scopes=scopes_after, name=old)
    if left:
        raise ProgramScopeError(
            f"{old} is still defined by a scope module after the change: "
            + ", ".join(module for module, _ in left)
        )
    new_definers = _definers(repo=repo, program=program, scopes=scopes_after, name=new)
    if len(new_definers) != 1:
        raise ProgramScopeError(
            f"{new} must be defined by exactly one scope module after the "
            f"change; found {len(new_definers)}"
        )
    old_signature = before_definers[0][1]
    new_signature = new_definers[0][1]
    if None in old_signature[:2] or old_signature != new_signature:
        raise ProgramScopeError(
            f"{new} (entity, period, dtype {new_signature}) does not match "
            f"{old} ({old_signature})"
        )

    updated = _splice_reference(text, node, new)
    # The parsed result must equal the input with only that one condition
    # renamed. Both texts are alias-free, so no list is shared.
    expected_payload = yaml.safe_load(text)
    for transformation in expected_payload.get("transformations") or []:
        conditions = (
            transformation.get("conditions")
            if isinstance(transformation, dict)
            else None
        )
        if isinstance(conditions, list):
            transformation["conditions"] = [new if c == old else c for c in conditions]
    try:
        updated_payload = yaml.safe_load(updated)
    except yaml.YAMLError:
        updated_payload = None
    if updated_payload != expected_payload:
        raise ProgramScopeError(
            "the reference change would change more than one condition"
        )
    # The text must differ in that one line, by that one token: comments
    # and formatting stay byte-identical.
    before_lines = text.splitlines(keepends=True)
    after_lines = updated.splitlines(keepends=True)
    line = node.start_mark.line
    if (
        len(before_lines) != len(after_lines)
        or [
            index
            for index, (left_line, right_line) in enumerate(
                zip(before_lines, after_lines, strict=True)
            )
            if left_line != right_line
        ]
        != [line]
        or re.sub(_NAME_TOKEN.format(re.escape(old)), new, before_lines[line], count=1)
        != after_lines[line]
    ):
        raise ProgramScopeError("the reference change would touch more than one token")
    return (
        updated,
        line + 1,
        before_lines[line].rstrip("\r\n"),
        after_lines[line].rstrip("\r\n"),
    )


def sync_program_scope(
    *,
    repo: Path,
    program_spec: Path,
    scope: str,
    add: list[str] | tuple[str, ...] = (),
    remove: list[str] | tuple[str, ...] = (),
    write: bool = True,
    replace_reference: str | None = None,
) -> ProgramScopeSyncResult:
    """Apply one scope update while preserving all unrelated ProgramSpec text."""

    raw_repo = Path(repo)
    if not is_composition_policy_repo_root(raw_repo):
        raise ProgramScopeError(
            f"repository must be an exact canonical rulespec-<country> checkout: {raw_repo}"
        )
    repo = raw_repo.resolve()
    if not _SCOPE_KEY_PATTERN.fullmatch(scope):
        raise ProgramScopeError(f"scope must be a lowercase identifier: {scope!r}")
    if scope in _NON_IMPORT_SCOPE_KEYS:
        raise ProgramScopeError(f"scope {scope!r} does not contain RuleSpec imports")
    spec_path = Path(program_spec)
    if spec_path.is_absolute():
        raise ProgramScopeError("program spec must be relative to --repo")
    if spec_path.suffix != ".yaml":
        raise ProgramScopeError("program spec must be a repo-relative .yaml file")
    spec_path = Path(_normalize_scope_path(spec_path.as_posix()[:-5]))
    spec_rel = Path(f"{spec_path.as_posix()}.yaml")
    lexical_spec = repo / spec_rel
    absolute_spec = lexical_spec.resolve()
    try:
        absolute_spec.relative_to(repo)
    except ValueError as exc:
        raise ProgramScopeError("program spec must resolve inside --repo") from exc
    if not absolute_spec.is_file():
        raise ProgramScopeError(f"program spec does not exist: {absolute_spec}")
    if absolute_spec != lexical_spec.absolute():
        raise ProgramScopeError("program spec path must not contain symlinks")

    with absolute_spec.open(encoding="utf-8", newline="") as source:
        text = source.read()
    try:
        payload = yaml.safe_load(text)
        root = yaml.compose(text)
    except yaml.YAMLError as exc:
        raise ProgramScopeError(f"invalid ProgramSpec YAML: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(root, MappingNode):
        raise ProgramScopeError("ProgramSpec root must be a mapping")
    program = payload.get("program")
    if not isinstance(program, str) or not program.strip():
        raise ProgramScopeError("ProgramSpec must declare a non-empty `program`")
    program_path = _normalize_scope_path(program.strip())
    program_parts = PurePosixPath(program_path).parts
    country = repo.name.removeprefix("rulespec-")
    if re.fullmatch(rf"{re.escape(country)}(?:-[a-z0-9]+)*", program_parts[0]) is None:
        raise ProgramScopeError(
            f"program jurisdiction {program_parts[0]!r} does not belong to "
            f"rulespec-{country}"
        )
    legacy_parent = Path("programs", *program_parts)
    canonical_parent = Path(program_parts[0], "programs", *program_parts[1:])
    expected_parents = (legacy_parent, canonical_parent)
    if not any(spec_rel.is_relative_to(parent) for parent in expected_parents):
        raise ProgramScopeError(
            "program spec path must be nested under one of "
            + ", ".join(f"{parent.as_posix()}/" for parent in expected_parents)
        )

    scope_node = _mapping_value(root, "scope")
    if not isinstance(scope_node, MappingNode):
        raise ProgramScopeError("ProgramSpec must declare a `scope` mapping")
    if scope_node.flow_style:
        raise ProgramScopeError("ProgramSpec `scope` mapping must use block style")
    if _node_reference_count(root, scope_node) > 1:
        raise ProgramScopeError("ProgramSpec `scope` mapping must not use a YAML alias")
    target_node = _mapping_value(scope_node, scope)
    if not isinstance(target_node, SequenceNode):
        raise ProgramScopeError(f"ProgramSpec scope {scope!r} must be a sequence")
    if _node_reference_count(root, target_node) > 1:
        raise ProgramScopeError(
            f"ProgramSpec scope {scope!r} must not use a YAML alias"
        )
    if any(_node_reference_count(root, node) > 1 for node in target_node.value):
        raise ProgramScopeError(
            f"ProgramSpec scope {scope!r} entries must not use YAML aliases"
        )
    if target_node.value and (
        target_node.start_mark.line != target_node.value[0].start_mark.line
    ):
        raise ProgramScopeError(
            f"ProgramSpec scope {scope!r} must not use an anchor or explicit tag"
        )
    if not target_node.value and text[
        target_node.start_mark.index : target_node.end_mark.index
    ].lstrip().startswith(("&", "!")):
        raise ProgramScopeError(
            f"ProgramSpec scope {scope!r} must not use an anchor or explicit tag"
        )
    if target_node.flow_style and target_node.value:
        raise ProgramScopeError(
            f"non-empty ProgramSpec scope {scope!r} must use a block-style sequence"
        )
    payload_scope = payload.get("scope")
    payload_target = (
        payload_scope.get(scope) if isinstance(payload_scope, dict) else None
    )
    if not (
        isinstance(payload_target, list)
        and all(isinstance(item, str) for item in payload_target)
        and all(isinstance(item, ScalarNode) for item in target_node.value)
    ):
        raise ProgramScopeError(
            f"ProgramSpec scope {scope!r} must contain only strings"
        )

    existing = tuple(_normalize_scope_path(item.value) for item in target_node.value)
    if len(set(existing)) != len(existing):
        raise ProgramScopeError(f"ProgramSpec scope {scope!r} contains duplicate paths")
    reference = (
        _parse_reference_replacement(replace_reference)
        if replace_reference is not None
        else None
    )
    additions = tuple(dict.fromkeys(_normalize_scope_path(item) for item in add))
    removals = tuple(dict.fromkeys(_normalize_scope_path(item) for item in remove))
    overlap = set(additions) & set(removals)
    if overlap:
        raise ProgramScopeError(
            f"scope paths cannot be both added and removed: {sorted(overlap)}"
        )

    prefix = _scope_prefix(program.strip(), scope)
    lexical_scope_root = repo / prefix
    scope_root = lexical_scope_root.resolve()
    try:
        scope_root.relative_to(repo)
    except ValueError as exc:
        raise ProgramScopeError(
            f"scope prefix resolves outside --repo: {prefix}"
        ) from exc
    if lexical_scope_root.is_symlink() or scope_root != lexical_scope_root.absolute():
        raise ProgramScopeError("scope root path must not contain symlinks")
    missing_modules: list[str] = []
    for item in additions:
        if PurePosixPath(item).parts[0] not in RULESPEC_ATOMIC_MODULE_ROOTS:
            missing_modules.append(item)
            continue
        lexical_module = scope_root / f"{item}.yaml"
        module = lexical_module.resolve()
        try:
            module.relative_to(scope_root)
        except ValueError:
            missing_modules.append(item)
            continue
        if not module.is_file() or module != lexical_module.absolute():
            missing_modules.append(item)
    missing_modules.sort()
    if missing_modules:
        raise ProgramScopeError(
            f"scope additions do not resolve under {prefix}/: {missing_modules}"
        )

    preserve_sorted_order = list(existing) == sorted(existing)
    desired_list = [item for item in existing if item not in set(removals)]
    for item in additions:
        if item in desired_list:
            continue
        if preserve_sorted_order:
            bisect.insort(desired_list, item)
        else:
            desired_list.append(item)
    desired = tuple(desired_list)
    scope_changed = desired != existing
    updated = text
    if scope_changed:
        updated = _updated_scope_text(
            text=text,
            target_node=target_node,
            existing=existing,
            desired=desired,
        )
        try:
            updated_payload = yaml.safe_load(updated)
        except yaml.YAMLError as exc:
            raise ProgramScopeError(
                f"refusing to write invalid updated ProgramSpec YAML: {exc}"
            ) from exc
        if updated_payload.get("scope", {}).get(scope) != list(desired):
            raise ProgramScopeError(
                "refusing to write a ProgramSpec whose updated scope does not match"
            )
    reference_line: tuple[int, str, str] | None = None
    if reference is not None and not removals:
        raise ProgramScopeError(
            "--replace-reference needs the --remove of the module that defines "
            "OLD in the same call"
        )
    if reference is not None:
        old, new = reference
        updated, line_number, line_before, line_after = _replace_reference_text(
            text=updated,
            repo=repo,
            program=program.strip(),
            scopes_before=_import_scopes(payload, override=None),
            scopes_after=_import_scopes(payload, override=(scope, desired)),
            old=old,
            new=new,
        )
        reference_line = (line_number, line_before, line_after)
    changed = updated != text
    if changed and write:
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=absolute_spec.parent,
                prefix=f".{absolute_spec.name}.",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(updated)
                temporary.flush()
                os.fsync(temporary.fileno())
            temporary_path.chmod(absolute_spec.stat().st_mode)
            os.replace(temporary_path, absolute_spec)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    return ProgramScopeSyncResult(
        program_spec=spec_rel.as_posix(),
        scope=scope,
        added=tuple(item for item in additions if item not in existing),
        removed=tuple(item for item in removals if item in existing),
        changed=changed,
        replaced_reference=reference,
        reference_line_number=reference_line[0] if reference_line else None,
        reference_line_before=reference_line[1] if reference_line else None,
        reference_line_after=reference_line[2] if reference_line else None,
    )
