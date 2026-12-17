"""Content of a reviewed replacement that splits one module into child modules.

INACTIVE. Every public function that reads a candidate or decides anything
first calls ``_require_enabled()`` (the three text helpers ``target_of``,
``child_citation`` and ``move_map_sha256``, and the methods of the ``MoveMap``
value, do not: they read no candidate), which
refuses unless ``reviewed_replacement_split.enabled()`` is true: the split
switch (``REPLACEMENT_SPLIT_ENABLED``, ``False``) and the lane switch
(``REVIEWED_REPLACEMENT_ENABLED``, ``False``) must both be exactly ``True``.
Nothing in ``src/``, ``scripts/`` or a workflow calls this module, and the
record it builds says ``authorizes_signing: False``.

``reviewed_replacement_split.split_scope`` names the paths of a split. This
module reads their content and derives, by code and never from a declaration
of the candidate:

- the **source pins**: the replaced module names the selector's citation (or,
  in the retired plural form, only parts of it), and each new module names
  the citation of its own paragraph, which is the replaced module's citation
  followed by the new module's child path (in the plural form, one of the
  parts the replaced module names);
- the **move map**: each rule of the replaced module has exactly one
  successor, and no rule name is stated by two new modules. The successor is
  the new rule of the same name, or, when no new module states that name, the
  one new rule whose definition is equal (every key but name, source,
  summary and proof, with the type of each scalar, after the mapped names
  are substituted in formulas): a rename, one new rule for one old rule. A
  rule with no successor is a lost rule. Whether a same-name successor keeps
  its meaning, and whether a successor with another definition computes the same
  values, is the whole-tree comparison of a later slice, which runs the
  tests; until then such a pair is not mapped here;
- the **re-point** of each dependent: the bytes that result when every
  reference to the replaced module is replaced by the reference that the move
  map gives, and every bare read of a renamed rule in a formula of a module
  that imports the replaced module whole by the new name. A dependent of
  the candidate must be exactly those bytes. Not proven here: that no other
  import of that module supplies a rule of the old name (the whole-tree
  comparison of a later slice compiles and tests the importers);
- the **record** (admission record v4), which names every deletion.

The complete candidate tree is not read here (the pull request API serves
only the change set). ``leftover_reference_issues`` is the whole-tree rule
for the signing run: no file of the candidate tree may still name the
replaced module. See ``docs/local-reviewed-replacements.md``, "Split content
(inactive)".
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Callable, Final, Mapping, Sequence

from . import reviewed_replacement_split as split
from .checks import IssueSubject, ValidationIssue, declare_check

SWITCHED_OFF: Final = "reviewed replacement split content is switched off"
RECORD_SCHEMA: Final = "axiom-encode/reviewed-rulespec-replacement-admission/v4"
MOVE_MAP_SCHEMA: Final = "axiom-encode/reviewed-rulespec-replacement-move-map/v1"
MAX_DEPENDENTS: Final[int] = 256

_SITE: Final = "axiom_encode/reviewed_replacement_split_content.py"
_WHY: Final = (
    "A split deletes signed rules from main and lands their replacements "
    "under one signature. What moves where must follow from the bytes, so "
    "that no rule is lost, doubled or re-pointed by a claim of the candidate."
)
CHECK_SPLIT_ADMISSION = declare_check(
    "manifest:reviewed-replacement/split-admission",
    title="A reviewed replacement split is not the live candidate it names",
    requires=(
        "The pull request is open on current main with the exact head, its "
        "files are regular blobs bound to their Git ids, and each owner "
        "manifest of the replaced module covers exactly that module."
    ),
    why=_WHY,
    fix="Admit the replacement again on current main.",
    cause="encoder_output",
    gate="manifest",
    site=_SITE + ":verify_split_candidate",
)
CHECK_SPLIT_SOURCE_PIN = declare_check(
    "manifest:reviewed-replacement/split-source-pin",
    title="A module of a split is not bound to a paragraph of the replaced unit",
    requires=(
        "The replaced module names the selector's citation. Each new module "
        "names that citation followed by its own child path and carries a "
        "64-character source pin."
    ),
    why=_WHY,
    fix=(
        "Encode each new module from the paragraph of the replaced unit that "
        "its path names."
    ),
    cause="encoder_output",
    gate="manifest",
    site=_SITE + ":source_pins",
)
CHECK_SPLIT_MOVE_MAP = declare_check(
    "manifest:reviewed-replacement/split-move-map",
    title="A split loses a rule or states a rule twice",
    requires=(
        "Each rule of the replaced module is stated by exactly one new "
        "module, and no rule name is stated by two new modules."
    ),
    why=_WHY,
    fix=(
        "Encode the missing paragraph, or keep the replaced module until "
        "every rule has a new module; state each rule in one module only."
    ),
    cause="encoder_output",
    gate="manifest",
    site=_SITE + ":derive_move_map",
)
CHECK_SPLIT_REPOINT = declare_check(
    "manifest:reviewed-replacement/split-repoint",
    title="A dependent of a split is not the derived re-point",
    requires=(
        "Each modified dependent names the replaced module on main, and its "
        "candidate bytes are exactly its main bytes with every reference to "
        "the replaced module replaced by the reference the move map gives. No "
        "file still names the replaced module."
    ),
    why=_WHY,
    fix=(
        "Change in a dependent only the references to the replaced module, "
        "as the move map gives them. Land every other edit in its own pull "
        "request."
    ),
    cause="encoder_output",
    gate="manifest",
    site=_SITE + ":repoint",
)
CHECK_SPLIT_RECORD = declare_check(
    "manifest:reviewed-replacement/split-record",
    title="A split admission record does not name its change set",
    requires=(
        "The record names every removed, added and modified path of the "
        "change set, every move-map target is a new module under the "
        "replaced module's path, and the move-map digest is the digest of "
        "the map."
    ),
    why=_WHY,
    fix="Build the record again with verify_split_candidate.",
    cause="encoder_output",
    gate="manifest",
    site=_SITE + ":record_issues",
)

CHECK_SPLIT_WAIVER = declare_check(
    "manifest:reviewed-replacement/split-waiver-retire",
    title="A waiver of a module that a split deletes is not retired",
    requires=(
        "The waiver entry of each file that the split deletes is retired in "
        "the same landing: it has an active record and no pending record on "
        "the protected base, and the ledger after the landing is the "
        "protected base ledger without the entries of the deleted files."
    ),
    why=(
        "A split deletes the replaced module, so its waiver entry would name "
        "a file that is gone. Retiring removes a waiver. A landing must never "
        "add one or carry one over to a new module."
    ),
    fix=(
        "Compute the ledger after the landing from the protected base ledger "
        "and the retire operations. Withdraw a pending record of the replaced "
        "module on the protected base first."
    ),
    cause="encoder_output",
    gate="manifest",
    site=_SITE + ":deleted_file_waiver_operations",
)


class SplitContentError(ValueError):
    """The content is not one admissible split. Carries typed issues."""

    def __init__(self, issues: Sequence[ValidationIssue]):
        self.issues = list(issues)
        super().__init__("; ".join(str(issue) for issue in self.issues))


def _split_content_issue(
    check, message: str, *, module: str | None = None, rule: str | None = None
) -> ValidationIssue:
    return ValidationIssue(
        message, check=check, subject=IssueSubject(module=module, rule=rule)
    )


def _require_enabled() -> None:
    if not split.enabled():
        raise SplitContentError(
            [_split_content_issue(CHECK_SPLIT_ADMISSION, SWITCHED_OFF)]
        )


def _lane():
    _require_enabled()
    from . import reviewed_replacement_admission as admission

    return admission


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def target_of(path: str) -> str:
    """``us/regulations/7-cfr/273/4.yaml`` -> ``us:regulations/7-cfr/273/4``."""
    jurisdiction, _, rest = path.partition("/")
    return f"{jurisdiction}:{rest.removesuffix('.yaml')}"


def _bare(path: str) -> str:
    return path.partition("/")[2].removesuffix(".yaml")


def child_citation(citation: str, replaced: str, child: str) -> str:
    """The citation of the paragraph that the child path names."""
    if not child.startswith(split.child_prefix(replaced)) or not child.endswith(
        ".yaml"
    ):
        raise ValueError(f"{child} is not a child path of {replaced}")
    return citation + "/" + child[len(split.child_prefix(replaced)) : -len(".yaml")]


# --- Reading ------------------------------------------------------------------


def _load(raw: bytes, path: str, check) -> object:
    import yaml

    from .replacement_check import _UniqueKeyLoader

    try:
        if not isinstance(raw, bytes):
            raise TypeError("content is not bytes")
        payload = yaml.load(raw.decode("utf-8"), Loader=_UniqueKeyLoader)  # noqa: S506
        _require_tree(payload)
        return payload
    except Exception as exc:  # yaml.YAMLError, UnicodeError, RecursionError
        raise SplitContentError(
            [
                _split_content_issue(
                    check, f"{path} cannot be read as YAML: {exc}", module=path
                )
            ]
        ) from exc


MAX_DEPTH: Final[int] = 64
MAX_NODES: Final[int] = 500_000


def _require_tree(payload: object) -> None:
    """Refuse a document that an alias makes recursive, or that is too deep.

    Iterative, so a recursive or very deep document cannot exhaust the stack
    here or in a later walk. A collection that aliases share is read again
    only when it is reached deeper than before, so the work is bounded by
    the size of the document times ``MAX_DEPTH``; a collection that contains
    itself is reached deeper each time, until the bound refuses it.
    """
    stack: list[tuple[object, int]] = [(payload, 0)]
    deepest: dict[int, int] = {}
    while stack:
        value, depth = stack.pop()
        if not isinstance(value, (dict, list)):
            continue
        if depth > MAX_DEPTH:
            raise ValueError("the document is recursive or nested too deep")
        if deepest.get(id(value), -1) >= depth:
            continue
        deepest[id(value)] = depth
        children = (
            [*value.keys(), *value.values()] if isinstance(value, dict) else value
        )
        stack.extend((child, depth + 1) for child in children)
    # No collection contains itself and none is deeper than the bound, so
    # the size of the document as a tree is counted with one visit of each
    # collection. Aliases can make that size exponential; every later walk
    # that reads each path is bounded by it.
    sizes: dict[int, int] = {}

    def size(value: object) -> int:
        if not isinstance(value, (dict, list)):
            return 1
        if id(value) not in sizes:
            children = (
                [*value.keys(), *value.values()] if isinstance(value, dict) else value
            )
            total = 1
            for child in children:
                total += size(child)
                if total > MAX_NODES:
                    raise ValueError("the document is too large when aliases expand")
            sizes[id(value)] = total
        return sizes[id(value)]

    size(payload)


def _strings(payload: object):
    """Every decoded key and string value of a bounded document; a
    collection that aliases share is read once."""
    stack = [payload]
    seen: set[int] = set()
    while stack:
        value = stack.pop()
        if isinstance(value, (dict, list)):
            if id(value) in seen:
                continue
            seen.add(id(value))
        if isinstance(value, dict):
            stack.extend(value.keys())
            stack.extend(value.values())
        elif isinstance(value, list):
            stack.extend(value)
        elif isinstance(value, str):
            yield value


def _same(left: object, right: object) -> bool:
    """Equality of two bounded documents, with the type of each scalar.

    A pair of collections that aliases share is compared once, so the work
    is bounded by the size of the documents; ``==`` reads each path.
    """
    stack = [(left, right)]
    seen: set[tuple[int, int]] = set()
    while stack:
        a, b = stack.pop()
        if type(a) is not type(b):
            return False
        if isinstance(a, (dict, list)):
            if (id(a), id(b)) in seen:
                continue
            seen.add((id(a), id(b)))
            if len(a) != len(b):
                return False
            if isinstance(a, dict):
                if any(key not in b for key in a):
                    return False
                stack.extend((item, b[key]) for key, item in a.items())
            else:
                stack.extend(zip(a, b, strict=True))
        elif a != b and not (a != a and b != b):  # NaN is equal to NaN here
            return False
    return True


def _malformed():
    raise SplitContentError(
        [
            _split_content_issue(
                CHECK_SPLIT_ADMISSION, "split content input is malformed"
            )
        ]
    )


_ARGUMENT_ERRORS: Final = (
    AttributeError,
    IndexError,
    KeyError,
    RecursionError,
    TypeError,
    ValueError,
)


def _typed_arguments(function):
    """A hostile argument is a typed refusal, not a crash of the caller.

    The public functions check the shape of what they read; this is the net
    under those checks. ``SplitContentError`` is a ``ValueError`` and passes
    through unchanged.
    """

    @functools.wraps(function)
    def guarded(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except SplitContentError:
            raise
        except _ARGUMENT_ERRORS:
            _require_enabled()
            _malformed()

    return guarded


def _require_files(*mappings: object) -> None:
    for mapping in mappings:
        if not isinstance(mapping, Mapping) or not all(
            isinstance(key, str) and isinstance(value, bytes)
            for key, value in mapping.items()
        ):
            _malformed()


def _names(raw: bytes, path: str) -> tuple[dict[str, dict], tuple[str, ...]]:
    """({rule name: rule}, input names) of one module, each without a repeat."""
    from .replacement_check import (
        ReplacementCheckError,
        _module_inputs,
        _module_rules,
    )

    payload = _load(raw, path, CHECK_SPLIT_MOVE_MAP)
    try:
        rules = _module_rules(payload, path)
        inputs = _module_inputs(payload, path)
    except (ReplacementCheckError, RecursionError, TypeError, ValueError) as exc:
        raise SplitContentError(
            [_split_content_issue(CHECK_SPLIT_MOVE_MAP, str(exc), module=path)]
        ) from exc
    odd = sorted(
        str(name)
        for name in [*rules, *inputs]
        if not isinstance(name, str) or _IDENTIFIER.fullmatch(name) is None
    )
    if odd:
        raise SplitContentError(
            [
                _split_content_issue(
                    CHECK_SPLIT_MOVE_MAP,
                    f"{path} has a rule or input name that is not an identifier: "
                    f"{odd[0]!r}",
                    module=path,
                )
            ]
        )
    return rules, tuple(sorted(inputs))


_IDENTIFIER: Final = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


_NOT_DEFINITION: Final = frozenset({"name", "source", "summary"})
_FORMULA_STRING: Final = re.compile(r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'")


def _outside_strings(formula: str, rewrite: Callable[[str], str]) -> str:
    """``rewrite`` on each part of a formula that is not a string literal."""
    out: list[str] = []
    last = 0
    for match in _FORMULA_STRING.finditer(formula):
        out.append(rewrite(formula[last : match.start()]))
        out.append(match.group(0))
        last = match.end()
    out.append(rewrite(formula[last:]))
    return "".join(out)


def _formula_names(names: Mapping[str, str]) -> Callable[[str], str]:
    """Substitutes each whole identifier of a formula that ``names`` maps."""
    token = re.compile(r"(?<![A-Za-z0-9_#.:])[A-Za-z_][A-Za-z0-9_]*(?![A-Za-z0-9_])")

    def substitute(text: str) -> str:
        return token.sub(lambda m: names.get(m.group(0), m.group(0)), text)

    return lambda formula: _outside_strings(formula, substitute)


def _definition(rule: dict, label: str, names: Mapping[str, str]) -> str:
    """The canonical definition of one rule: every key of the rule except
    its name, source, summary and proof, with the type of each key and
    scalar. ``names`` maps a new rule name to the old name it succeeds;
    those are substituted in formulas, outside string literals, so a formula
    over renamed rules compares equal to the old formula. Nothing is
    normalized: another spelling of a date or number is another definition.
    """
    from .replacement_check import _interface_metadata

    try:
        body = {key: value for key, value in rule.items() if key not in _NOT_DEFINITION}
        if "metadata" in body:
            body["metadata"] = _interface_metadata(body["metadata"])
            if body["metadata"] is None:
                del body["metadata"]
        rewrite = _formula_names(names) if names else None
        # A formula is found by its key at any depth of the rule (a version
        # holds it); the substitution applies only there.
        return json.dumps(_typed_rule(body, rewrite), sort_keys=True)
    except (RecursionError, TypeError, ValueError) as exc:
        raise SplitContentError(
            [_split_content_issue(CHECK_SPLIT_MOVE_MAP, f"{label}: {exc}", rule=label)]
        ) from exc


def _typed_rule(value: object, rewrite: Callable[[str], str] | None) -> object:
    if isinstance(value, dict):
        pairs = []
        for key, item in value.items():
            if key == "formula" and isinstance(item, str):
                typed = ["formula", rewrite(item) if rewrite else item]
            else:
                typed = _typed_rule(item, rewrite)
            pairs.append([[type(key).__name__, str(key)], typed])
        return {"map": sorted(pairs, key=lambda pair: pair[0])}
    if isinstance(value, list):
        return {"list": [_typed_rule(item, rewrite) for item in value]}
    return [type(value).__name__, str(value)]


def _reads(rule: dict, label: str) -> set[str]:
    """Each identifier in a formula of one rule, outside string literals."""
    found: set[str] = set()

    def note(text: str) -> str:
        found.update(_IDENTIFIER.findall(text))
        return text

    _typed_rule(
        {key: value for key, value in rule.items() if key not in _NOT_DEFINITION},
        lambda formula: _outside_strings(formula, note),
    )
    return found


# --- Source pins --------------------------------------------------------------

_CITATION: Final = re.compile(r"[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*")


def _retired_plural_citations(raw: bytes, path: str) -> list[str] | None:
    """The citations of a module in the retired plural form, else ``None``.

    A module that was encoded from several source units names them in
    ``module.source_verification.corpus_citation_paths`` and has no
    ``corpus_citation_path``. Such a module is replaced by one module per
    unit, so its list is what binds it to the split.
    """
    try:
        payload = _load(raw, path, CHECK_SPLIT_SOURCE_PIN)
    except SplitContentError:
        return None  # the strict pin reader refuses it with its own message
    module = payload.get("module") if isinstance(payload, dict) else None
    block = module.get("source_verification") if isinstance(module, dict) else None
    if not isinstance(block, dict) or "corpus_citation_path" in block:
        return None
    paths = block.get("corpus_citation_paths")
    if not isinstance(paths, list):
        return None
    return (
        [item for item in paths if isinstance(item, str)]
        if all(isinstance(item, str) for item in paths)
        else []
    )


@_typed_arguments
def source_pins(
    replaced: str, citation: str, old_raw: bytes, new: Mapping[str, bytes]
) -> dict[str, dict[str, str]]:
    """``{new path: {citation, source_sha256}}``, or refuse with every finding."""
    _require_enabled()
    _require_files({replaced: old_raw} if isinstance(replaced, str) else None, new)
    if (
        not isinstance(citation, str)
        or _CITATION.fullmatch(citation) is None
        or any(part in {".", ".."} for part in citation.split("/"))
        or not all(
            path.startswith(split.child_prefix(replaced)) and path.endswith(".yaml")
            for path in new
        )
    ):
        _malformed()
    from .reviewed_pr_admission import AdmissionError, read_candidate_source_pin

    def pin(raw: bytes, path: str, expected: str) -> dict[str, str] | None:
        try:
            named, digest = read_candidate_source_pin(raw)
        except AdmissionError as exc:
            issues.append(
                _split_content_issue(
                    CHECK_SPLIT_SOURCE_PIN, f"{path}: {exc}", module=path
                )
            )
            return None
        if named != expected:
            issues.append(
                _split_content_issue(
                    CHECK_SPLIT_SOURCE_PIN,
                    f"{path} names the citation {named!r}; its place in the "
                    f"split is {expected}",
                    module=path,
                )
            )
            return None
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            issues.append(
                _split_content_issue(
                    CHECK_SPLIT_SOURCE_PIN,
                    f"{path} has no 64-character lowercase hex source_sha256",
                    module=path,
                )
            )
            return None
        return {"citation": expected, "source_sha256": digest}

    issues: list[ValidationIssue] = []
    plural = _retired_plural_citations(old_raw, replaced)
    if plural is None:
        pin(old_raw, replaced, citation)
    elif not plural or not all(item.startswith(citation + "/") for item in plural):
        issues.append(
            _split_content_issue(
                CHECK_SPLIT_SOURCE_PIN,
                f"{replaced} names citations that are not parts of {citation}",
                module=replaced,
            )
        )
    result = {}
    for path in sorted(new):
        expected = child_citation(citation, replaced, path)
        if plural is not None and expected not in plural:
            issues.append(
                _split_content_issue(
                    CHECK_SPLIT_SOURCE_PIN,
                    f"{path} has the place {expected} in the split, which is not "
                    f"one of the citations that {replaced} names",
                    module=path,
                )
            )
            continue
        found = pin(new[path], path, expected)
        if found is not None:
            result[path] = found
    if issues:
        raise SplitContentError(issues)
    return result


# --- Move map -----------------------------------------------------------------


@dataclass(frozen=True)
class MoveMap:
    """Where each name of the replaced module is stated after the split."""

    replaced: str
    modules: tuple[str, ...]
    # (old rule name, the one new module that states its successor, the
    # successor's name), sorted by old name. The names differ for a rename.
    rules: tuple[tuple[str, str, str], ...]
    # (input name, the new modules that declare it), sorted by name.
    inputs: tuple[tuple[str, tuple[str, ...]], ...]

    def record(self) -> dict:
        return {
            "inputs": {name: list(paths) for name, paths in self.inputs},
            "modules": list(self.modules),
            "replaced": self.replaced,
            "rules": {
                old: {"module": path, "name": name} for old, path, name in self.rules
            },
            "schema": MOVE_MAP_SCHEMA,
        }

    def sha256(self) -> str:
        return move_map_sha256(self.record())

    def renames(self) -> dict[str, str]:
        return {old: name for old, _path, name in self.rules if old != name}


def move_map_sha256(record: Mapping) -> str:
    return _sha256(
        json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


@_typed_arguments
def derive_move_map(replaced: str, old_raw: bytes, new: Mapping[str, bytes]) -> MoveMap:
    """The move map of a split, or refuse with every lost and doubled rule."""
    _require_enabled()
    return _derive_move_map(replaced, old_raw, new, {})


def _derive_move_map(
    replaced: str,
    old_raw: bytes,
    new: Mapping[str, bytes],
    declared_pairs: Mapping[str, tuple[str, str]],
) -> MoveMap:
    """``derive_move_map`` with successors that are declared, not derived.

    ``declared_pairs`` maps an old rule to (new module, new name). Only the
    value proof passes one: it checks
    each pair first, and a map with a declared pair admits nothing until the
    values are proven. Every other caller passes none.
    """
    _require_files({replaced: old_raw} if isinstance(replaced, str) else None, new)
    if not all(
        path.startswith(split.child_prefix(replaced))
        and path.endswith(".yaml")
        and not path.endswith(".test.yaml")
        for path in new
    ):
        _malformed()
    old_rules, old_inputs = _names(old_raw, replaced)
    stated: dict[str, list[str]] = {}
    declared: dict[str, list[str]] = {}
    free: dict[tuple[str, str], dict] = {}
    for path in sorted(new):
        rules, inputs = _names(new[path], path)
        for name in rules:
            stated.setdefault(name, []).append(path)
            if name not in old_rules:
                free[(path, name)] = rules[name]
        for name in inputs:
            declared.setdefault(name, []).append(path)
    issues: list[ValidationIssue] = []
    for name in sorted(stated):
        if len(stated[name]) > 1:
            issues.append(
                _split_content_issue(
                    CHECK_SPLIT_MOVE_MAP,
                    f"rule {name} is stated by {', '.join(stated[name])}; a split "
                    "states each rule in one module",
                    module=stated[name][0],
                    rule=name,
                )
            )
    if issues:
        # Names are not unique, so no rename is derived; a rule that no new
        # module states by name is reported with the doubled ones.
        issues.extend(
            _split_content_issue(
                CHECK_SPLIT_MOVE_MAP,
                f"rule {name} of {replaced} is stated by no new module; a split "
                "loses no rule",
                module=replaced,
                rule=name,
            )
            for name in sorted(old_rules)
            if name not in stated
        )
        raise SplitContentError(issues)
    # Renames, to a fixed point: a formula over renamed rules is equal only
    # after the names it reads are mapped.
    successor: dict[str, tuple[str, str]] = {
        name: (stated[name][0], name) for name in old_rules if name in stated
    }
    for name in sorted(declared_pairs):
        # Checked by the caller: an old rule with no same-name successor and
        # a new rule that is not the same-name successor of an old rule.
        if name in successor or declared_pairs[name] not in free:
            _malformed()
        successor[name] = declared_pairs[name]
        del free[declared_pairs[name]]
    wanted = {
        name: _definition(old_rules[name], f"{replaced}#{name}", {})
        for name in old_rules
        if name not in successor
    }
    # A definition is compared only when each rule that it reads is mapped:
    # an old rule reads old rules, a new rule reads new rules, and a name
    # that is unmapped on one side could be another thing on the other side
    # (an input of the old module under the name of a new rule). So the
    # rules that read nothing are mapped first, then their readers.
    new_names = {name for _path, name in free}
    reads_old = {
        name: _reads(old_rules[name], name) & set(old_rules) for name in wanted
    }
    reads_new = {key: _reads(rule, key[1]) & new_names for key, rule in free.items()}
    # Old rule -> the new rules with its definition, when that is not one
    # new rule for one old rule.
    several: dict[str, list[tuple[str, str]]] = {}
    progress = True
    while progress and len(successor) < len(old_rules):
        progress = False
        back = {new_name: old for old, (_p, new_name) in successor.items()}
        # The definition of a new rule is final once the rules it reads are
        # mapped, so two old rules with one definition meet it in one pass.
        by_definition: dict[str, list[tuple[str, str]]] = {}
        for key in sorted(free):
            if reads_new[key] <= set(back):
                by_definition.setdefault(
                    _definition(free[key], f"{key[0]}#{key[1]}", back), []
                ).append(key)
        candidates = {
            name: by_definition.get(wanted[name], [])
            for name in sorted(wanted)
            if name not in successor and reads_old[name] <= set(successor)
        }
        claims: dict[tuple[str, str], int] = {}
        for equal in candidates.values():
            for key in equal:
                claims[key] = claims.get(key, 0) + 1
        several = {}
        for name, equal in candidates.items():
            # One new rule for one old rule; a new rule that two old rules
            # could take is the successor of neither.
            if len(equal) == 1 and claims[equal[0]] == 1:
                successor[name] = equal[0]
                progress = True
            elif equal:
                several[name] = equal
    for name in sorted(old_rules):
        if name in successor:
            continue
        issues.append(
            _split_content_issue(
                CHECK_SPLIT_MOVE_MAP,
                f"rule {name} of {replaced} has no single successor: its "
                "definition is that of "
                + ", ".join(f"{path}#{new}" for path, new in several[name])
                + ", and no one new rule is the successor of one old rule"
                if name in several
                else f"rule {name} of {replaced} is stated by no new module, and "
                "no new rule has its definition; a split loses no rule",
                module=replaced,
                rule=name,
            )
        )
    if issues:
        raise SplitContentError(issues)
    # The substitution maps a new name to an old name, so a new module that
    # still uses the old name of a renamed rule (as an input, in a formula,
    # under any key) would compare equal and read another thing. The old
    # name of a renamed rule is nowhere in the new modules.
    renamed = sorted(old for old, (_path, name) in successor.items() if old != name)
    if renamed:
        word = re.compile(
            r"(?<![A-Za-z0-9_])(?:"
            + "|".join(
                re.escape(name) for name in sorted(renamed, key=len, reverse=True)
            )
            + r")(?![A-Za-z0-9_])"
        )
        for path in sorted(new):
            found = sorted(
                {
                    match.group(0)
                    for item in _strings(_load(new[path], path, CHECK_SPLIT_MOVE_MAP))
                    for match in word.finditer(item)
                }
            )
            issues.extend(
                _split_content_issue(
                    CHECK_SPLIT_MOVE_MAP,
                    f"{path} still uses {name}, the old name of a rule that the "
                    f"split renames to {successor[name][1]}; its successor cannot "
                    "be derived",
                    module=path,
                    rule=name,
                )
                for name in found
            )
        if issues:
            raise SplitContentError(issues)
    return MoveMap(
        replaced=replaced,
        modules=tuple(sorted(new)),
        rules=tuple((name, *successor[name]) for name in sorted(old_rules)),
        # An old module can read an input that it does not declare, so each
        # input that a new module declares has its homes here too.
        inputs=tuple(
            (name, tuple(declared.get(name, ())))
            for name in sorted({*old_inputs, *declared})
        ),
    )


# --- Re-point -----------------------------------------------------------------

_BEFORE: Final = r"(?<![A-Za-z0-9_./:-])"
# A symbol ends where no character of a longer symbol follows.
_SYMBOL: Final = r"#([A-Za-z_][A-Za-z0-9_.]*)(?![A-Za-z0-9_./-])"
# The module's name ends here: no character of a longer name follows. A dot
# continues a name (``4.305``) unless it starts the suffix of the module file
# or of its companion.
_AFTER: Final = r"(?![A-Za-z0-9_/-]|\.(?!(?:test\.)?ya?ml(?![A-Za-z0-9_]))[A-Za-z0-9_])"


class _NotDerivable(Exception):
    pass


def _references(replaced: str, path: str) -> Callable[[str], bool]:
    """Whether a text of the file ``path`` names the replaced module itself
    (not a child, not a longer name).

    Three spellings resolve to the module: ``<country>:<name>`` (also with
    spaces at the colon, in a quoted string); the repository path, with or
    without its suffix, also of its companion and after ``./``; and, in a file of the same country, the
    name with no country, which the import reader resolves to the file's
    own country. A program file is read for the first two only: its scope
    entries have no country and are resolved by ``_scope_lists``.
    """
    country, _, name = replaced.removesuffix(".yaml").partition("/")
    own = None if path.startswith(split.PROGRAM_ROOT + "/") else path.split("/")[0]
    by_path = re.compile(
        r"(?<![A-Za-z0-9_-])" + re.escape(f"{country}/{name}") + _AFTER
    )
    by_name = re.compile(
        r"(?<![A-Za-z0-9_./-])(?:([A-Za-z0-9_-]+)(\s*):(\s*))?"
        + re.escape(name)
        + _AFTER
    )

    def names(text: str) -> bool:
        if by_path.search(text) is not None:
            return True
        for match in by_name.finditer(text):
            prefix, _before, after = match.groups()
            if prefix == country:
                return True
            # ``key: <name>`` is a mapping key, not a country: the name has
            # no country there.
            if (prefix is None or after) and own == country:
                return True
        return False

    return names


def _bare_names(move_map: MoveMap) -> re.Pattern | None:
    """A renamed rule of the replaced module, read by its bare name in a
    formula. A name next to a path or reference character is not matched:
    what is left of the old name refuses in ``_require_no_old_name``."""
    renames = move_map.renames()
    if not renames:
        return None
    names = "|".join(re.escape(name) for name in sorted(renames, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9_#.:/])(?:{names})(?![A-Za-z0-9_#:/])")


def _old_names(move_map: MoveMap) -> re.Pattern | None:
    """An old name of a renamed rule, wherever it stands as a whole word."""
    renames = move_map.renames()
    if not renames:
        return None
    names = "|".join(re.escape(name) for name in sorted(renames, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9_])(?:{names})(?![A-Za-z0-9_])")


def _reads_by_bare_name(payload: object, kind: str, move_map: MoveMap) -> bool:
    """Whether the file reads the rules of the replaced module by their bare
    names: a module that imports the replaced module whole."""
    imports = payload.get("imports") if isinstance(payload, dict) else None
    return (
        kind == split.DEPENDENT_MODULE
        and isinstance(imports, list)
        and target_of(move_map.replaced) in imports
    )


def _symbol_rewriter(move_map: MoveMap) -> Callable[[str], str]:
    """Rewrites each ``<target>#<name>`` to the reference to its home."""
    rules = {old: (path, name) for old, path, name in move_map.rules}
    inputs = dict(move_map.inputs)
    token = re.compile(_BEFORE + re.escape(target_of(move_map.replaced)) + _SYMBOL)

    def home(match: re.Match) -> str:
        symbol = match.group(1)
        if symbol.startswith("input."):
            homes = inputs.get(symbol.removeprefix("input."), ())
            if len(homes) != 1:
                raise _NotDerivable(
                    f"input {symbol.removeprefix('input.')} is declared by "
                    f"{len(homes)} new modules; the reference has no single home"
                )
            return f"{target_of(homes[0])}#{symbol}"
        if "." in symbol:
            raise _NotDerivable(f"the reference #{symbol} is of a kind with no rule")
        if symbol not in rules:
            raise _NotDerivable(f"{symbol} is not a rule of the replaced module")
        path, name = rules[symbol]
        return f"{target_of(path)}#{name}"

    return lambda text: token.sub(home, text)


def _bare_rewriter(move_map: MoveMap) -> Callable[[str], str]:
    """Rewrites each bare read of a renamed rule to the new name."""
    renames = move_map.renames()
    names = _bare_names(move_map)
    if names is None:
        return lambda text: text
    return lambda text: names.sub(lambda match: renames[match.group(0)], text)


def _program_roots(payload: object, path: str) -> dict[str, str]:
    """``{scope key: jurisdiction directory}`` of one program file."""
    name = payload.get("program") if isinstance(payload, dict) else None
    parts = path.split("/")
    if not isinstance(name, str) and len(parts) < 3:
        raise _NotDerivable("the program names no jurisdiction")
    jurisdiction = name.split("/", 1)[0] if isinstance(name, str) else parts[1]
    return {"federal": jurisdiction.split("-", 1)[0], "state": jurisdiction}


def _scope_lists(payload: object, path: str) -> list[tuple[str, list]]:
    """(jurisdiction directory, entry list) of each scope of a program."""
    scope = payload.get("scope") if isinstance(payload, dict) else None
    if scope is None:
        return []
    if not isinstance(scope, dict):
        raise _NotDerivable("the program scope is not a mapping")
    roots = _program_roots(payload, path)
    result = []
    lists: set[int] = set()
    from .replacement_check import _is_canonical

    for key, entries in scope.items():
        if key == "jurisdictions":
            # Names of jurisdictions, not module paths; a list that it shares
            # with a scope (an alias) is refused, in either key order.
            if id(entries) in lists:
                raise _NotDerivable("two program scopes share one list")
            lists.add(id(entries))
            continue
        if key not in roots:
            raise _NotDerivable(f"the program scope key {key!r} is not known")
        if entries is None:
            continue
        if not isinstance(entries, list):
            raise _NotDerivable(f"the program scope {key!r} is not a list")
        # One list under two keys (an alias) has two jurisdictions: an entry
        # of it has no single module.
        if id(entries) in lists:
            raise _NotDerivable("two program scopes share one list")
        lists.add(id(entries))
        for entry in entries:
            # One spelling only: the scope reader strips and normalizes, so
            # another spelling could still resolve to the replaced module.
            if (
                not isinstance(entry, str)
                or not _is_canonical(entry)
                or entry.endswith((".yaml", ".yml"))
            ):
                raise _NotDerivable(
                    f"the program scope entry {entry!r} has no single spelling"
                )
        result.append((roots[key], entries))
    return result


def _decoded_repoint(payload: object, path: str, kind: str, move_map: MoveMap):
    """The re-point on the decoded document: the meaning the bytes must have.

    A reference is rewritten in every key and string. A bare read of a
    renamed rule is rewritten only in a formula, outside its string
    literals, and only in a module that imports the replaced module whole.
    """
    old = target_of(move_map.replaced)
    children = [target_of(item) for item in move_map.modules]
    rewrite = _symbol_rewriter(move_map)
    bare = (
        _bare_rewriter(move_map)
        if _reads_by_bare_name(payload, kind, move_map)
        else None
    )

    def formula(text: str) -> str:
        text = rewrite(text)
        return _outside_strings(text, bare) if bare is not None else text

    # A collection that aliases share is rewritten once.
    done: dict[int, object] = {}

    def walk(value: object) -> object:
        if isinstance(value, (dict, list)):
            if id(value) not in done:
                done[id(value)] = rebuilt(value)
            return done[id(value)]
        return rewrite(value) if isinstance(value, str) else value

    def rebuilt(value: object) -> object:
        if isinstance(value, dict):
            out = {}
            for key, item in value.items():
                new_key = rewrite(key) if isinstance(key, str) else key
                # Defensive: the rewritten text then repeats a key, which
                # the loader refuses before this comparison.
                if new_key in out:
                    raise _NotDerivable("two keys become one after the re-point")
                out[new_key] = (
                    formula(item)
                    if key == "formula" and isinstance(item, str)
                    else walk(item)
                )
            return out
        if isinstance(value, list):
            out_list: list[object] = []
            for item in value:
                if item == old:
                    out_list.extend(children)
                else:
                    out_list.append(walk(item))
            return out_list
        return value

    result = walk(payload)
    if kind == split.DEPENDENT_PROGRAM:
        for root, entries in _scope_lists(result, path):
            expanded: list[object] = []
            for entry in entries:
                if isinstance(entry, str) and f"{root}/{entry}.yaml" == (
                    move_map.replaced
                ):
                    expanded.extend(_bare(item) for item in move_map.modules)
                else:
                    expanded.append(entry)
            entries[:] = expanded
    _require_no_old_name(result, move_map)
    return result


def _require_no_old_name(result: object, move_map: MoveMap) -> None:
    """Refuse when the old name of a renamed rule is left in the document.

    What is left is not a read that the derivation knows: a rule of another
    import (``<other>#<name>``), a string literal, a key, a read in a file
    that does not import the replaced module whole.
    """
    old = _old_names(move_map)
    if old is None:
        return
    for item in _strings(result):
        found = old.search(item)
        if found is not None:
            raise _NotDerivable(
                f"{found.group(0)} is renamed by the split and is left in a "
                "place where the read has no derived owner"
            )


def _still_names(raw: bytes, path: str, replaced: str) -> str | None:
    """Why a file is not proven free of the replaced module, or ``None``.

    The text is read, and for a YAML file every decoded key and string too
    (a quoted scalar can spell the name with escapes). A program file is
    also read for a scope entry that resolves to the replaced module. A file
    that cannot be read is not proven free.
    """
    reference = _references(replaced, path)
    names = f"still names the replaced module {replaced}"
    try:
        text = raw.decode("utf-8")
    except UnicodeError:
        return "is not UTF-8 text, so it is not proven free of " + replaced
    if reference(text):
        return names
    if not path.endswith((".yaml", ".yml")):
        return None
    try:
        payload = _load(raw, path, CHECK_SPLIT_REPOINT)
        if any(reference(item) for item in _strings(payload)):
            return names
        if path.startswith(split.PROGRAM_ROOT + "/") and any(
            f"{root}/{entry}.yaml" == replaced
            for root, entries in _scope_lists(payload, path)
            for entry in entries
        ):
            return names
    except (SplitContentError, _NotDerivable):
        return "cannot be read, so it is not proven free of " + replaced
    return None


def _require_renames_derivable(
    text: str, payload: object, kind: str, move_map: MoveMap
) -> None:
    """Refuse a dependent in which a bare rename would not be the same read.

    A module that imports the replaced module reads its rules by bare name,
    so a rename rewrites those names. That is the same read only when the
    module defines neither the old nor the new name and does not use the new
    name already. A test or program file names rules of its own module by
    bare name, so a bare renamed name there has no derived owner.
    """
    renames = move_map.renames()
    if not renames:
        return
    if kind != split.DEPENDENT_MODULE:
        token = re.compile(_BEFORE + re.escape(target_of(move_map.replaced)) + _SYMBOL)
        found = _old_names(move_map).search(token.sub("", text))
        if found is not None:
            raise _NotDerivable(
                f"{found.group(0)} is renamed by the split and is used here by "
                "its bare name, which names no module"
            )
        return
    own: set[str] = set()
    for key in ("rules", "inputs") if isinstance(payload, dict) else ():
        for item in (
            payload.get(key) or () if isinstance(payload.get(key), list) else ()
        ):
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                own.add(item["name"])
    clash = sorted(own & (set(renames) | set(renames.values())))
    if clash:
        raise _NotDerivable(
            f"the module defines {clash[0]}, a name that the split renames"
        )
    used = {match.group(0) for match in _IDENTIFIER.finditer(text)}
    taken = sorted(used & set(renames.values()))
    if taken:
        raise _NotDerivable(
            f"the module already uses {taken[0]}, the new name of a renamed rule"
        )


@_typed_arguments
def repoint(raw: bytes, *, path: str, kind: str, move_map: MoveMap) -> bytes:
    """The derived bytes of one dependent, or refuse.

    Line by line: a list item that is exactly the replaced module's target
    (in a program file: its scope entry) becomes one item per new module, in
    path order, with the same indentation and quoting; every
    ``<target>#<name>`` becomes the reference to the one new module that
    states the name. The result must decode to the re-point of the decoded
    document, so a list-item rewrite inside a block scalar, or of a program
    entry of another jurisdiction, refuses. The result names the replaced
    module nowhere, in its text or in a decoded string, and it differs from
    the input.
    """
    _require_enabled()
    if (
        not isinstance(raw, bytes)
        or not isinstance(path, str)
        or not isinstance(move_map, MoveMap)
        or kind
        not in {
            split.DEPENDENT_MODULE,
            split.DEPENDENT_COMPANION,
            split.DEPENDENT_PROGRAM,
        }
    ):
        _malformed()
    return _repoint(raw, path=path, kind=kind, move_map=move_map)


def _refuse_repoint(path: str, message: str):
    raise SplitContentError(
        [_split_content_issue(CHECK_SPLIT_REPOINT, f"{path}: {message}", module=path)]
    )


def _repoint(raw: bytes, *, path: str, kind: str, move_map: MoveMap) -> bytes:
    try:
        text = raw.decode("utf-8")
    except UnicodeError:
        _refuse_repoint(path, "is not UTF-8 text")
    names = [(target_of(move_map.replaced), [target_of(p) for p in move_map.modules])]
    if kind == split.DEPENDENT_PROGRAM:
        names.append((_bare(move_map.replaced), [_bare(p) for p in move_map.modules]))
    items = [
        (
            re.compile(
                r"([ \t]*-[ \t]+)([\"']?)" + re.escape(old) + r"\2([ \t]*)(\r?\n?)"
            ),
            children,
        )
        for old, children in names
    ]
    symbols = _symbol_rewriter(move_map)
    out: list[str] = []
    try:
        before = _load(raw, path, CHECK_SPLIT_REPOINT)
        _require_renames_derivable(text, before, kind, move_map)
        bare = (
            _bare_rewriter(move_map)
            if _reads_by_bare_name(before, kind, move_map)
            else None
        )

        def rewrite(line: str) -> str:
            line = symbols(line)
            return bare(line) if bare is not None else line

        for line in text.splitlines(keepends=True):
            for pattern, children in items:
                match = pattern.fullmatch(line)
                if match is not None:
                    lead, quote, _trail, end = match.groups()
                    out.extend(
                        f"{lead}{quote}{child}{quote}{end}" for child in children
                    )
                    break
            else:
                out.append(rewrite(line))
        derived = "".join(out)
        after = _load(derived.encode("utf-8"), path, CHECK_SPLIT_REPOINT)
        if kind == split.DEPENDENT_PROGRAM:
            _scope_lists(before, path)  # refuses a scope it cannot read
        if not _same(_decoded_repoint(before, path, kind, move_map), after):
            raise _NotDerivable(
                "the rewritten text does not decode to the re-pointed document"
            )
    except _NotDerivable as exc:
        _refuse_repoint(path, f"the re-point cannot be derived: {exc}")
    left = _still_names(derived.encode("utf-8"), path, move_map.replaced)
    if left is not None:
        _refuse_repoint(path, f"the re-point cannot be derived: the result {left}")
    if derived == text:
        _refuse_repoint(
            path,
            f"does not name {move_map.replaced} on main; it is not a dependent "
            "of the split",
        )
    return derived.encode("utf-8")


@_typed_arguments
def dependent_issues(
    move_map: MoveMap,
    dependents: Sequence[tuple[str, str]],
    base_files: Mapping[str, bytes],
    head_files: Mapping[str, bytes],
) -> list[ValidationIssue]:
    """One issue per dependent that is not exactly its derived re-point."""
    _require_enabled()
    _require_files(base_files, head_files)
    if (
        not isinstance(move_map, MoveMap)
        or not isinstance(dependents, (list, tuple))
        or not all(
            isinstance(item, tuple)
            and len(item) == 2
            and item[0] in base_files
            and item[0] in head_files
            for item in dependents
        )
    ):
        _malformed()
    issues: list[ValidationIssue] = []
    for path, kind in dependents:
        try:
            derived = repoint(base_files[path], path=path, kind=kind, move_map=move_map)
        except SplitContentError as exc:
            issues.extend(exc.issues)
            continue
        head = head_files[path]
        if head == derived:
            continue
        left = _still_names(head, path, move_map.replaced) is not None
        issues.append(
            _split_content_issue(
                CHECK_SPLIT_REPOINT,
                f"{path} still names the replaced module {move_map.replaced}"
                if left
                else f"{path} is not the derived re-point: it differs from its "
                "main bytes in more than the references to "
                f"{move_map.replaced}",
                module=path,
            )
        )
    return issues


@_typed_arguments
def leftover_reference_issues(
    files: Mapping[str, bytes], replaced: str
) -> list[ValidationIssue]:
    """Every file of a candidate tree that still names the replaced module.

    For the signing run, over the complete candidate tree (``_still_names``
    for each file). The waiver ledger is such a file while it holds an entry
    for the replaced module: the transition must retire it first.
    """
    _require_enabled()
    _require_files(files)
    if not isinstance(replaced, str):
        _malformed()
    issues: list[ValidationIssue] = []
    for path in sorted(files):
        reason = _still_names(files[path], path, replaced)
        if reason is not None:
            issues.append(
                _split_content_issue(
                    CHECK_SPLIT_REPOINT, f"{path} {reason}", module=path
                )
            )
    return issues


# --- Record -------------------------------------------------------------------

_RECORD_KEYS: Final = frozenset(
    {
        "added",
        "authorizes_signing",
        "base_commit",
        "candidate_commit",
        "changed_paths",
        "citation",
        "dependents",
        "ignored_at_position",
        "index_changed",
        "move_map",
        "move_map_sha256",
        "owners",
        "pr",
        "removed",
        "replaced",
        "repository",
        "schema",
        "waiver_transition",
    }
)
_ADDED_KEYS: Final = frozenset(
    {
        "citation",
        "companion_path",
        "companion_sha256",
        "path",
        "sha256",
        "source_sha256",
    }
)
_DEPENDENT_KEYS: Final = frozenset({"base_sha256", "head_sha256", "kind", "path"})
_REPLACED_KEYS: Final = frozenset(
    {"companion_path", "companion_sha256", "path", "sha256"}
)
_HEX64: Final = re.compile(r"[0-9a-f]{64}")
_SHA1: Final = re.compile(r"[0-9a-f]{40}")
_IGNORED_KEYS: Final = frozenset(
    {"blob_sha", "coverage", "layout", "path", "sha256", "size"}
)
_OWNER_KEYS: Final = frozenset(
    {
        "binds_current_bytes",
        "blob_sha",
        "coverage",
        "evidence",
        "layout",
        "path",
        "reasons",
        "sha256",
        "signature_verified",
        "size",
    }
)


@_typed_arguments
def split_admission_record(
    *,
    repository: str,
    pr: int,
    base_commit: str,
    candidate_commit: str,
    citation: str,
    scope: split.SplitScope,
    move_map: MoveMap,
    pins: Mapping[str, Mapping[str, str]],
    digests: Mapping[str, str],
    base_digests: Mapping[str, str],
    owners: Sequence[Mapping],
    ignored_at_position: Sequence[Mapping],
) -> dict:
    """Admission record v4. ``digests`` are of candidate bytes, ``base_digests``
    of main bytes.

    ``removed`` names every deletion. ``changed_paths`` names every path of
    main whose bytes change or disappear: the paths a waiver ledger
    transition (``retire``, ``reduce``, ``consume``) may hold one operation
    for. ``waiver_transition`` is ``None`` here; the signing run computes it
    from the protected base ledger with the migration lane's rules.
    """
    _require_enabled()
    removed = sorted(
        {scope.replaced}
        | ({scope.replaced_companion} if scope.replaced_companion else set())
    )
    companion = scope.replaced_companion
    record = {
        "added": [
            {
                "citation": pins[path]["citation"],
                "companion_path": split._companion(path),
                "companion_sha256": digests[split._companion(path)],
                "path": path,
                "sha256": digests[path],
                "source_sha256": pins[path]["source_sha256"],
            }
            for path in scope.added
        ],
        "authorizes_signing": False,
        "base_commit": base_commit,
        "candidate_commit": candidate_commit,
        "changed_paths": sorted({*removed, *(path for path, _ in scope.dependents)}),
        "citation": citation,
        "dependents": [
            {
                "base_sha256": base_digests[path],
                "head_sha256": digests[path],
                "kind": kind,
                "path": path,
            }
            for path, kind in scope.dependents
        ],
        "ignored_at_position": [dict(item) for item in ignored_at_position],
        "index_changed": scope.index_changed,
        "move_map": move_map.record(),
        "move_map_sha256": move_map.sha256(),
        "owners": [dict(item) for item in owners],
        "pr": pr,
        "removed": removed,
        "replaced": {
            "companion_path": companion,
            "companion_sha256": base_digests[companion] if companion else None,
            "path": scope.replaced,
            "sha256": base_digests[scope.replaced],
        },
        "repository": repository,
        "schema": RECORD_SCHEMA,
        "waiver_transition": None,
    }
    problems = _record_issues(record)
    if problems:
        raise SplitContentError(problems)
    return record


def _malformed_record(function):
    """A record or change set of a shape that the checks did not expect is
    one typed issue, not a crash of the caller."""

    @functools.wraps(function)
    def guarded(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except SplitContentError:
            raise
        except _ARGUMENT_ERRORS:
            _require_enabled()
            return [
                _split_content_issue(
                    CHECK_SPLIT_RECORD, "split admission record is malformed"
                )
            ]

    return guarded


@_malformed_record
def record_issues(record: object) -> list[ValidationIssue]:
    """Shape and self-consistency of an admission record v4.

    The record alone does not prove its move map complete (the rules of the
    replaced module are not in it) or its digests true: ``verify_split_candidate``
    derives both from the bytes, and the signing run derives them again.
    """
    _require_enabled()
    return _record_issues(record)


def _record_issues(record: object) -> list[ValidationIssue]:
    from .replacement_check import _is_canonical

    def bad(message: str) -> list[ValidationIssue]:
        return [_split_content_issue(CHECK_SPLIT_RECORD, message)]

    if not isinstance(record, dict) or set(record) != _RECORD_KEYS:
        return bad("split admission record has unexpected or missing fields")
    if record["schema"] != RECORD_SCHEMA or record["authorizes_signing"] is not False:
        return bad("split admission record has another schema or claims authority")
    if (
        type(record["pr"]) is not int
        or record["pr"] < 1
        or not all(
            isinstance(record[key], str) and _SHA1.fullmatch(record[key]) is not None
            for key in ("base_commit", "candidate_commit")
        )
        or not isinstance(record["repository"], str)
        or not isinstance(record["citation"], str)
        or _CITATION.fullmatch(record["citation"]) is None
        or any(part in {".", ".."} for part in record["citation"].split("/"))
    ):
        return bad("split admission record does not identify its candidate")
    owners, ignored = record["owners"], record["ignored_at_position"]
    if (
        not isinstance(owners, list)
        or not isinstance(ignored, list)
        or not all(
            isinstance(item, dict)
            and set(item) == _OWNER_KEYS
            and item["coverage"] == "exact"
            and item["signature_verified"] is False
            and isinstance(item["path"], str)
            for item in owners
        )
        or not all(
            isinstance(item, dict)
            and set(item) == _IGNORED_KEYS
            and item["coverage"] == "unrelated"
            and isinstance(item["path"], str)
            for item in ignored
        )
    ):
        return bad(
            "split admission record has an owner that does not cover exactly "
            "the replaced module, or claims a verified signature"
        )
    if record["waiver_transition"] is not None:
        return bad(
            "split admission record carries a waiver transition; the signing "
            "run computes it from the protected base ledger"
        )
    replaced = record["replaced"]
    if (
        not isinstance(replaced, dict)
        or set(replaced) != _REPLACED_KEYS
        or not isinstance(replaced["path"], str)
        or not _is_canonical(replaced["path"])
        or not replaced["path"].endswith(".yaml")
        or not isinstance(replaced["sha256"], str)
        or _HEX64.fullmatch(replaced["sha256"]) is None
    ):
        return bad("split admission record does not name the replaced module")
    path = replaced["path"]
    companion = replaced["companion_path"]
    if companion is not None and not isinstance(companion, str):
        return bad("split admission record does not bind the replaced companion")
    if companion is None:
        expected_removed = [path]
        companion_ok = replaced["companion_sha256"] is None
    else:
        expected_removed = sorted([path, companion])
        companion_ok = (
            companion == split._companion(path)
            and isinstance(replaced["companion_sha256"], str)
            and _HEX64.fullmatch(replaced["companion_sha256"]) is not None
        )
    if not companion_ok:
        return bad("split admission record does not bind the replaced companion")
    if record["removed"] != expected_removed:
        return bad(
            "split admission record does not name exactly the deletions of the "
            "replaced module and its companion"
        )
    added = record["added"]
    prefix = split.child_prefix(path)
    if (
        not isinstance(added, list)
        or not 1 <= len(added) <= split.MAX_SPLIT_UNITS
        or not all(
            isinstance(item, dict)
            and set(item) == _ADDED_KEYS
            and all(isinstance(value, str) for value in item.values())
            for item in added
        )
    ):
        return bad("split admission record does not list its new modules")
    paths = [item["path"] for item in added]
    issues: list[ValidationIssue] = []
    if paths != sorted(set(paths)):
        return bad("split admission record lists its new modules out of order")
    for item in added:
        if (
            not item["path"].startswith(prefix)
            or not _is_canonical(item["path"])
            or not item["path"].endswith(".yaml")
            or item["path"].endswith(".test.yaml")
            or item["companion_path"] != split._companion(item["path"])
        ):
            issues.append(
                _split_content_issue(
                    CHECK_SPLIT_RECORD,
                    f"new module {item['path']} is not under {prefix}",
                    module=item["path"],
                )
            )
        elif item["citation"] != child_citation(record["citation"], path, item["path"]):
            issues.append(
                _split_content_issue(
                    CHECK_SPLIT_RECORD,
                    f"new module {item['path']} is bound to the citation "
                    f"{item['citation']!r}, which is not its paragraph of "
                    f"{record['citation']}",
                    module=item["path"],
                )
            )
        elif not all(
            _HEX64.fullmatch(item[key]) is not None
            for key in ("sha256", "companion_sha256", "source_sha256")
        ):
            issues.append(
                _split_content_issue(
                    CHECK_SPLIT_RECORD,
                    f"new module {item['path']} has a digest that is not 64 hex",
                    module=item["path"],
                )
            )
    move_map = record["move_map"]
    if (
        not isinstance(move_map, dict)
        or set(move_map) != {"inputs", "modules", "replaced", "rules", "schema"}
        or move_map["schema"] != MOVE_MAP_SCHEMA
        or move_map["replaced"] != path
        or move_map["modules"] != paths
        or not isinstance(move_map["rules"], dict)
        or not isinstance(move_map["inputs"], dict)
        or not all(
            isinstance(name, str)
            and _IDENTIFIER.fullmatch(name) is not None
            and isinstance(target, dict)
            and set(target) == {"module", "name"}
            and isinstance(target["module"], str)
            and isinstance(target["name"], str)
            and _IDENTIFIER.fullmatch(target["name"]) is not None
            for name, target in move_map["rules"].items()
        )
        or not all(
            isinstance(name, str)
            and _IDENTIFIER.fullmatch(name) is not None
            and isinstance(targets, list)
            and all(isinstance(item, str) for item in targets)
            for name, targets in move_map["inputs"].items()
        )
    ):
        return [*issues, *bad("split admission record has no move map of its split")]
    successors = [(item["module"], item["name"]) for item in move_map["rules"].values()]
    if len(set(successors)) != len(successors):
        issues.extend(bad("split admission record maps two rules to one successor"))
    for name, successor in sorted(move_map["rules"].items()):
        target = successor["module"]
        if target not in paths:
            issues.append(
                _split_content_issue(
                    CHECK_SPLIT_RECORD,
                    f"move map sends {name} to {target!r}, which is not a new "
                    f"module under {prefix}",
                    module=path,
                    rule=name,
                )
            )
    for name, targets in sorted(move_map["inputs"].items()):
        if any(item not in paths for item in targets):
            issues.append(
                _split_content_issue(
                    CHECK_SPLIT_RECORD,
                    f"move map sends input {name} outside the new modules under "
                    f"{prefix}",
                    module=path,
                    rule=name,
                )
            )
    if record["move_map_sha256"] != move_map_sha256(move_map):
        issues.extend(bad("split admission record has another move map digest"))
    dependents = record["dependents"]
    if (
        not isinstance(dependents, list)
        or len(dependents) > MAX_DEPENDENTS
        or not all(
            isinstance(item, dict)
            and set(item) == _DEPENDENT_KEYS
            and all(isinstance(value, str) for value in item.values())
            and _is_canonical(item["path"])
            and item["kind"]
            in {
                split.DEPENDENT_MODULE,
                split.DEPENDENT_COMPANION,
                split.DEPENDENT_PROGRAM,
            }
            and _HEX64.fullmatch(item["base_sha256"]) is not None
            and _HEX64.fullmatch(item["head_sha256"]) is not None
            and item["base_sha256"] != item["head_sha256"]
            for item in dependents
        )
    ):
        return [*issues, *bad("split admission record does not list its dependents")]
    named = [item["path"] for item in dependents]
    from .reviewed_replacement_receipt import is_jurisdiction

    country = path.split("/", 1)[0].split("-", 1)[0]
    taken = {*paths, *(item["companion_path"] for item in added), *expected_removed}
    if named != sorted(set(named)) or set(named) & taken:
        issues.extend(
            bad(
                "split admission record lists a dependent twice, or lists a path "
                "of the split as a dependent"
            )
        )
    for item in dependents:
        if (
            split._dependent_kind(item["path"], country, is_jurisdiction)
            != (item["kind"])
        ):
            issues.append(
                _split_content_issue(
                    CHECK_SPLIT_RECORD,
                    f"dependent {item['path']} is not a {item['kind']} that a "
                    "split may re-point",
                    module=item["path"],
                )
            )
    if record["changed_paths"] != sorted({*expected_removed, *named}):
        issues.extend(
            bad(
                "split admission record does not name every changed path of main "
                "for the waiver transition"
            )
        )
    if type(record["index_changed"]) is not bool:
        issues.extend(bad("split admission record has no index flag"))
    return issues


@_malformed_record
def record_change_set_issues(
    record: Mapping, files: Sequence[Mapping]
) -> list[ValidationIssue]:
    """The record against a change set: every changed path is named, by status."""
    _require_enabled()
    issues = _record_issues(record)
    if issues:
        return issues
    from .reviewed_pr_admission import INDEX_PATH

    expected: dict[str, str] = {path: "removed" for path in record["removed"]}
    for item in record["added"]:
        expected[item["path"]] = "added"
        expected[item["companion_path"]] = "added"
    for item in record["dependents"]:
        expected[item["path"]] = "modified"
    seen: dict[str, object] = {}
    for item in files if isinstance(files, (list, tuple)) else [None]:
        path = item.get("filename") if isinstance(item, Mapping) else None
        if not isinstance(path, str) or path in seen:
            return [
                _split_content_issue(
                    CHECK_SPLIT_RECORD, "change set lists an invalid or repeated file"
                )
            ]
        seen[path] = item.get("status")
    listed = INDEX_PATH in seen
    index = seen.pop(INDEX_PATH, None)
    if listed is not record["index_changed"] or (
        listed and (not isinstance(index, str) or index not in {"added", "modified"})
    ):
        issues.append(
            _split_content_issue(
                CHECK_SPLIT_RECORD,
                "split admission record and change set differ on the index",
                module=INDEX_PATH,
            )
        )
    for path in sorted(seen.keys() | expected.keys()):
        if seen.get(path) == expected.get(path):
            continue
        state = seen.get(path)
        issues.append(
            _split_content_issue(
                CHECK_SPLIT_RECORD,
                f"change set shows {path} as {state!s}, which the split "
                "admission record does not name"
                if path not in expected
                else f"split admission record names {path} as {expected[path]}; "
                f"the change set shows {state!s}",
                module=path,
            )
        )
    return issues


# --- Waivers of deleted files ---------------------------------------------------


def _waiver_set(raw: object, label: str):
    from .validation_waivers import (
        ValidationWaiverError,
        load_validation_waivers_bytes,
    )

    try:
        # A retire removes authority, so an expired record does not stop it,
        # and the paths are those of two trees: neither is required here.
        return load_validation_waivers_bytes(
            raw, source=label, allow_expired=True, require_paths=False
        )
    except ValidationWaiverError as exc:
        raise SplitContentError(
            [_split_content_issue(CHECK_SPLIT_WAIVER, f"{label}: {exc}")]
        ) from exc


def _require_valid_record(record: object) -> None:
    issues = _record_issues(record)
    if issues:
        raise SplitContentError(issues)


@_typed_arguments
def deleted_file_waiver_operations(
    record: Mapping, base_ledger_raw: bytes
) -> list[dict]:
    """The ``retire`` operation for each deleted file that the ledger waives.

    For the signing run. A split deletes the replaced module, so an entry of
    the waiver ledger for it must go in the same landing. The operation has
    the shape of a waiver transition operation of the migration lane
    (``retire``: the base fingerprint is the protected base's active record,
    no post fingerprint, no outcomes), and that lane's rule applies
    unchanged: the entry has an active record and no pending record. Only
    ``retire`` is built here: it removes a waiver and can never add or widen
    one. An entry with a pending record refuses; the owner withdraws it on
    the protected base first.
    """
    _require_enabled()
    _require_valid_record(record)
    base = _waiver_set(base_ledger_raw, "protected base ledger")
    operations: list[dict] = []
    issues: list[ValidationIssue] = []
    for path in record["removed"]:
        entry = base.entries.get(path)
        if entry is None:
            continue
        if entry.active is None or entry.pending is not None:
            issues.append(
                _split_content_issue(
                    CHECK_SPLIT_WAIVER,
                    f"{path} is deleted by the split and its waiver entry has "
                    + (
                        "no active record"
                        if entry.active is None
                        else "a pending record"
                    )
                    + "; retire removes only an entry with an active record and "
                    "no pending record",
                    module=path,
                )
            )
            continue
        operations.append(
            {
                "base_fingerprint": entry.active.fingerprint,
                "base_outcome": None,
                "operation": "retire",
                "path": path,
                "post_fingerprint": None,
                "post_outcome": None,
                "removed_findings": [],
            }
        )
    if issues:
        raise SplitContentError(issues)
    return operations


@_typed_arguments
def waiver_postimage_issues(
    record: Mapping, base_ledger_raw: bytes, post_ledger_raw: bytes
) -> list[ValidationIssue]:
    """The ledger after the landing against the split, as issues.

    The ledger must be the protected base ledger without the entries of the
    deleted files, and nothing else. Refuses an entry that stays for a
    deleted file, an entry for a new module (the ledger itself refuses a
    companion path), an entry that the protected base does not have, an
    entry of a file that stays and that differs from the protected base
    (fingerprint, owner, issue, expiry, pending record) or is gone, and a
    record of a deleted file that ``retire`` cannot remove. A re-pointed
    importer whose waived outcome changes therefore refuses: that needs the
    migration lane's ``reduce`` proof, which a split does not carry.

    When ``deleted_file_waiver_operations`` returns no operation the ledger
    does not change and no transition is built (the migration lane refuses
    an empty operation list, and a ledger with no entry left).
    """
    _require_enabled()
    _require_valid_record(record)
    try:
        deleted_file_waiver_operations(record, base_ledger_raw)
    except SplitContentError as exc:
        if any(issue.check != CHECK_SPLIT_WAIVER.id for issue in exc.issues):
            raise
        return list(exc.issues)
    base = _waiver_set(base_ledger_raw, "protected base ledger")
    try:
        post = _waiver_set(post_ledger_raw, "ledger after the landing")
    except SplitContentError as exc:
        return list(exc.issues)
    added = {item["path"] for item in record["added"]}
    issues: list[ValidationIssue] = []
    for path in sorted(post.entries):
        if path in record["removed"]:
            reason = "is deleted by the split and its waiver entry stays"
        elif path in added:
            reason = (
                "is a new module of the split and has a waiver entry; a new "
                "module must pass"
            )
        elif path not in base.entries:
            reason = (
                "has a waiver entry that the protected base does not have; a "
                "split adds no waiver"
            )
        elif post.entries[path] != base.entries[path]:
            reason = (
                "stays and its waiver entry differs from the protected base; "
                "a split changes no waiver that stays"
            )
        else:
            continue
        issues.append(
            _split_content_issue(CHECK_SPLIT_WAIVER, f"{path} {reason}", module=path)
        )
    for path in sorted(set(base.entries) - set(post.entries) - set(record["removed"])):
        issues.append(
            _split_content_issue(
                CHECK_SPLIT_WAIVER,
                f"{path} stays and its waiver entry is gone; a split retires "
                "only the waiver of a file that it deletes",
                module=path,
            )
        )
    return issues


# --- Live admission -----------------------------------------------------------


def verify_split_candidate(
    selector, *, fetch: Callable[[str], object] | None = None
) -> dict:
    """Read live GitHub state and admit the content of one split, or refuse.

    The pull request identity, base, ancestry and branch tip are read as
    ``verify_replacement_candidate`` reads them; then the scope
    (``split_scope``), every blob of the split bound to its Git id, the source
    pins, the move map, the derived re-point of each dependent, and the owner
    census of the replaced module (each owner must cover exactly the replaced
    pair). Reviews, validation, the complete-tree reference scan, the
    signature and the waiver transition are NOT done here.
    """
    admission = _lane()
    if fetch is None:
        fetch = admission.github_json
    try:
        return _verify(admission, selector, fetch)
    except admission.AdmissionError as exc:
        raise SplitContentError(
            [_split_content_issue(CHECK_SPLIT_ADMISSION, str(exc))]
        ) from exc
    except split.SplitScopeError as exc:
        raise SplitContentError(exc.issues) from exc


def _verify(admission, selector, fetch: Callable[[str], object]) -> dict:
    import urllib.parse

    if not isinstance(selector, admission.ReplacementSelector):
        raise admission.AdmissionError("split selector is malformed")
    refuse = admission.AdmissionError
    thing = admission._object
    root = "/repos/" + selector.repository
    pr_path = f"{root}/pulls/{selector.pr}"
    before = thing(fetch(pr_path), "PR")
    base, author_id = admission._pr_identity(before, selector)
    main = thing(fetch(root + "/git/ref/heads/main"), "main ref")
    if thing(main.get("object"), "main object").get("sha") != base:
        raise refuse("PR base is not the current main head")
    comparison = thing(
        fetch(f"{root}/compare/{base}...{selector.head}"), "candidate ancestry"
    )
    if (
        comparison.get("status") != "ahead"
        or thing(comparison.get("merge_base_commit"), "merge base").get("sha") != base
    ):
        raise refuse("candidate must descend from the current main head")
    branch = urllib.parse.quote(selector.branch, safe="")
    tip = thing(fetch(root + "/git/ref/heads/" + branch), "candidate ref")
    if thing(tip.get("object"), "candidate object").get("sha") != selector.head:
        raise refuse("candidate branch moved")
    files = admission._pages(fetch, pr_path + "/files")
    if before.get("changed_files") != len(files):
        raise refuse("candidate PR file count differs from its file list")
    base_tree = thing(fetch(f"{root}/git/trees/{base}?recursive=1"), "base tree")
    head_tree = thing(
        fetch(f"{root}/git/trees/{selector.head}?recursive=1"), "candidate tree"
    )
    scope = split.split_scope(selector, files, base_tree, head_tree, comparison)
    if len(scope.dependents) > MAX_DEPENDENTS:
        raise refuse(
            f"split has {len(scope.dependents)} dependents; one split admits at "
            f"most {MAX_DEPENDENTS}"
        )
    base_entries = admission._leaf_entries(base_tree)
    head_entries = admission._leaf_entries(head_tree)

    def read(path: str, ref: str, entries: Mapping) -> bytes:
        return admission._read_blob(
            fetch, root, path, ref, entries[path], max_bytes=admission.MAX_MODULE_BYTES
        )

    primary = scope.replaced
    base_files = {primary: read(primary, base, base_entries)}
    if scope.replaced_companion is not None:
        base_files[scope.replaced_companion] = read(
            scope.replaced_companion, base, base_entries
        )
    head_files: dict[str, bytes] = {}
    for path in scope.added:
        for item in (path, split._companion(path)):
            head_files[item] = read(item, selector.head, head_entries)
    for path, _kind in scope.dependents:
        base_files[path] = read(path, base, base_entries)
        head_files[path] = read(path, selector.head, head_entries)

    new = {path: head_files[path] for path in scope.added}
    issues: list[ValidationIssue] = []
    pins: dict = {}
    move_map = None
    try:
        pins = source_pins(primary, selector.citation, base_files[primary], new)
    except SplitContentError as exc:
        issues.extend(exc.issues)
    try:
        move_map = derive_move_map(primary, base_files[primary], new)
    except SplitContentError as exc:
        issues.extend(exc.issues)
    if move_map is not None:
        issues.extend(
            dependent_issues(move_map, scope.dependents, base_files, head_files)
        )
        # The dependents are judged above; a new module or companion must
        # not name the module it replaces.
        issues.extend(
            leftover_reference_issues(
                {
                    item: head_files[item]
                    for path in scope.added
                    for item in (path, split._companion(path))
                },
                primary,
            )
        )
    if issues or move_map is None:
        raise SplitContentError(issues)

    expected = {path: _sha256(raw) for path, raw in base_files.items()}
    expected_pair = {
        path: expected[path]
        for path in (primary, scope.replaced_companion)
        if path is not None
    }
    owners = []
    ignored = []
    for owner in admission.predecessor_census(
        fetch, selector.repository, base, primary, base_tree=base_tree
    ):
        collision = admission._case_collision_issue((owner["path"],), head_tree)
        if collision is not None:
            raise refuse(collision)
        coverage, others = admission.owner_coverage(
            owner["raw"], layout=owner["layout"], primary=primary
        )
        if coverage == admission.COVERAGE_UNRELATED:
            ignored.append(
                {key: owner[key] for key in admission._IGNORED_KEYS - {"coverage"}}
                | {"coverage": coverage}
            )
            continue
        if coverage != admission.COVERAGE_EXACT:
            raise refuse(
                f"owner manifest {owner['path']} does not cover exactly the "
                f"replaced module ({coverage}"
                + (f": {', '.join(others)}" if others else "")
                + "); a split cannot retire it whole"
            )
        evidence = admission.owner_evidence(
            owner["raw"],
            expected_files=expected_pair,
            primary=primary,
            citation=selector.citation,
            layout=owner["layout"],
        )
        owners.append(
            {
                "path": owner["path"],
                "layout": owner["layout"],
                "blob_sha": owner["blob_sha"],
                "sha256": owner["sha256"],
                "size": owner["size"],
                "evidence": evidence["label"],
                "reasons": evidence["reasons"],
                "signature_verified": False,
                "binds_current_bytes": evidence["binds_current_bytes"],
                "coverage": coverage,
            }
        )

    after = thing(fetch(pr_path), "PR recheck")
    if admission._pr_identity(after, selector) != (base, author_id):
        raise refuse("candidate PR moved during admission")
    record = split_admission_record(
        repository=selector.repository,
        pr=selector.pr,
        base_commit=base,
        candidate_commit=selector.head,
        citation=selector.citation,
        scope=scope,
        move_map=move_map,
        pins=pins,
        digests={path: _sha256(raw) for path, raw in head_files.items()},
        base_digests=expected,
        owners=owners,
        ignored_at_position=ignored,
    )
    # Defensive: the record is built from this change set.
    problems = record_change_set_issues(record, files)
    if problems:
        raise SplitContentError(problems)
    return record
