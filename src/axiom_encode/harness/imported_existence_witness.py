"""Prove "at least one" through an imported count, for reviewed source texts.

"Households with at least one member who ... $4,750 All other households $3,000"
states the limit 1. A module that imports the statute's own count,
``count_where(R, P) > 0``, answers it with ``if J: X else: Y`` and two cases that
differ only in the member list.

Which amount belongs to which household, and which statute rule answers the
condition, are readings of the text. Nothing here makes them: a registry entry
records them for one source unit and one exact text
(``docs/reviewed-existence-rows.md``). Without an entry for that text the
boundary stays missing. With one, all of these must hold:

* The text states the number 1 once, inside the recorded first row.
* The module has that one import, and no rule name stands twice in it. All its rules
  are parameters and derived rules, and so are the imported module's, beside its
  data relations. A ``sets`` relation in either would replace a formula after
  loading, and this check reads the written one.
* Every rule of the module that names ``J`` is ``if J: X else: Y`` in each of its
  versions. ``X`` and ``Y`` are parameters that hold the amounts of the first and
  the other row in each of theirs, on every day that the rule covers. One such
  rule covers the boundary. A rule that reads ``J`` only through another rule
  isn't judged here.
* ``J`` is the recorded rule, bound by an import proof of that formula. Its own
  formula is only a count above zero. That formula, and each rule that the count
  reads, is the same in all versions and covers the same days.
* Two cases of one period and one ``tables`` differ only in the rows of ``R``. One
  holds exactly one qualifying member, the other at least one member and none that
  qualifies. They assert ``X`` and ``Y`` as this module's own output, for every
  such rule.
"""

import ast
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from functools import lru_cache
from importlib.resources import files

from . import source_completeness as sc
from .count_where_witness import _count_comparisons, _output_value, _version_texts
from .imported_judgment_resolution import (
    _VERSION_FIELDS,
    PLAIN_RULE_FIELDS,
    evaluate_imported_judgment,
    scoped_imported_judgment_providers,
)

REGISTRY_PATH = "data/reviewed_existence_rows.jsonl"
_NAME = r"([A-Za-z_]\w*)"
_SELECTOR = re.compile(rf"if\s+{_NAME}\s*:\s*{_NAME}\s+else\s*:\s*{_NAME}")
_AMOUNT = re.compile(r"\d+(?:\.\d+)?")
_TARGET = re.compile(r"[a-z]{2}(?:-[a-z]+)*:[\w./-]+#[A-Za-z_]\w*")
_LAST_DAY = "9999-12-31"


def _fields(value, names, where):
    if not isinstance(value, Mapping) or set(value) != set(names):
        raise ValueError(f"{where} has missing or unknown fields")
    return value


def _line(value, where):
    if not isinstance(value, str) or not value.strip() or len(value.splitlines()) != 1:
        raise ValueError(f"{where} must be one nonblank line")
    return value


@dataclass(frozen=True)
class Row:
    """A printed row at an exact character offset, and its amount."""

    start: int
    text: str
    amount: str

    @classmethod
    def from_mapping(cls, value, where):
        _fields(value, cls.__dataclass_fields__, where)
        if type(value["start"]) is not int or value["start"] < 0:
            raise ValueError(f"{where}.start must be an integer >= 0")
        _line(value["text"], f"{where}.text")
        if not isinstance(value["amount"], str) or not _AMOUNT.fullmatch(
            value["amount"]
        ):
            raise ValueError(f"{where}.amount must be a plain decimal string")
        return cls(**value)

    @property
    def end(self):
        return self.start + len(self.text)


@dataclass(frozen=True)
class ReviewedExistenceRows:
    citation_path: str
    source_text_sha256: str
    first_row: Row
    other_row: Row
    imported_judgment: str
    reason: str
    not_examined: str
    reviewer: str
    reviewed_at: str

    @classmethod
    def from_mapping(cls, value):
        data = dict(_fields(value, cls.__dataclass_fields__, "entry"))
        for name in (
            "citation_path",
            "source_text_sha256",
            "imported_judgment",
            "reason",
            "not_examined",
            "reviewer",
            "reviewed_at",
        ):
            _line(data[name], name)
        if "pending" in data["reviewer"].lower():
            raise ValueError("reviewer must name who checked the entry")
        if not re.fullmatch(r"[0-9a-f]{64}", data["source_text_sha256"]):
            raise ValueError("source_text_sha256 must be a lowercase sha256")
        if not _TARGET.fullmatch(data["imported_judgment"]):
            raise ValueError("imported_judgment must be <jurisdiction>:<module>#<rule>")
        if date.fromisoformat(data["reviewed_at"]).isoformat() != data["reviewed_at"]:
            raise ValueError("reviewed_at must have the form YYYY-MM-DD")
        for name in ("first_row", "other_row"):
            data[name] = Row.from_mapping(data[name], name)
        first, other = data["first_row"], data["other_row"]
        if first.start < other.end and other.start < first.end:
            raise ValueError("the two rows overlap")
        return cls(**data)

    def matches(self, citation, text):
        return (
            citation == self.citation_path
            and hashlib.sha256(text.encode()).hexdigest() == self.source_text_sha256
            and all(
                text[row.start : row.end] == row.text
                for row in (self.first_row, self.other_row)
            )
        )


def _without_duplicate_keys(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("a registry line repeats a JSON key")
    return dict(pairs)


def parse_entries(raw):
    """Parse registry text. A malformed or duplicate entry is an error."""

    entries = tuple(
        ReviewedExistenceRows.from_mapping(
            json.loads(line, object_pairs_hook=_without_duplicate_keys)
        )
        for line in raw.splitlines()
        if line
    )
    keys = {(entry.citation_path, entry.source_text_sha256) for entry in entries}
    if len(keys) != len(entries):
        raise ValueError("two entries for one text")
    return entries


@lru_cache(maxsize=1)
def load_entries():
    path = files("axiom_encode.harness").joinpath(REGISTRY_PATH)
    try:
        entries = parse_entries(path.read_text(encoding="utf-8"))
        if not entries:
            raise ValueError("it holds no entry")
        return entries
    except (OSError, ValueError) as exc:
        # A ValueError would read as a fault of the module under analysis.
        raise RuntimeError(f"{REGISTRY_PATH} can't be read: {exc}") from exc


def _entry(value, citation, text, extract):
    """The entry for this exact text when the boundary is its only 1, or None."""

    if value != 1 or not citation:
        return None
    entry = next((e for e in load_entries() if e.matches(citation, text)), None)
    if entry is None:
        return None
    ones = [n.start for n in extract(text) if n.value == 1]
    if len(ones) != 1 or not entry.first_row.start <= ones[0] < entry.first_row.end:
        return None
    return entry


def _as_written(payload, provider):
    """Whether the engine runs the formulas that the two modules print."""

    rules, imports = payload.get("rules"), payload.get("imports")
    if not isinstance(rules, list) or not isinstance(imports, list):
        return False
    if len(imports) != 1 or not all(
        isinstance(rule, Mapping)
        and rule.get("kind") in ("parameter", "derived")
        and "source_relation" not in rule
        for rule in (*rules, *provider.rules.values())
    ):
        return False
    names = [str(rule.get("name")).strip() for rule in rules]
    return len(set(names)) == len(names)


def _plain(rule):
    """Whether the rule has only fields that this check reads or that say nothing."""

    return set(rule) <= PLAIN_RULE_FIELDS and all(
        set(version) <= _VERSION_FIELDS for version in rule["versions"]
    )


def _steady(rule):
    """The formula of a plain rule that is the same in every version, or None."""

    texts = _version_texts(rule)
    return texts[0] if texts and len(set(texts)) == 1 and _plain(rule) else None


def _days(rule):
    """The (first, last) days of each version, by its own dates.

    The engine takes the latest start among the versions that hold on a day, so an
    open version applies again once a later one has ended.
    """

    intervals = sc._effective_formula_version_intervals(rule)
    if not intervals or not all(start for _, _, start, _ in intervals):
        return []
    return sorted(
        (
            str(version["effective_from"]).strip(),
            str(version.get("effective_to") or _LAST_DAY).strip(),
        )
        for version in rule["versions"]
    )


def _covers(rule, reader):
    """Whether the rule has a version on every day on which its reader has one."""

    held, needed = _days(rule), _days(reader)
    for day, last in needed:
        for start, end in held:
            if start <= day <= end:
                if last <= end:
                    break
                day = sc._shift_iso_date(end, 1)
        else:
            return False
    return bool(needed)


def _count(provider, case, reader):
    expressions, counts = {}, {}
    held = evaluate_imported_judgment(provider, case, expressions, counts)
    if held is None:
        return None
    read = [provider.rules[name] for name in expressions]
    if not all(_steady(rule) and _covers(rule, reader) for rule in read):
        return None
    expression = expressions.pop(provider.export_name)
    if not isinstance(expression, ast.Compare):
        return None
    comparisons = _count_comparisons(expression)
    if len(comparisons) != 1:
        return None
    call, op, limit, left = comparisons[0]
    if call is not (expression.left if left else expression.comparators[0]):
        return None
    if not isinstance(limit, ast.Constant) or type(limit.value) is not int:
        return None
    if (type(op), limit.value) not in (
        {(ast.Gt, 0), (ast.GtE, 1)} if left else {(ast.Lt, 0), (ast.LtE, 1)}
    ):
        return None
    # Also exclude a one supplied by a helper to a predicate comparison.
    if any(
        isinstance(node, ast.Constant) and node.value == 1
        for body in expressions.values()
        for node in ast.walk(body)
    ):
        return None
    key = f"{next(iter(provider.module_keys))}#relation.{call.args[0].id}"
    if not case["input"].get(key):
        return None
    return key, counts[call]


def _holds(rule, amount):
    """Whether a parameter has this amount in every version."""

    texts = _version_texts(rule) if isinstance(rule, Mapping) else None
    return (
        bool(texts)
        and rule.get("kind") == "parameter"
        and _plain(rule)
        and all(
            _AMOUNT.fullmatch(text) and Decimal(text) == Decimal(amount)
            for text in texts
        )
    )


def _names(rule, name):
    """Whether any text of the rule outside its metadata names ``name``."""

    pending, word = [{**rule, "metadata": None}], re.compile(rf"\b{name}\b")
    while pending:
        item = pending.pop()
        if isinstance(item, Mapping):
            pending += item.values()
        elif isinstance(item, (list, tuple)):
            pending += item
        elif isinstance(item, str) and word.search(item):
            return True
    return False


def _formula_imports(rule, judgment):
    """Identities that an import proof of one of the rule's formulas gives ``judgment``."""

    metadata = rule.get("metadata")
    proof = metadata.get("proof") if isinstance(metadata, Mapping) else None
    atoms = proof.get("atoms") if isinstance(proof, Mapping) else None
    versions = range(len(rule["versions"]))
    kept = [
        atom
        for atom in (atoms if isinstance(atoms, list) else ())
        if isinstance(atom, Mapping)
        and atom.get("kind") == "import"
        and sc._formula_proof_version_index(atom.get("path")) in versions
    ]
    imports = sc._rule_external_imports({"proof": {"atoms": kept}})
    return imports.get(judgment, set())


def _proven(name, names, entry, provider, rules, cases, local_module):
    """Whether two cases of the rule prove both rows."""

    rule, judgment = rules[name], provider.export_name
    parameters = [rules.get(n) for n in names]
    amounts = (entry.first_row.amount, entry.other_row.amount)
    if not all(map(_holds, parameters, amounts)):
        return False
    if not all(_covers(parameter, rule) for parameter in parameters):
        return False
    expected = [Decimal(amount) for amount in reversed(amounts)]
    seen = {}
    for case in cases.get(name, ()):
        if (
            not sc._is_iso_calendar_date(sc._normalized_case_period(case))
            or sc._rule_formula_text_for_case(rule, case) is None
            or not sc._case_outputs_belong_to_local_module(
                case, {name: rule}, local_module
            )
        ):
            continue
        result = _count(provider, case, rule)
        if result is None or result[1] not in (0, 1):
            continue
        key, count = result
        rest = {k: v for k, v in case["input"].items() if k != key}
        if any(judgment in sc._input_key_names(k) for k in rest):
            continue
        found, actual = _output_value(case, name)
        if not found or sc._rulespec_runtime_decimal(actual) != expected[count]:
            continue
        # Python equality alone equates a Boolean input with 0 or 1.
        context = (
            repr(case["period"]),
            repr(case.get("tables")),
            key,
            frozenset((k, repr(v)) for k, v in rest.items()),
        )
        if seen.setdefault(context, count) != count:
            return True
    return False


def witnesses(
    value,
    *,
    text,
    covering,
    rules,
    payload,
    local_module,
    inputs,
    cases,
    extract,
    citation,
):
    entry = _entry(value, citation, text, extract)
    if entry is None:
        return False
    module, _, judgment = entry.imported_judgment.partition("#")
    provider = scoped_imported_judgment_providers().get(judgment)
    if (
        provider is None
        or module not in provider.module_keys
        or judgment in rules
        or judgment in inputs
        or not _as_written(payload, provider)
    ):
        return False
    identities = {
        identity
        for rule in rules.values()
        for identity in sc._rule_external_imports(rule).get(judgment, ())
    }
    if len(identities) != 1:
        return False
    # A second rule could give the rows the other way round, so each must hold.
    readers = [name for name, rule in rules.items() if _names(rule, judgment)]
    for name in readers:
        rule = rules[name]
        match = _SELECTOR.fullmatch(_steady(rule) or "")
        if (
            not match
            or match[1] != judgment
            or rule.get("kind") != "derived"
            or _formula_imports(rule, judgment) != identities
            or not _proven(
                name, match.groups()[1:], entry, provider, rules, cases, local_module
            )
        ):
            return False
    return not set(readers).isdisjoint(covering)


def repair_hint(missing, *, text, extract, citation):
    """Say what the entry for this text asks for, when there is one."""

    for _, boundary in missing:
        entry = _entry(float(boundary.value), citation, text, extract)
        if entry is not None:
            judgment = entry.imported_judgment.partition("#")[2]
            return (
                f" For `{entry.first_row.text}`: import `{entry.imported_judgment}` by "
                f"name, write each rule that names it `if {judgment}: <parameter "
                f"{entry.first_row.amount}> else: <parameter {entry.other_row.amount}>`"
                " with parameters that cover its dates, prove the import on that "
                "formula with a `kind: import` atom, and add two cases of one period "
                "that differ only in the member list: one with exactly one qualifying "
                "member, one with members of whom none qualifies."
            )
    return ""
