"""Reviewed readings of one physical clause of the scanned text."""

import ast
import bisect
import re
from dataclasses import replace

from .entry_evidence import occurrences, quotes

_STATES_NONE = (
    "Do the law's words state no calculation in each part where the entry says so?"
)
_NO_CALCULATION = "Does the file claim no calculation for these words?"
_POINTS_TO = "Do the law's words point to each provision that the entry names?"
_CALCULATION = "Does the rule for these words perform each listed operation in the order the law gives?"
_SEPARATE = "Does each part belong to a different rule?"
_SET_ASIDE = "Is each number, sign and word that the entry sets aside no part of the calculation?"
_NO_VALUE = ("label", "reference", "name")
_VALUE = ("condition", "period", "precision")
_KINDS = ("add", "subtract", "multiply", "divide", "by_review")
_FIELDS = {"not_operands": {"because"}, "not_operations": set(), "operations": {"kind"}}
_PATH = re.compile(r"[\w-]+(?:/[\w-]+(?:[.:][\w-]+)*)+")
_DIGITS = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+")


def questions(row):
    """The fixed questions. Each operation left to review also needs its own question."""
    states = {part["states"] for part in row["parts"]}
    result = []
    if "no_computation" in states:
        result += [_STATES_NONE, _NO_CALCULATION]
    if any(part["points_to"] for part in row["parts"]):
        result.append(_POINTS_TO)
    if "a_computation" in states:
        result.append(_CALCULATION)
    if any(part["not_operands"] or part["not_operations"] for part in row["parts"]):
        result.append(_SET_ASIDE)
    if len(row["parts"]) > 1:
        result.append(_SEPARATE)
    return result


def _number(printed):
    from . import source_completeness as sc

    if _DIGITS.fullmatch(printed):
        return float(printed.replace(",", ""))
    if not re.fullmatch(r"[A-Za-z]+(?:[-\s][A-Za-z]+)*", printed):
        return None
    value = sc._english_ordinal_value(re.split(r"[-\s]", printed.lower()))
    return value if value is not None else sc._english_cardinal_value(printed)


def _whole_number(text, start, end):
    printed = text[start:end]
    if _number(printed) is None:
        return False
    if printed[0].isalpha():
        if (start and text[start - 1].isalnum()) or text[end : end + 1].isalnum():
            return False
        left = re.search(r"[A-Za-z]+[-\s]+$", text[:start])
        right = re.match(r"[-\s]+[A-Za-z]+", text[end:])
        return not (
            (left and _number(left[0] + printed) is not None)
            or (right and _number(printed + right[0]) is not None)
        )
    return not (
        re.search(r"\d[.,]?$", text[:start]) or re.match(r"[.,]?\d", text[end:])
    )


def _states_a_value(text, start, end, listed):
    """Whether money, a percent sign, a unit or another number belongs to this one.

    A number that stands alone on its line is a label, whatever the next line says.
    """
    from . import reviewed_readings as rr

    line = text.rfind("\n", 0, start) + 1
    stop = text.find("\n", end)
    if stop >= 0 and text[line:stop].strip() == text[start:end]:
        text = text[:stop]
    return not rr._unmarked(text, start, end, listed)


def _one_operation(printed, kind):
    """Whether these words or signs print no second operation beside this one."""
    from . import source_completeness as sc

    return sc._formula_operation_kinds(printed) <= {kind} and (
        sum(1 for _ in sc._UNREAD_OPERATION.finditer(printed)) < 2
    )


def _parts(row):
    parts = row["parts"]
    for i, part in enumerate(parts):
        end = parts[i + 1]["at"] if i + 1 < len(parts) else len(row["text"])
        yield part, part["at"], end


def valid(row):
    """Check the entry's coordinates. The unit supplies the outer clause boundaries."""
    from . import source_completeness as sc
    from .reviewed_alternative_lists import text_sha256

    text, parts, cite = row["text"], row["parts"], row["citation_path"]
    if not (
        isinstance(cite, str)
        and isinstance(parts, list)
        and parts
        and all(
            isinstance(p, dict)
            and p.keys() == {"at", "states", "points_to", *_FIELDS}
            and type(p["at"]) is int
            and p["states"] in ("a_computation", "no_computation")
            for p in parts
        )
        and parts[0]["at"] == 0
        and text == text.strip()
        and isinstance(row["reviewer_must_verify"], list)
        and all(isinstance(q, str) for q in row["reviewer_must_verify"])
    ):
        return False
    # A line can itself show several clauses. Only the scanned unit can prove
    # that the words start and end on the right boundaries in context.
    whole = row["source_text_sha256"] == text_sha256(text)
    if whole and row["physical_start"] != 0:
        return False
    # A fragment read alone can appear to have its own bare outline.
    if whole or not sc.bare_outline(text, corpus_citation_path=cite):
        branches = (
            sc.recognize_source_structure(text, corpus_citation_path=cite)
            if whole
            else ()
        )
        if not any(
            a == 0 and b == len(text)
            for a, b, _ in sc._source_clause_spans(
                text, branches=branches, corpus_citation_path=cite
            )
        ):
            return False
    for part, start, end in _parts(row):
        if not (0 <= start < end <= len(text) and text[start:end].strip()):
            return False
        if not all(isinstance(part[key], list) for key in (*_FIELDS, "points_to")):
            return False
    asked = set(row["reviewer_must_verify"]) - set(questions(row))
    occupied = set()
    numbers = {}
    for part, start, end in _parts(row):
        if part["states"] == "no_computation":
            if any(part[key] for key in _FIELDS) or sc._ROUNDING_LANGUAGE.search(
                text[start:end]
            ):
                return False
        elif not part["operations"] or part["points_to"]:
            return False
        for path in part["points_to"]:
            if not (isinstance(path, str) and _PATH.fullmatch(path)) or (
                path.casefold() + "/"
            ).startswith(cite.rstrip("/").casefold() + "/"):
                return False
        for key, extra in _FIELDS.items():
            for item in part[key]:
                if not isinstance(item, dict) or item.keys() != {"at", "print"} | extra:
                    return False
                at, printed = item["at"], item["print"]
                if (
                    type(at) is not int
                    or not isinstance(printed, str)
                    or not printed.strip()
                ):
                    return False
                stop = at + len(printed)
                if not (
                    start <= at < stop <= end
                    and text[at:stop] == printed
                    and occupied.isdisjoint(range(at, stop))
                ):
                    return False
                occupied.update(range(at, stop))
                if key == "not_operands":
                    if item["because"] not in _NO_VALUE + _VALUE or not _whole_number(
                        text, at, stop
                    ):
                        return False
                    numbers[at, stop] = item["because"]
                elif key == "not_operations":
                    if (
                        re.search(rf"\d|\b{sc._ENGLISH_NUMBER_WORD}\b", printed, re.I)
                        or _number(printed) is not None
                    ):
                        return False
                elif item["kind"] not in _KINDS:
                    return False
                elif item["kind"] == "by_review":
                    question = next(
                        (
                            q
                            for q in sorted(asked, key=lambda s: (len(s), s))
                            if re.search(rf"(?<!\w){re.escape(printed)}(?!\w)", q)
                            and q.rstrip().endswith("?")
                        ),
                        None,
                    )
                    if question is None:
                        return False
                    asked.remove(question)
                elif not _one_operation(printed, item["kind"]):
                    return False
    listed = {i for span in numbers for i in range(*span)}
    return not any(
        because in _NO_VALUE and _states_a_value(text, *span, listed)
        for span, because in numbers.items()
    )


_FOR_A_CALCULATION = re.compile(r"\b(?:formula|values)\b")
_NUMERIC_CALL = re.compile(
    r"abs|ceil|floor|round|len|days_between|calendar_years_to_months|"
    r"(?:sum|product|min|max|count)(?:_\w+)?"
)


def _calculates(rule):
    from . import source_completeness as sc

    return any(
        isinstance(node, ast.BinOp)
        or isinstance(node, (ast.UAdd, ast.USub))
        or (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and _NUMERIC_CALL.fullmatch(node.func.id)
        )
        for expression in (
            *sc._rule_parsed_expressions(rule),
            *sc._parsed_formula_expressions(str(rule.get("formula", ""))),
        )
        for node in ast.walk(expression)
    )


def _claims_part(row, text, rules):
    """A rule that also quotes another part can calculate a total over both."""
    from . import reviewed_readings as rr

    spans = [
        (row["physical_start"] + start, row["physical_start"] + end)
        for part, start, end in _parts(row)
        if part["states"] == "no_computation"
    ]
    if not spans:
        return False
    for rule in rules:
        if not _calculates(rule):
            continue
        held = quotes(rule)
        # A quote for the start day or a unit says nothing about what is calculated.
        excerpts = [q for q in held if _FOR_A_CALCULATION.search(q[0])] or held
        if not excerpts or any(
            not rr.related(cite, row["citation_path"]) for _, cite, _ in excerpts
        ):
            continue
        places = [rr.places(text, quote) for _, _, quote in excerpts]
        if all(places) and any(
            all(start <= a and b <= end for found in places for a, b in found)
            for start, end in spans
        ):
            return True
    return False


def has_split(cite, text):
    from . import reviewed_readings as rr

    return any(
        r["reading"] == "clause_reading" and len(r["parts"]) > 1
        for r in rr.applying(cite, text)
    )


def bound(cite, source, branches, rules=(), failures=None):
    """Only complete clauses on the exact page, at the place the author read."""
    from . import reviewed_readings as rr
    from . import source_completeness as sc

    text = source.strip()
    offset = len(source) - len(source.lstrip())
    candidates = {
        (a + offset, b + offset): row
        for row in rr.applying(cite, text)
        if row["reading"] == "clause_reading"
        for a, b in (rr.span(row),)
    }
    if not candidates:
        return {}
    result = {}
    for a, b, _ in sc._source_clause_spans(
        source, branches=branches, corpus_citation_path=cite
    ):
        row = candidates.get((a, b))
        if row is None:
            continue
        if _claims_part(row, text, rules):
            if failures is not None:
                failures.append((cite, row))
        else:
            result[a, b] = row
    return result


def explain(issues, row):
    from . import reviewed_readings as rr
    from . import source_completeness as sc

    start, end = rr.span(row)
    for i, issue in enumerate(issues):
        subject = getattr(issue, "subject", None)
        if getattr(subject, "span", None) == f"{start}:{end}" and issue.check in {
            sc.CHECK_FORMULA_BRANCH_WITHOUT_OUTPUT.id,
            sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id,
        }:
            issues[i] = sc.retype(
                issue,
                issue + " A rule calculates from a quote confined to words reviewed as"
                " stating no computation. Check the rule's calculation and the"
                " scope of its proof. The clause keeps its formula requirement.",
            )
            break


def apply(obligations, entries, positions):
    """Partition only a formula obligation the source check actually raised."""
    for branch in obligations:
        row = entries.get((branch.start, branch.end))
        if not row or branch.computation_chapeaux or branch.text != row["text"]:
            yield branch
            continue
        parts = tuple(_parts(row))
        cuts = (*(branch.start + start for _, start, _ in parts), branch.end)
        for part, start, end in parts:
            if part["states"] == "no_computation":
                if positions is not None:
                    positions.update(range(branch.start + start, branch.start + end))
                continue
            yield replace(
                branch,
                start=branch.start + start,
                end=branch.start + end,
                text=branch.text[start:end],
                clause_part=part,
                divided_clause=cuts if len(parts) > 1 else None,
                structural_numeric_spans=tuple(
                    (a - start, b - start)
                    for a, b in branch.structural_numeric_spans
                    if start <= a and b <= end
                ),
            )


def _formula_values(rules):
    """Numbers in formulas and values. A table key only selects a value."""
    from . import source_completeness as sc

    def numbers(value):
        if isinstance(value, dict):
            for item in value.values():
                yield from numbers(item)
        elif isinstance(value, list):
            for item in value:
                yield from numbers(item)
        elif value is not None:
            text = sc._WRITTEN_DATE.sub(" ", str(value))
            yield from map(float, sc._WRITTEN_NUMBER.findall(text))

    for rule in rules.values():
        for version in (rule, *(rule.get("versions") or ())):
            if isinstance(version, dict):
                for field in ("formula", "values", "default"):
                    yield from numbers(version.get(field))


def allowed_rules(part, uses, written, constants, rules):
    """Check value evidence across the file and non-values along each dependency chain."""
    from . import source_completeness as sc

    if part is None:
        return frozenset()
    required = set()
    forbidden = set()
    for item in part["not_operands"]:
        numbers = required if item["because"] in _VALUE else forbidden
        numbers.add(_number(item["print"]))
    if required and not required.issubset(_formula_values(rules)):
        return frozenset()
    names, using, reads = uses
    using = using.union(name for name, values in written.items() if forbidden & values)
    using = using.union(
        sc._named_scalar_base_name(name)
        for name, value in constants
        if abs(value) in forbidden
    )
    return sc._rules_apart_from(names, using, reads)


def shape_source(branch, source):
    """Keep the same masks when the shape reader looks up the formula's definitions."""
    if branch.clause_part is None or branch.end > len(source):
        return source
    return source[: branch.start] + branch.text + source[branch.end :]


def part_of(clause, at, formulas):
    """The part that holds this place if an entry divides the clause, or else the clause.

    Each part has its own roundings and conditions, like a clause that stands alone. The
    second result says where the parts begin and the clause ends.
    """
    start, end, text = clause
    for branch in formulas:
        cuts = branch.divided_clause
        if cuts and (cuts[0], cuts[-1]) == (start, end):
            a, b = _around(cuts, at)
            return (a, b, text[a - start : b - start]), cuts
    return clause, None


def _around(cuts, at):
    i = bisect.bisect_right(cuts, at)
    return cuts[i - 1], cuts[i]


def rules_of(branch, names, rules, cite, text):
    """The rules that can show what this branch of the source asks for.

    The part of a divided clause belongs to a rule of its own. So a rule that quotes this
    text, but no word of the part, shows nothing about it.
    """
    from . import reviewed_readings as rr

    if branch.divided_clause is None:
        return tuple(names)
    start, end = _around(branch.divided_clause, branch.start)

    def places(rule):
        return [
            place
            for _, source, quote in quotes(rule)
            if rr.related(source, cite)
            for place in occurrences(text, quote)
        ]

    return tuple(
        name
        for name in names
        if not (found := places(rules[name]))
        or any(a < end and start < b for a, b in found)
    )


def _spans(part, *fields):
    """Where the listed prints stand in the words of this part."""
    for field in fields:
        for item in part[field]:
            start = item["at"] - part["at"]
            yield start, start + len(item["print"])


def _all_listed(text, places):
    """Whether each operation word of these words stands in one of the places."""
    from . import source_completeness as sc

    places = tuple(places)
    return all(
        any(a <= match.start() and match.end() <= b for a, b in places)
        for match in sc._UNREAD_OPERATION.finditer(text)
    )


def _listed_kinds(part):
    return frozenset(op["kind"] for op in part["operations"]) - {"by_review"}


def listed(branch, readings):
    """The readings of a clause that don't come from its entry.

    A part of a divided clause is a cut that only the entry makes. So its rule also has
    to perform the operations that the entry lists, and the entry has to account for
    each operation word in the part.
    """
    from . import source_completeness as sc

    part = branch.clause_part
    if branch.divided_clause is None or part is None:
        yield from readings
        return
    if not _all_listed(branch.text, _spans(part, "operations", "not_operations")):
        return
    kinds = _listed_kinds(part)
    for read, asked in readings:
        shown = (
            sc._formula_operation_kinds(read.computation_text)
            if asked is None
            else asked
        )
        yield read, asked if kinds <= shown else kinds | shown


def reading(branch, rule_name, formula, environment):
    """Read the masked part only when the entry accounts for the operations in it."""
    from . import source_completeness as sc

    part = branch.clause_part
    if part is None or rule_name not in branch.clause_rules:
        return
    text = sc._mask_numeric_spans(
        branch.text, _spans(part, "not_operands", "not_operations")
    )
    if not _all_listed(text, _spans(part, "operations")):
        return
    kinds = _listed_kinds(part)
    detected = sc._formula_operation_kinds(text)
    detected.update(
        kind
        for kind, pattern in sc._MARKED_CLAUSE_OPERATIONS.items()
        if pattern.search(text)
    )
    if not detected <= kinds:
        return
    divisors = sc._numbers_divided_by(text)
    if divisors is None or not all(
        sc._formula_has_numeric_divisor(formula, environment, n) for n in divisors
    ):
        return
    yield replace(branch, text=text), kinds


def referrals(cite, text, branches, marked, rules):
    """Find a whole deferred provision by its source span, including a publisher label."""
    from . import reviewed_readings as rr
    from . import source_completeness as sc

    if not any(
        r["reading"] == "clause_reading" and any(p["points_to"] for p in r["parts"])
        for r in rr.on_path(cite)
    ):
        return {}
    structure = sc.recognize_source_structure(text, corpus_citation_path=cite)
    entries = bound(cite, text, structure, rules)
    if not entries:
        return {}
    formulas = sc._source_formula_branches(
        text,
        corpus_citation_path=cite,
        branches=structure,
        active_branches=structure,
        deferred_paths=set(),
        clause_entries={},
    )
    inherited = [(b.start, b.end) for b in formulas if b.computation_chapeaux]
    inherited.extend(
        (a, b) for branch in formulas for a, b, _ in branch.computation_chapeaux
    )
    scopes = [
        ((), 0, len(text)),
        *((b.path, b.start, b.end) for b in (*branches, *marked)),
    ]
    result = {}
    for path, start, end in scopes:
        raw = text[start:end]
        start += len(raw) - len(raw.lstrip())
        end -= len(raw) - len(raw.rstrip())
        row = entries.get((start, end))
        if (
            row
            and all(p["states"] == "no_computation" for p in row["parts"])
            and not any(a < end and start < b for a, b in inherited)
        ):
            result[path] = {target for p in row["parts"] for target in p["points_to"]}
    return result


def reasons(cite, path, targets):
    """The sentence for a deferral whose provision an entry reads, for the message."""
    if not targets:
        return ""
    current = cite + "".join(f"({label})" for label in path)
    sentences = " or ".join(
        f"`{current} cannot be encoded until {target} is encoded.`"
        for target in sorted(targets)
    )
    return (
        "\nA reviewed entry names what this branch points to. So the `reason` can also"
        f" read: {sentences} With it, `blocked_by` is optional and may list only outputs"
        " of that provision."
    )


def precise(reason, cite, path, targets, blockers):
    """Bind both ends of a reason that says which provision must be encoded first."""
    from . import source_completeness as sc

    current = re.escape(cite) + "".join(r"\(" + re.escape(p) + r"\)" for p in path)
    reason = " ".join(reason.split())
    for target in targets:
        if blockers is not None and (
            not blockers
            or any(
                item.partition("#")[0] != sc._rulespec_target_base(target)
                for item in blockers
            )
        ):
            continue
        dependency = re.escape(target)
        act, sep, section = target.partition("/section/")
        if sep and cite.startswith(act + sep):
            number, *parts = section.split("/")
            labels = "".join(re.escape(f"({part})") for part in parts)
            dependency += (
                rf"|section {re.escape(number)}{labels}(?:\([\w-]+\))* of this Act"
            )
        dependency = f"(?:{dependency})"
        if re.fullmatch(
            rf"(?:{current} cannot be (?:encoded|computed) until {dependency} is encoded|"
            rf"cannot (?:encode|compute) {current} until {dependency} is encoded|"
            rf"{current} requires {dependency} to be encoded first|"
            rf"{current} (?:is deferred|cannot be encoded) because {dependency} must be encoded first|"
            rf"{dependency} must be encoded before (?:encoding )?{current})\.?",
            reason,
            re.I,
        ):
            return True
    return False
