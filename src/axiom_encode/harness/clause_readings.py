"""Reviewed readings of one physical clause of the scanned text."""

import ast
import re
from dataclasses import replace

from .entry_evidence import covers, quotes

_NO_CALCULATION = "Does the file claim no calculation for these words?"
_CALCULATION = "Does the rule for these words perform each listed operation in the order the law gives?"
_WHOLE = (
    "Is the printed hundred percent the whole of the thing it stands before, "
    "with nothing added, taken away or capped that the entry leaves out?"
)
_SEPARATE = "Does each part belong to a different rule?"
_NO_VALUE = ("label", "reference", "name")
_VALUE = ("condition", "period", "precision")
_KINDS = ("add", "subtract", "multiply", "divide", "by_review", "whole_share")
_HUNDRED = re.compile(
    r"(?<![\w.,])(?:100\s*%|(?:100|one\s+hundred)\s+per\s*cent)(?![\w%])",
    re.I,
)
_FIELDS = {"not_operands": {"because"}, "not_operations": set(), "operations": {"kind"}}
_PATH = re.compile(r"[\w-]+(?:/[\w-]+(?:[.:][\w-]+)*)+")
_DIGITS = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+")


def has_whole_share(part):
    return (
        bool(part)
        and isinstance(part["operations"], list)
        and any(
            isinstance(op, dict) and op.get("kind") == "whole_share"
            for op in part["operations"]
        )
    )


def questions(row):
    """The fixed questions. Each operation left to review also needs its own question."""
    states = {part["states"] for part in row["parts"]}
    result = []
    if "no_computation" in states:
        result.append(_NO_CALCULATION)
    if "a_computation" in states:
        result.append(_CALCULATION)
    if any(has_whole_share(part) for part in row["parts"]):
        result.append(_WHOLE)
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
    asked = set(row["reviewer_must_verify"]) - set(questions(row))
    occupied = set()
    for part, start, end in _parts(row):
        if not (0 <= start < end <= len(text) and text[start:end].strip()):
            return False
        if not all(isinstance(part[key], list) for key in (*_FIELDS, "points_to")):
            return False
        if part["states"] == "no_computation":
            if any(part[key] for key in _FIELDS):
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
                elif key == "not_operations":
                    if (
                        re.search(rf"\d|\b{sc._ENGLISH_NUMBER_WORD}\b", printed, re.I)
                        or _number(printed) is not None
                    ):
                        return False
                elif item["kind"] not in _KINDS:
                    return False
                elif item["kind"] == "whole_share":
                    match = _HUNDRED.match(text, at)
                    if not match or match.end() != stop:
                        return False
                    if printed[0].isalpha() and re.search(
                        rf"\b{sc._ENGLISH_NUMBER_WORD}[-\s]+$", text[:at], re.I
                    ):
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
    return True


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
        excerpts = quotes(rule)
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
        for part, start, end in _parts(row):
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


_BINARY = {ast.Add: "add", ast.Sub: "subtract", ast.Mult: "multiply", ast.Div: "divide"}
_CAP = re.compile(r"\bcapped\s+(?:at|by)\b", re.I)
_ADDITION = re.compile(r"\b(?:plus|add)\b", re.I)
_LESS = re.compile(r"\bless\b", re.I)


def _steps(node):
    """Operations in evaluation order, including calls that select an amount."""
    if isinstance(node, (ast.Name, ast.Constant)):
        return
    if isinstance(node, ast.BinOp):
        yield from _steps(node.left)
        yield from _steps(node.right)
        yield _BINARY.get(type(node.op)), node
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("min", "max")
        and len(node.args) >= 2
        and not node.keywords
    ):
        for arg in node.args:
            yield from _steps(arg)
        yield "by_review", node
    else:
        yield None, node


def _share_name(product, branch, item, environment, case, path, source):
    """Find the named factor whose selected formula quotes this occurrence."""
    from . import source_completeness as sc

    start = branch.start + item["at"] - branch.clause_part["at"]
    stop = start + len(item["print"])
    for factor, base in ((product.left, product.right), (product.right, product.left)):
        if not isinstance(factor, ast.Name):
            continue
        name = factor.id
        parameter = branch.module_rules.get(name, {})
        if (
            parameter.get("kind") != "parameter"
            or parameter.get("dtype") != "Rate"
            or sc._rulespec_runtime_decimal(environment.get(name)) != 1
        ):
            continue
        version = sc._selected_rule_formula_version_index(parameter, case)
        if version is None:
            continue
        # The decimal printed in a literal formula can differ from one
        # even when its floating-point value rounds to one.
        literal = sc._rule_version_scalar(parameter["versions"][version])
        if literal is not None and literal != 1:
            continue
        if not any(
            sc._formula_proof_version_index(atom) == version
            and cite.strip("/").casefold() == path.strip("/").casefold()
            and covers(source, quote, start, stop, once=True)
            for atom, cite, quote in quotes(parameter)
        ):
            continue
        base = sc._simplify_formula_expression(base, environment=environment)
        if sc._known_numeric_formula_value(base, environment) is None and not any(
            isinstance(node, ast.Name) and node.id == name for node in ast.walk(base)
        ):
            return name


def _share_factors(
    branch, rule_name, formula, environment, case, execution, path, source
):
    """Check the reached product and compare the remaining calculation step by step."""
    from . import source_completeness as sc

    if (
        case is None
        or execution is None
        or not sc._asserted_formula_runtime_values_equal(
            branch.module_rules[rule_name],
            sc._formula_execution_runtime_value(execution),
            sc._test_case_asserted_output_value(case, rule_name),
        )
    ):
        return
    expression = sc._parse_formula_expression(formula)
    # A local intermediate needs the case's corroborated expansion. Otherwise
    # a name alone could conceal a constant base or a further calculation.
    if expression is None or any(
        isinstance(node, ast.Name)
        and branch.module_rules.get(node.id, {}).get("kind") == "derived"
        for node in ast.walk(expression)
    ):
        return
    direction = sc._rounding_direction(branch.text)
    if (
        direction
        and isinstance(expression, ast.Call)
        and isinstance(expression.func, ast.Name)
        and expression.func.id == ("ceil" if direction == "upward" else "floor")
        and len(expression.args) == 1
        and not expression.keywords
    ):
        operand = sc._rounding_demonstrated_operand(
            ast.unparse(expression.args[0]),
            direction=direction,
            environment=environment,
        )
        if operand is None:
            return
        expression = sc._parse_formula_expression(operand)
    factors = []
    rest = []
    operations = branch.clause_part["operations"]
    steps = list(_steps(expression))
    if len(steps) != len(operations):
        return
    for item, (kind, node) in zip(operations, steps, strict=True):
        if item["kind"] == "whole_share":
            if kind != "multiply":
                return
            name = _share_name(node, branch, item, environment, case, path, source)
            if not name:
                return
            factors.append(name)
        elif item["kind"] != kind:
            return
        elif _CAP.search(item["print"]) and (
            kind != "by_review" or node.func.id != "min"
        ):
            return
        else:
            rest.append(kind)
    simplified = sc._simplify_formula_expression(expression, environment=environment)
    if [kind for kind, _ in _steps(simplified)] == rest:
        return tuple(factors)


def _other_operations(branch, text, span):
    """Account for each printed rate and the words that go with the product."""
    from . import source_completeness as sc

    operations = branch.clause_part["operations"]
    rates = list(re.finditer(sc._EXCESS_BOUND_TAX_RATE_VALUE, branch.text, re.I))
    accounted = set()
    for matches, kinds in (
        (rates, ("whole_share", "multiply")),
        (_CAP.finditer(branch.text), ("by_review",)),
        (_ADDITION.finditer(branch.text), ("add",)),
        (_LESS.finditer(branch.text), ("subtract",)),
    ):
        for match in matches:
            for item in operations:
                a, b = span(item)
                if item["kind"] in kinds and a <= match.start() and match.end() <= b:
                    if a in accounted:
                        return
                    accounted.add(a)
                    break
            else:
                return
    # A rate in words includes "percent" but the operation reader also
    # takes the following "of". Each such product has its own listed step.
    return sc._mask_numeric_spans(text, (m.span() for m in rates))


def reading(
    branch,
    rule_name,
    formula,
    environment,
    *,
    path="",
    source="",
    case=None,
    execution=None,
):
    """Read the masked part only when the entry accounts for the operations in it."""
    from . import source_completeness as sc

    part = branch.clause_part
    if part is None or rule_name not in branch.clause_rules:
        return

    def span(item):
        start = item["at"] - part["at"]
        return start, start + len(item["print"])

    text = sc._mask_numeric_spans(
        branch.text,
        (span(item) for item in part["not_operands"] + part["not_operations"]),
    )
    places = [span(item) for item in part["operations"]]
    operation_text = text
    if has_whole_share(part):
        factors = _share_factors(
            branch, rule_name, formula, environment, case, execution, path, source
        )
        if not factors:
            return
        branch = replace(branch, whole_share_factors=factors)
        # Only operation detection sets the proved prints aside. Numeric
        # evidence still has to cover each percentage at its original place.
        operation_text = _other_operations(branch, text, span)
        if operation_text is None:
            return
    if any(
        not any(a <= match.start() and match.end() <= b for a, b in places)
        for match in sc._UNREAD_OPERATION.finditer(operation_text)
    ):
        return
    kinds = frozenset(op["kind"] for op in part["operations"]) - {
        "by_review",
        "whole_share",
    }
    detected = sc._formula_operation_kinds(operation_text)
    detected.update(
        kind
        for kind, pattern in sc._MARKED_CLAUSE_OPERATIONS.items()
        if pattern.search(operation_text)
    )
    if not detected <= kinds:
        return
    divisor_text = text
    if branch.whole_share_factors:
        divisor_text = re.sub(r"\bdivided(?=\s+by\b)", "dividing", text, flags=re.I)
    divisors = sc._numbers_divided_by(divisor_text)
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
