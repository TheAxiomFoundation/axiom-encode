"""Prove a lower bound of one through a scoped imported Judgment."""

import ast
import re
from decimal import Decimal

import yaml

from . import source_completeness as sc
from .count_where_witness import _count_comparisons, _output_value, _version_texts
from .imported_judgment_resolution import (
    evaluate_imported_judgment,
    scoped_imported_judgment_providers,
)

_NAME = r"([A-Za-z_]\w*)"
_SELECTOR = re.compile(rf"if\s+{_NAME}\s*:\s*{_NAME}\s+else\s*:\s*{_NAME}")


def eligible(value, interval, polarity, unique, text):
    return (
        value == 1
        and unique
        and polarity >= 0
        and interval is not None
        and interval.lower is not None
        and interval.lower.value == 1
        and interval.lower_inclusive
        and interval.upper is None
        and not sc._EXCEPTION_LANGUAGE.search(text)
    )


def _dated(rule):
    versions = rule.get("versions")
    return isinstance(versions, list) and all(
        isinstance(version, dict) and version.get("effective_from")
        for version in versions
    )


def _count(provider, case):
    expressions, counts = {}, {}
    held = evaluate_imported_judgment(provider, case, expressions, counts)
    if held is None:
        return None
    if not all(_dated(provider.rules[name]) for name in expressions):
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
    relation = call.args[0].id
    key = f"{next(iter(provider.module_keys))}#relation.{relation}"
    if not case["input"].get(key):
        return None
    return key, counts[call]


def _amounts(names, rules, case, text, extract, citation):
    values, evidence = [], []
    for name in names:
        rule = rules.get(name)
        if not rule or rule.get("kind") != "parameter" or not _dated(rule):
            return None
        formula = sc._rule_formula_text_for_case(rule, case)
        if not formula or not re.fullmatch(r"\d+(?:\.\d+)?", formula.strip()):
            return None
        values.append(Decimal(formula))
        evidence.append(
            [
                (
                    path == citation and excerpt in text,
                    [Decimal(str(n.value)) for n in extract(excerpt)],
                )
                for path, excerpt in sc._rule_source_excerpts(rule)
            ]
        )
    x, y = values
    first, other = evidence
    if (
        any(
            in_text and nums.count(1) == 1 and x in nums and y not in nums
            for in_text, nums in first
        )
        and not any(1 in nums for _, nums in other)
        and any(in_text and y in nums and x not in nums for in_text, nums in other)
    ):
        return y, x
    return None


def witnesses(
    value,
    interval,
    polarity,
    unique,
    *,
    text,
    covering,
    rules,
    inputs,
    cases,
    extract,
    citation,
):
    providers = scoped_imported_judgment_providers()
    if not providers or not eligible(value, interval, polarity, unique, text):
        return False
    for name in covering:
        rule = rules.get(name, {})
        formulas = _version_texts(rule)
        if (
            rule.get("kind") != "derived"
            or not formulas
            or not _dated(rule)
            or len(set(formulas)) != 1
        ):
            continue
        match = _SELECTOR.fullmatch(formulas[0])
        judgment, *names = match.groups() if match else (formulas[0],)
        provider = providers.get(judgment)
        if not provider or judgment in rules or judgment in inputs:
            continue
        proof = sc._rule_external_imports(rule).get(judgment)
        if (
            not proof
            or len(proof) != 1
            or any(
                sc._rule_external_imports(other).get(judgment, set()) - proof
                for other in rules.values()
            )
        ):
            continue
        seen = []
        for case in cases.get(name, ()):
            if not sc._is_iso_calendar_date(sc._normalized_case_period(case)):
                continue
            if sc._rule_formula_text_for_case(rule, case) is None:
                continue
            result = _count(provider, case)
            if result is None:
                continue
            key, count = result
            rest = {k: v for k, v in case["input"].items() if k != key}
            if count not in (0, 1) or any(
                judgment in sc._input_key_names(k) for k in rest
            ):
                continue
            expected = (
                _amounts(names, rules, case, text, extract, citation)
                if names
                else ("not_holds", "holds")
            )
            found, actual = _output_value(case, name)
            if names:
                actual = sc._rulespec_runtime_decimal(actual)
            if not expected or not found or actual != expected[count]:
                continue
            # Python equality alone equates a Boolean input with 0 or 1.
            context = (case["period"], key, {k: repr(v) for k, v in rest.items()})
            if (1 - count, context) in seen:
                return True
            seen.append((count, context))
    return False


def repair_hint(missing, paths, rules, exports):
    for branch, boundary in missing:
        if boundary.value != 1 or boundary.has_rate_context:
            continue
        reads = {
            read
            for name in sc._rules_covering_branch(branch, paths)
            for formula in _version_texts(rules[name]) or ()
            for read in sc._formula_read_names(formula)
        }
        for binding in exports:
            if binding.export_name not in reads:
                continue
            try:
                module = yaml.load(binding.content, Loader=sc._ImportedEvidenceLoader)
            except (yaml.YAMLError, TypeError, ValueError, RecursionError):
                continue
            declared = module.get("rules") if isinstance(module, dict) else None
            if isinstance(declared, list) and any(
                isinstance(rule, dict)
                and rule.get("name") == binding.export_name
                and rule.get("dtype") == "Judgment"
                for rule in declared
            ):
                return (
                    " Put the import proof on the rule that reads the Judgment, "
                    "test one qualifying member and no qualifying members with "
                    "nothing else changed, and quote only each amount's own row in its proof excerpt."
                )
    return ""
