"""Evidence for deductions whose allocation method is left to regulations."""

import ast
import re

# Words of a name that say nothing about which class of income it is.
_CLASSLESS = frozenset(
    word.removesuffix("s")
    for word in "all allocable allocated amount and apportioned class classes "
    "computation distributable dni entering for from gross in included income into "
    "item net of the to total".split()
)


def allocation_subject(text: str) -> str | None:
    """Return the noun stem of a sentence that leaves the split to regulations.

    The end of the sentence is closed: any other words may state how to split.
    """
    from . import source_completeness as sc

    if not re.search(r"\b(?:allocated|apportioned)\b", text, re.I):
        return None
    clause = " ".join(sc._strip_source_clause_marker(text).lower().split())
    match = re.fullmatch(
        r"(?:in the application of the preceding sentence, )?"
        r"(?:the )?(?:items of )?(deductions?|expenses?|loss(?:es)?|disbursements?)"
        r"(?: entering into the computation of distributable net income"
        r"(?: \(including the deduction allowed under section 642\(c\)\))?)?"
        r" (?:shall be|must be|are) (?:allocated|apportioned) (?:among|to)"
        r" the (?:items|classes) of (?:distributable net )?income"
        r" in accordance with (?:the )?regulations"
        r"(?: prescribed by the secretary)?[.;]?",
        clause,
    )
    if not match:
        return None
    return "loss" if match[1].startswith("loss") else match[1].removesuffix("s")


def _singular(word: str) -> str:
    return word[:-3] + "y" if word.endswith("ies") else word.removesuffix("s")


def _words(name: str) -> set[str]:
    return {_singular(word) for word in name.lower().split("_")}


def _shares_of_net(expr: ast.expr | None) -> list[tuple[ast.BinOp, list[ast.Call]]]:
    """Each `a - b` that `expr` is a share of, and each `min` around it.

    The way there may pass `max` with zero, `min`, a product and the top of a
    quotient. A larger net amount can't lower those while the rest is positive.
    """
    parts: list[ast.expr] = []
    caps: list[ast.Call] = []
    if isinstance(expr, ast.BinOp):
        if isinstance(expr.op, ast.Sub):
            named = isinstance(expr.left, ast.Name) and isinstance(expr.right, ast.Name)
            return [(expr, [])] if named else []
        if isinstance(expr.op, ast.Mult):
            parts = [expr.left, expr.right]
        elif isinstance(expr.op, ast.Div):
            parts = [expr.left]
    elif (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and len(expr.args) == 2
        and not expr.keywords
    ):
        if expr.func.id == "min":
            parts, caps = expr.args, [expr]
        elif expr.func.id == "max":
            parts = [
                amount
                for floor, amount in (expr.args, expr.args[::-1])
                if isinstance(floor, ast.Constant) and floor.value == 0
            ]
    return [
        (net, [*inner, *caps]) for part in parts for net, inner in _shares_of_net(part)
    ]


def _net_amount(leaf: str, subject: str) -> tuple[str, str] | None:
    """Read the one net class `a - b`, alone or in a share that reads `b` once."""
    from . import source_completeness as sc

    expr = sc._parse_formula_expression(leaf)
    nets = [
        pair
        for net, _caps in _shares_of_net(expr)
        if _is_class_allocation(*(pair := (net.left.id, net.right.id)), subject)
    ]
    if len(nets) != 1:
        return None
    gross, name = nets[0]
    names = [node.id for node in ast.walk(expr) if isinstance(node, ast.Name)]
    return (gross, name) if names.count(name) == 1 else None


def _share_over_import_rises(
    rule, execution, net, case, constants, dependencies, zeroed
) -> bool:
    """Whether a larger net amount raises a share that reads an imported amount.

    The import has no value here, but the case asserts the share. `zeroed` holds
    the other rules' values without the allocated amount: with them the rule must
    reach the same share and read the same other values. While the net amount and
    the share are above zero, so is all that multiplies the net amount. Then only
    a `min` that already holds the result can stop the rise.
    """
    from . import source_completeness as sc

    environment = sc._case_formula_identifier_environment(
        case, formula_environment=constants, dependency_environment=dependencies
    )
    share = sc._rulespec_runtime_decimal(
        sc._test_case_asserted_output_value(case, rule["name"])
    )
    if (
        environment is None
        or share is None
        or share <= 0
        or not sc._formula_execution_is_blocked_only_by_external_imports(
            rule, execution, environment=environment, ignore_literals=True
        )
    ):
        return False
    gross, amount = (sc._rulespec_runtime_decimal(environment.get(n)) for n in net)
    if gross is None or amount is None or gross <= amount:
        return False
    after = {k: v for k, v in environment.items() if k not in dependencies}
    after |= {**zeroed, net[1]: 0}
    step = sc._execute_formula_text(
        sc._rule_formula_text_for_case(rule, case),
        environment=after,
        constant_environment=after,
    )
    expr = sc._parse_formula_expression(execution.leaf)
    # With spaces, `a/b` reads as two names and not as one path.
    text = ast.unparse(expr)
    if (
        step is None
        or step.leaf != execution.leaf
        or any(
            not sc._formula_runtime_values_equal(after.get(n), environment.get(n))
            for n in sc._formula_read_names(text) - {net[1]}
        )
    ):
        return False
    caps = next(c for n, c in _shares_of_net(expr) if n.right.id == net[1])
    for cap in caps:
        limit = next(
            arg
            for arg in cap.args
            if net[1] not in sc._formula_read_names(ast.unparse(arg))
        )
        held = sc._execute_formula_text(
            text.replace(ast.unparse(cap), f"({ast.unparse(limit)})"),
            environment=environment,
            constant_environment=environment,
        )
        value = held and sc._rulespec_runtime_decimal(
            sc._formula_execution_runtime_value(held)
        )
        # An asserted value may be one float step below the cap that holds it.
        if (
            value is None
            or value <= share
            or sc.rulespec_numeric_values_equal(
                value, share, actual_kind="decimal", expected_kind="decimal"
            )
        ):
            return False
    return True


def _is_class_allocation(gross: str, name: str, subject: str) -> bool:
    """The operand names the item, the act and exactly the class it reduces."""
    words = _words(name)
    item = subject.removesuffix("s")
    owner = words - _CLASSLESS - {item, subject + "e"}
    return (
        bool(words & {item, subject + "e"})
        and bool(words & {"allocated", "allocable", "apportioned"})
        and bool(owner)
        and owner == _words(gross) - _CLASSLESS
    )


def _rules_that_read(name: str, rules, case) -> set[str]:
    """`name` and every rule whose formula mentions it, directly or through rules.

    A mention anywhere in the formula counts, also in a condition or in a branch
    the case does not reach, and so does a formula that can't be read.
    """
    from . import source_completeness as sc

    reads = {
        key: None if text is None else set(sc._FORMULA_IDENTIFIER.findall(text))
        for key, rule in rules.items()
        for text in [sc._rule_formula_text_for_case(rule, case)]
    }
    found = {name}
    while more := {
        key
        for key, names in reads.items()
        if key not in found and (names is None or names & found)
    }:
        found |= more
    return found


def allocation_witness(
    subject, rule, execution, case, rules, declarations, constants, dependencies
) -> bool:
    """Replay the asserted computation with just the allocated amount zeroed."""
    from . import source_completeness as sc

    inputs = sc._case_input_formula_environment(case) or {}
    steps = {
        owner["name"]: step
        for owner, step in sc._asserted_reached_rule_executions(
            rule,
            execution,
            principal_rules=rules,
            case=case,
            formula_environment=constants,
            dependency_environment=dependencies,
        )
    }
    # Follow results only: a rule that is read by a condition is no amount.
    reads: dict[str, set[str]] = {}
    pending = [rule["name"]]
    while pending:
        owner = pending.pop()
        if owner in steps and owner not in reads:
            reads[owner] = sc._formula_read_names(steps[owner].leaf)
            pending.extend(reads[owner])
    for owner in reads:
        operands = _net_amount(steps[owner].leaf, subject)
        if operands is None:
            continue
        name = operands[1]
        if any(name in names for other, names in reads.items() if other != owner):
            continue
        if name in rules:
            value = dependencies.get(name)
        elif name in declarations and name not in constants:
            value = inputs.get(name)
        else:
            continue
        amount = sc._rulespec_runtime_decimal(value)
        if amount is None or amount <= 0:
            continue
        # A rule that never reads the amount keeps its asserted value, because the
        # replay can't compute one that reads another module's output. A rule that
        # does read the amount is computed again or has no value.
        moved = _rules_that_read(name, rules, case)
        known = {k: v for k, v in dependencies.items() if k not in moved}
        replay = sc._case_dependency_environment(
            {k: v for k, v in rules.items() if k != name and k not in known},
            {
                **case,
                "input": {
                    k: v
                    for k, v in case["input"].items()
                    if not sc._input_key_names(k) & {name, *known}
                },
            },
            formula_environment={**constants, **known, name: 0},
            require_asserted_value=False,
        )
        if all(
            (before := sc._rulespec_runtime_decimal(dependencies.get(key))) is not None
            and (after := sc._rulespec_runtime_decimal(replay.get(key))) is not None
            and after > before
            for key in (owner, rule["name"])
        ):
            return True
        if owner == rule["name"] and _share_over_import_rises(
            rule,
            execution,
            operands,
            case,
            constants,
            dependencies,
            {**known, **replay},
        ):
            return True
    return False
