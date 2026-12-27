"""Find rules that turn a source exception round.

In "A unless C" and in "A if B, unless C", A must be possible while C is false. A
rule such as "B and C" makes the exception a requirement: whatever the other facts
are, it can't give A while C is false. The exception-pair check can't see that by
itself, because a case pair of another condition of the sentence can cover it.

The proof reads the rule's formula, not its test cases, so a missing case never
refuses a right rule. Where the sentence, the fact's name or the formula leaves a
doubt, there is no finding. A finding can only add a refusal.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Mapping
from typing import Any

from .lifted_ban import LiftedBan, PrintedBan

_CUE = re.compile(
    r"\b(?:unless|except)\b(?!\s+(?:that|as)\b)(?:\s+(?:if|when|where)\b)?",
    flags=re.IGNORECASE,
)
# The exception ends where a sentence, a list, another condition or the main clause
# starts. A comma ends it too, unless the exception itself goes on.
_PART_END = re.compile(
    r"[;:]|\.(?:\s|$)|,(?!\s*(?:or|nor|which|who|whose|as\s+amended)\b)|"
    r"\b(?:if|when|whenever|where|while|until|provided|providing|but|only|unless|"
    r"except|must|shall|may|will|can)\b",
    flags=re.IGNORECASE,
)
# With one of these words it isn't sure that "true" means "excepted".
_UNSURE = re.compile(
    r"\b(?:not|no|nor|never|none|neither|non|without|lacks?|lacking|missing|absent|"
    r"fail(?:s|ed|ure|ing)?|refus(?:es?|ed|al|ing)|den(?:y|ies|ied|ial)|ineligible|"
    r"unable|unwilling|within|below|above|exceed(?:s|ed|ing)?|least|most|less|fewer|"
    r"more|greater|lower|higher|older|younger|maximum|minimum|outside|closed|"
    r"expired|revoked|terminated|withdrawn|"
    r"invalid|incomplete|inactive|incorrect|false|unpaid|unsigned|unverified|left|"
    r"ceased|former|cancell?ed|suspended|discharged|discontinued|quit|moved|away|"
    r"apart|late|rejected|lost|limits?|free\s+of|other\s+than)\b",
    flags=re.IGNORECASE,
)
_NEGATED_VERB = re.compile(r"\b(?:not|cannot|never|nicht)\b", flags=re.IGNORECASE)
# A main clause that denies something without a "not" the effect patterns read.
_DENIAL = re.compile(
    r"\b(?:no|not|neither|none|den(?:y|ies|ied|ial)|prohibit(?:s|ed)?|reject(?:s|ed)?|"
    r"barred|void|invalid|ineligible|disqualified|unavailable)\b",
    flags=re.IGNORECASE,
)
_VERB = re.compile(
    r"\b(?:is|are|was|were|be|been|has|have|had|does|do|did)\b", flags=re.IGNORECASE
)
_MAX_HELPER_DEPTH = 6
_BOTH = frozenset({True, False})
_TRUE_WORDS = {"true", "holds"}
_FALSE_WORDS = {"false", "not_holds"}


def exception_part(text: str, *, requirement: str) -> tuple[str, bool] | None:
    """Return the words of an "unless"/"except" and the effect without it.

    The effect is True when the sentence grants it ("is entitled ..., unless") and
    False when it denies it ("isn't entitled ..., unless"). ``None`` when there is
    no such cue ("except that" and "except as provided" are none), or no effect that
    the exception-pair check can read.
    """

    from . import source_completeness as sc

    clause = sc._collapse_text(sc._strip_source_clause_marker(text))
    cue = _CUE.search(clause)
    if cue is None or requirement not in {"exclude", "enable"}:
        return None
    before = clause[: cue.start()]
    if before.rstrip().endswith("("):
        end = clause.find(")", cue.end())
        end = len(clause) if end < 0 else end
    else:
        stop = _PART_END.search(clause, cue.end())
        end = stop.start() if stop else len(clause)
    exception = clause[cue.start() : end].strip()
    if cue.group()[0].isupper() or not before.strip():
        # "Unless C, A if B": the main clause follows the comma.
        if clause[end : end + 1] != ",":
            return None
        before = re.split(r"[.;](?:\s|$)", clause[end + 1 :])[0]
    if requirement == "exclude" and _NEGATED_VERB.search(before):
        # A negative main clause that the effect patterns don't read as one.
        return None
    if isinstance(requirement, PrintedBan):
        return exception, False
    if requirement == "exclude" or sc._source_has_negative_proposition(before):
        return exception, requirement == "exclude"
    if sc._source_positive_effect_matches(before):
        return exception, True
    return None


def names_exception(name: str, exception: str, clause: str) -> bool:
    """Whether a fact plainly states the exception, so that true means "excepted"."""

    from . import source_completeness as sc

    normalized = sc._normalized_selector_name(name)
    if (
        {"except", "unless"} & set(normalized.split("_"))
        or _UNSURE.search(normalized.replace("_", " "))
        or _UNSURE.search(exception)
        or not sc._source_exception_selector_is_relevant(exception, name)
        or not sc._source_exception_selector_active_value(exception, name)
    ):
        return False
    stated = exception
    if re.match(r"unless|except\s+(?:if|when|where)", exception, flags=re.IGNORECASE):
        # "unless the applicant or client prefers ...": a name for the subject alone
        # ("is_applicant_or_client") isn't the exception. Only a verb of a closed list
        # shows where the subject ends.
        verb = _VERB.search(exception)
        if verb is None:
            return False
        stated = exception[verb.end() :]
    tokens = sc._source_selector_distinctive_tokens(normalized)

    def matched(text: str) -> int:
        return sum(
            sc._source_selector_token_matches(text, token, selector_tokens=tokens)
            for token in tokens
        )

    # It must repeat more of the exception's words than of the rest of the clause.
    named = matched(stated)
    return named >= min(2, len(tokens)) and named > matched(
        clause.replace(exception, " ", 1)
    )


def _possible_values(
    text: str,
    absent: str,
    rules: Mapping[str, dict[str, Any]],
    path: tuple[str, ...],
) -> frozenset[bool]:
    """Every truth value that a formula could have while one fact is false.

    Each other fact counts as free, also where two parts share it, so the answer can
    be too wide, never too narrow.
    """

    from . import source_completeness as sc

    text = text.strip()
    node = sc._first_formula_branch_node(text)
    if node is not None:
        if text[: node.start].strip() or text[node.end :].strip():
            return _BOTH
        choices = [_possible_values(item, absent, rules, path) for item in node.choices]
        if node.kind == "if" and len(node.selectors) == 1 and len(choices) == 2:
            condition = _possible_values(node.selectors[0], absent, rules, path)
            choices = [
                choice
                for value, choice in zip((True, False), choices, strict=True)
                if value in condition
            ]
        return frozenset().union(*choices)
    expression = sc._parse_formula_expression(text)
    if expression is None:
        return _BOTH
    return _possible_expression_values(expression, absent, rules, path)


def _possible_expression_values(
    node: ast.expr,
    absent: str,
    rules: Mapping[str, dict[str, Any]],
    path: tuple[str, ...],
) -> frozenset[bool]:
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return frozenset({node.value})
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        values = _possible_expression_values(node.operand, absent, rules, path)
        return frozenset(not value for value in values)
    if isinstance(node, ast.BoolOp):
        parts = [
            _possible_expression_values(item, absent, rules, path)
            for item in node.values
        ]
        # The value that decides alone: false for "and", true for "or".
        decides = isinstance(node.op, ast.Or)
        values = {decides} if any(decides in part for part in parts) else set()
        if all((not decides) in part for part in parts):
            values.add(not decides)
        return frozenset(values)
    if isinstance(node, ast.Name):
        if node.id == absent:
            return frozenset({False})
        if node.id.lower() in _TRUE_WORDS | _FALSE_WORDS:
            return frozenset({node.id.lower() in _TRUE_WORDS})
        formulas = _boolean_formulas(rules.get(node.id))
        # Each level can double the work, so a longer chain (or a loop) counts as free.
        if formulas and len(path) <= _MAX_HELPER_DEPTH:
            return frozenset().union(
                *(
                    _possible_values(formula, absent, rules, (*path, node.id))
                    for formula in formulas
                )
            )
    return _BOTH


def _boolean_formulas(rule: Mapping[str, Any] | None) -> list[str]:
    if rule is None or str(rule.get("dtype")) not in {"Judgment", "Boolean"}:
        return []
    versions = rule.get("versions")
    return [
        str(version["formula"])
        for version in (versions if isinstance(versions, list) else ())
        if isinstance(version, dict) and version.get("formula") is not None
    ]


def required_exception_fact(
    text: str,
    rule_name: str,
    paired_facts: Iterable[str],
    *,
    requirement: str,
    principal_rules: Mapping[str, dict[str, Any]],
) -> str | None:
    """Name an exception fact without which a rule can't give the main effect.

    One of the rule's accepted pairs must itself switch a fact of the exception. It
    ties the output to the sentence's effect: without it, an output that states the
    bar ("person_barred") would look like a reversed grant.
    """

    from . import source_completeness as sc

    rule = principal_rules.get(rule_name)
    formulas = _boolean_formulas(rule)
    part = exception_part(text, requirement=requirement) if formulas else None
    if part is None:
        return None
    exception, main_effect = part
    clause = sc._collapse_text(sc._strip_source_clause_marker(text))
    if not any(names_exception(name, exception, clause) for name in paired_facts):
        return None
    if (
        main_effect
        and _DENIAL.search(clause.replace(exception, " ", 1))
        and not _DENIAL.search(
            sc._normalized_selector_name(rule_name).replace("_", " ")
        )
    ):
        # "No agreement is valid, except": the output must state the denial too.
        return None
    wanted = main_effect != sc._rule_has_negative_output_semantics(
        rule,
        fallback_name=rule_name,
        beside_ban=isinstance(requirement, LiftedBan),
    )
    for name in sorted(sc._rule_transitive_read_names(rule_name, principal_rules)):
        if names_exception(name, exception, clause) and not any(
            wanted in _possible_values(formula, name, principal_rules, (rule_name,))
            for formula in formulas
        ):
            return name
    return None


def reversed_exceptions(
    pairs: Mapping[Any, Iterable[Any]],
    missing: Iterable[Any],
    *,
    principal_rules: Mapping[str, dict[str, Any]],
) -> dict[Any, str]:
    """Return the covered conditions whose every pair comes from a reversed rule.

    The value is the sentence for the finding: it names the rule and the fact.
    """

    from . import source_completeness as sc

    already = set(missing)
    found: dict[Any, str] = {}
    for branch, witnesses in pairs.items():
        pairs_of = tuple(witnesses)
        rule_names = sorted({pair.rule_name for pair in pairs_of})
        if branch in already or not rule_names:
            continue
        requirement = sc._source_exception_effect_requirement(branch.text)
        facts = [
            required_exception_fact(
                branch.text,
                rule_name,
                {
                    pair.selector_name
                    for pair in pairs_of
                    if pair.rule_name == rule_name
                },
                requirement=requirement,
                principal_rules=principal_rules,
            )
            for rule_name in rule_names
        ]
        if None not in facts:
            found[branch] = (
                f" Rule `{rule_names[0]}` can reach the sentence's main effect only "
                f"while `{facts[0]}` is true, but the source names that fact as the "
                "exception. Correct the rule, or rename the fact if true means the "
                "opposite; another case pair doesn't help."
            )
    return found
