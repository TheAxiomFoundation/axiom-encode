"""Read "as if" as how a result is worked out, not as when it applies.

In "for a sole parent, at the maximum rate as if Income Test 3 applied", being a sole
parent is the condition, and the words after "as if" describe the rate. The check for
paired cases takes the "if" for a condition word. Two of its answers change here:

- Beside a stated condition ("If the flyer is a pupil, the fee is set as if the kite
  were tethered"), a pair stops counting when only the "as if" names what it switches.
- In the one form "for a ..., ... as if ... applied", a pair on exactly that fact
  counts too, when the formula gives the "as if" result for the fact and only for it.

Every other clause is read as before.
"""

import re
import textwrap
from collections import Counter

from . import source_completeness as sc
from .marked_list_witness import _LEFT_OUT_WORDS, _QUALIFIERS, _word_list

# "Such as if" and "as well as if" name a case, so their "if" stays a condition word.
_AS_IF = re.compile(r"\b(?P<names_a_case>(?:such|well)\s+)?as\s+if\b", re.I)
# The phrase ends at a comma, at the end of its sentence or at the next condition word.
# "(if any)" is part of it.
_AS_IF_END = re.compile(
    r"[,;:]|\.(?:\s|$)|\b(?:if(?!\s+any\))|unless|when|provided|except)\b", re.I
)
# The one form in which the clause itself says whom the result is for.
_RESULT_FOR = re.compile(
    r"(?:for|in\s+the\s+case\s+of)\s+an?\s+(?P<who>[^,;:.()]+),"
    r"(?P<what>[^,;:]*?)\bas\s+if\s+(?P<test>[^,;:.()]+?)\s+appl(?:ied|ies)\b"
    r"(?P<how>[^,;:]*?)[\s.,;:]*(?:and|or)?\s*",
    re.I,
)
# Words that may add a condition, a second group or an exclusion. The law needs "at the
# rate", "of Schedule 9", "to that rate" and "in item 1(ba) or (c)", so those may stand.
_ADDS = re.compile(
    rf"\b(?:{'|'.join(sorted(_QUALIFIERS - set('at of to that in and or'.split())))})\b"
    r"|\b(?:and|or)\b(?!\s*[(\d])|\bin\b(?!\s+\w+\s+\(?\d)",
    re.I,
)
# A name may add these to the words for whom the result is: `applicant_is_sole_parent`.
_ABOUT = _LEFT_OUT_WORDS | {"is", "person", "applicant"}


def _as_if_spans(text):
    """Where each "as if" phrase of the text starts and ends."""
    spans = []
    for phrase in _AS_IF.finditer(text):
        if phrase["names_a_case"] is None:
            end = _AS_IF_END.search(text, phrase.end())
            spans.append((phrase.start(), end.start() if end else len(text)))
    return spans


def _stated_condition(clause, spans):
    """The check's reading of the clause from its first stated condition on.

    The "as if" phrases are blanked. A condition word that names nothing states no
    condition: "(if any)", "if so", "if it is". In "except for a pupil, ... as if ...",
    the check reads no more than the "as if", so no pair on a pupil could count.
    """
    reading = sc._source_exception_condition_text(clause)
    start = clause.rfind(reading)
    text = clause
    for opening, end in spans:
        text = text[:opening] + " " * (end - opening) + text[end:]
    text = text[: start + len(reading)]
    silent = (*spans, *sc._non_conditional_if_spans(clause))
    for cue in sc._source_exception_or_applicability_matches(clause):
        own = re.split(r"[,;:]", text[cue.end() :])[0].lower()
        if (
            cue.start() >= start >= 0
            and not sc._inside_spans(cue.start(), silent)
            and sc._source_selector_distinctive_tokens(
                "_".join(sc._condition_content_words(own))
            )
        ):
            return text[cue.start() :]
    return None


def _is_about(stated, witness, cases, numbers):
    """The condition names what the pair switches, or states a number that it crosses."""
    pair = [
        case.get("input") or {}
        for case in cases
        if id(case) in witness.case_pair_identity
    ]
    # The formula may ask for a rule of the module that reads the switched input.
    names = {witness.selector_name} | {
        str(key).rsplit("#", 1)[-1].rsplit(".", 1)[-1]
        for facts in pair
        for key, value in facts.items()
        if any(other.get(key) != value for other in pair)
    }
    crossed = sorted(witness.numeric_transition or ())
    return any(
        sc._source_exception_selector_is_relevant(stated, name) for name in names
    ) or any(
        crossed and crossed[0] <= number.value <= crossed[1]
        for number in numbers(stated)
    )


def _result_for(clause):
    """Whom the result is for and the test it is worked out under, as lists of words."""
    match = _RESULT_FOR.fullmatch(clause)
    if (
        match is None
        or _ADDS.search(match["what"])
        or _ADDS.search(match["how"])
        # The "if" of the "as if" is the clause's only condition word.
        or len(sc._source_exception_or_applicability_matches(clause)) != 1
    ):
        return None
    who, test = (
        [word for word in _word_list(match[part]) if word not in left_out]
        for part, left_out in (("who", _ABOUT), ("test", _LEFT_OUT_WORDS))
    )
    # One word is too little to tell the test's name from another one.
    return (who, test) if who and len(test) > 1 else None


def _names(name, test):
    """The name holds all the words of the test in a row, its number included."""
    words = _word_list(name.replace("_", " "))
    return any(words[at : at + len(test)] == test for at in range(len(words)))


def _given_for(fact, formula):
    """What the formula gives where an "if" asks for the fact alone and finds it."""
    formula = textwrap.dedent(formula).strip()
    node = sc._first_formula_branch_node(formula)
    if node is None:
        return None
    if node.kind == "if" and fact in node.selectors:
        return node.choices[node.selectors.index(fact)]
    parts = (*node.choices, formula[: node.start] + formula[node.end :])
    return next(filter(None, (_given_for(fact, part) for part in parts)), None)


def _always_reads(test, formula, rules, seen=()):
    """Every result of the formula reads the test's name, if need be through a rule."""
    formula = textwrap.dedent(formula).strip()
    node = sc._first_formula_branch_node(formula)
    if node is not None:
        rest = formula[: node.start] + formula[node.end :]
        return _always_reads(test, rest, rules, seen) or all(
            _always_reads(test, choice, rules, seen) for choice in node.choices
        )
    for name in sc._formula_read_names(formula):
        if _names(name, test):
            return True
        if name in rules and name not in seen:
            formulas = [
                str(version.get("formula") or "")
                for version in rules[name].get("versions") or ()
                if isinstance(version, dict)
            ]
            if formulas and all(
                _always_reads(test, text, rules, (*seen, name)) for text in formulas
            ):
                return True
    return False


def _gives_the_result(witness, who, test, rules, cases):
    """The formula gives the "as if" result for the fact, and for nothing else."""
    fact = witness.selector_name
    words = _word_list(sc._normalized_selector_name(fact).replace("_", " "))
    if (
        not witness.active_value
        or [word for word in words if word not in _ABOUT] != who
    ):
        return False
    formulas = {
        sc._source_exception_formula_text_for_case(rules[witness.rule_name], case)
        for case in cases
        if id(case) in witness.case_pair_identity
    }
    formula = formulas.pop() if len(formulas) == 1 else None
    given = _given_for(fact, formula) if formula else None
    if given is None or not _always_reads(test, given, rules):
        return False
    read = Counter(sc._FORMULA_IDENTIFIER.findall(formula))
    elsewhere = read - Counter(sc._FORMULA_IDENTIFIER.findall(given))
    return read[fact] == 1 and not any(
        _names(name, test)
        for outside in elsewhere
        for name in {outside, *sc._rule_transitive_read_names(outside, rules)}
    )


def reread(text, found, candidates, *, rules, asserted, numbers):
    """The pairs that count for a clause with an "as if", from those that count now.

    ``candidates`` are the pairs that may count: right rule, right effect.
    """
    clause = sc._strip_source_clause_marker(text)
    spans = _as_if_spans(clause)
    if not spans:
        return found
    stated = _stated_condition(clause, spans)
    if stated is not None:
        return {
            witness
            for witness in found
            if _is_about(stated, witness, asserted.get(witness.rule_name, ()), numbers)
        }
    result = _result_for(clause)
    if result is None:
        return found
    return found | {
        witness
        for witness in candidates
        if _gives_the_result(
            witness, *result, rules, asserted.get(witness.rule_name, ())
        )
    }


def feedback(branches):
    """What a clause of the one form asks for, to end the finding with."""
    said = {}
    for branch in branches:
        result = _result_for(sc._strip_source_clause_marker(branch.text))
        if result is not None:
            who, test = map("_".join, result)
            said[branch] = (
                f' The words after "as if" say how the result is worked out. Switch a '
                f"fact named `{who}`, ask for it alone (`if {who}:`), and let every "
                f"result given then, and no other, read a name that holds `{test}`."
            )
    return said
