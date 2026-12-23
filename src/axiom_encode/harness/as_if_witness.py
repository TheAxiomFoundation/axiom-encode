"""Read "as if" as how a result is worked out, not as when it applies.

In "for a sole parent, at the maximum rate as if Income Test 3 applied", being a sole
parent is the condition, and the words after "as if" describe the rate. The check for
paired cases takes the "if" for a condition word. Two of its answers change here:

- Beside a stated condition ("If the flyer is a pupil, the fee is set as if the kite
  were tethered"), a pair stops counting when it switches an input that only the "as
  if" names.
- In a paragraph of the one form "for a ..., at the rate in ... as if ... applied", a
  pair on exactly that fact counts too, when the formula gives the "as if" result for
  the fact and only for it.

Every other clause is read as before.
"""

import re
from collections import Counter

from . import source_completeness as sc
from .marked_list_witness import _LEFT_OUT_WORDS, _word_list

# "Such as if" and "as well as if" name a case, so their "if" stays a condition word.
_AS_IF = re.compile(r"\b(?P<names_a_case>(?:such|well)\s+)?as\s+if\b", re.I)
# The phrase ends at a comma, at the end of its sentence or at the next condition word.
# "(if any)" is part of it.
_AS_IF_END = re.compile(
    r"[,;:]|\.(?:\s|$)|\b(?:if(?!\s+any\))|unless|when|provided|except)\b", re.I
)
# "Item 1(ba) or (c) of Schedule 9", "Part 1 of Schedule 4".
_UNIT = r"(?:item|clause|part|schedule)s?\s+"
_LABEL = r"(?:\d[\w()]*|\(\w+\))"
_PLACE = rf"{_UNIT}{_LABEL}(?:\s+(?:(?:and|or)\s+(?:{_UNIT})?|of\s+{_UNIT}){_LABEL})*"
# "Income Test 3", "section 5".
_NAMED = r"(?:[a-z]+\s+){1,4}\d+[a-z]*"
# A paragraph opens the clause or follows "—", ":" or ";". Its label may stand before it:
# "(b)", or "b" on its own line.
_MARK = r"(?:\(\w{1,4}\)|(?:[a-z]{1,2}|[ivx]+|\d+[a-z]*)[ \t]*\n)\s*"
_OPENS = rf"(?:\A|[;:—])\s*(?:(?:and|or)\s+)?(?:{_MARK})?"
_CLOSES = (
    rf"\s*(?:[;:]\s*(?:(?:and|or)\s+)?(?={_MARK})"
    r"|(?:[.,;:]\s*)?(?:(?:and|or)\s*)?\Z)"
)
_FOR = r"(?:for|in\s+the\s+case\s+of)"
# The one form in which the law itself says whom the result is for: a paragraph that says
# nothing else. Other words could add a condition or say the opposite ("the usual rate
# instead of the rate as if ...").
_RESULT_FOR = re.compile(
    rf"{_OPENS}(?P<start>{_FOR})\s+an?\s+(?P<who>[^,;:.()]+),\s+"
    r"at\s+the\s+(?:[a-z]+\s+){0,3}rate\s+"
    rf"(?:(?:(?:set\s+out|specified)\s+)?in\s+{_PLACE}\s+)?"
    rf"as\s+if\s+(?P<test>{_NAMED})\s+appl(?:ied|ies)"
    rf"(?:\s+to\s+that\s+rate)?(?:\s+instead\s+of\s+{_NAMED})?{_CLOSES}",
    re.I,
)
# The paragraphs beside it, "(a) for a single person without a child, at the rate in ...:".
_BESIDE_IT = re.compile(rf"{_OPENS}{_FOR}\b[^;:]*(?=[;:])", re.I)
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


def _stated_condition(clause, spans, numbers):
    """The clause from its first stated condition on, with the "as if" phrases blanked.

    A condition word that names nothing states no condition: "(if any)", "if so", "if it
    is". There is none either where a pair on the condition never counted, since then no
    pair could: the check reads only the "as if" of "except for a pupil, ... as if ...",
    and it mixes up the numbers of "as if section 5 applied if costs are over $500".
    """
    read_from = len(clause) - len(sc._source_exception_condition_text(clause))
    text = clause
    for start, end in spans:
        text = text[:start] + " " * (end - start) + text[end:]
    silent = (*spans, *sc._non_conditional_if_spans(clause))
    for cue in sc._source_exception_or_applicability_matches(clause):
        own = re.split(r"[,;:]", text[cue.end() :])[0].lower()
        stated = text[cue.start() :]
        if (
            cue.start() >= read_from
            and not sc._inside_spans(cue.start(), silent)
            and sc._source_selector_distinctive_tokens(
                "_".join(sc._condition_content_words(own))
            )
        ):
            mixed = numbers(clause[read_from : cue.start()]) and numbers(stated)
            return None if mixed else stated
    return None


def _is_about(stated, witness, rules, numbers):
    """The condition names what the pair switches, or states a number that it crosses.

    A rule of the module that is named after the "as if" reads other facts, so a pair
    that switches it counts as before.
    """
    crossed = sorted(witness.numeric_transition or ())
    return (
        witness.selector_name in rules
        or sc._source_exception_selector_is_relevant(stated, witness.selector_name)
        or any(
            crossed and crossed[0] <= number.value <= crossed[1]
            for number in numbers(stated)
        )
    )


def _result_for(branch, source_text):
    """Whom the result is for and the test it is worked out under, as lists of words."""
    match = _RESULT_FOR.search(branch.text)
    if match is None or len(_as_if_spans(branch.text)) != 1:
        return None
    before = source_text[: branch.start] + branch.text[: match.start("start")]
    opening = re.split(r"\.(?=\s+[A-Z(]|\s*\n)", before)[-1]
    # "No benefit is payable— (a) for ..." says that the result is not given.
    if sc._states_negative_effect(_BESIDE_IT.sub("", opening)):
        return None
    who, test = (
        [word for word in _word_list(match[part]) if word not in left_out]
        for part, left_out in (("who", _ABOUT), ("test", _LEFT_OUT_WORDS))
    )
    return (who, test) if who else None


def _names(name, test):
    """The name holds all the words of the test in a row, its number included."""
    words = _word_list(name.replace("_", " "))
    return any(words[at : at + len(test)] == test for at in range(len(words)))


def _given_for(fact, formula):
    """What the formula gives where an "if" asks for the fact alone and finds it."""
    node = sc._first_formula_branch_node(formula)
    if node is None:
        return None
    if node.kind == "if" and fact in node.selectors:
        return node.choices[node.selectors.index(fact)]
    parts = (*node.choices, formula[: node.start] + formula[node.end :])
    return next(filter(None, (_given_for(fact, part) for part in parts)), None)


def _always_reads(test, formula, rules, seen=()):
    """Every result of the formula reads the test's name, if need be through a rule."""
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
        # A rate is an amount, so a yes-or-no output doesn't show it.
        or witness.boolean_effect
        or [word for word in words if word not in _ABOUT] != who
    ):
        return False
    # The two cases of a pair have one period, so one formula.
    formula = next(
        (
            sc._rule_formula_text_for_case(rules[witness.rule_name], case)
            for case in cases
            if id(case) in witness.case_pair_identity
        ),
        "",
    )
    given = _given_for(fact, formula)
    if given is None or not _always_reads(test, given, rules):
        return False
    read = Counter(sc._FORMULA_IDENTIFIER.findall(formula))
    elsewhere = read - Counter(sc._FORMULA_IDENTIFIER.findall(given))
    return read[fact] == 1 and not any(
        _names(name, test)
        for outside in elsewhere
        for name in {outside, *sc._rule_transitive_read_names(outside, rules)}
    )


def reread(branch, found, candidates, *, source_text, rules, asserted, numbers):
    """The pairs that count for a clause with an "as if", from those that count now.

    ``candidates`` are all pairs of the rules that the clause may concern.
    """
    clause = sc._strip_source_clause_marker(branch.text)
    spans = _as_if_spans(clause)
    if not spans:
        return found
    stated = _stated_condition(clause, spans, numbers)
    if stated is not None:
        return {
            witness for witness in found if _is_about(stated, witness, rules, numbers)
        }
    result = _result_for(branch, source_text)
    if result is None:
        return found
    return found | {
        witness
        for witness in candidates
        if _gives_the_result(
            witness, *result, rules, asserted.get(witness.rule_name, ())
        )
    }


def feedback(branches, source_text):
    """What a clause of the one form asks for, to end the finding with."""
    said = {}
    for branch in branches:
        result = _result_for(branch, source_text)
        if result is not None:
            who, test = map("_".join, result)
            said[branch] = (
                f' The words after "as if" say how the result is worked out. Switch a '
                f"fact named `{who}`, ask for it alone (`if {who}:`), and let every "
                f"result given then, and no other, read a name that holds `{test}`."
            )
    return said
