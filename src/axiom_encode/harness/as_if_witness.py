"""Count a pair on whom an "as if" rate is for.

In "for a sole parent, at the maximum rate as if Income Test 3 applied", being a sole
parent is the condition. "As if" says how the rate is worked out, not when. The check for
paired cases takes its "if" for the condition word, so it asks for a pair about Income
Test 3. This adds one answer: in a paragraph of that one form, a pair on the sole parent
counts too, when the names in the module show that sole parents get the Income Test 3
rate and that nobody else does. Every pair that counted before still counts.
"""

import re
import unicodedata
from collections import Counter
from dataclasses import replace
from typing import NamedTuple

from . import source_completeness as sc
from .marked_list_witness import _LEFT_OUT_WORDS, _word_list

# "Item 1(ba) or (c) of Schedule 9", "Part 1 of Schedule 4 of the Act".
_UNIT = r"(?:item|clause|part|schedule)s?\s+"
_LABEL = r"(?:\d[\w()]*|\(\w+\))"
_PLACE = (
    rf"{_UNIT}{_LABEL}(?:\s+(?:(?:and|or)\s+(?:{_UNIT})?|of\s+{_UNIT}){_LABEL})*"
    r"(?:\s+(?:of|to)\s+the\s+Act)?"
)
# "Income Test 3", "section 5".
_NAMED = r"(?:[a-z]+\s+){1,4}\d+[a-z]*"
# A paragraph opens the clause or follows "—", ":" or ";". Its label may stand before it:
# "(b)", or "b" on its own line.
_MARK = (
    r"(?:(?:and|or)\s+)?(?:(?:\(\w{1,4}\)|(?:[a-z]{1,2}|[ivx]+|\d+[a-z]*)[ \t]*\n)\s*)?"
)
_OPENS = rf"(?:\A|[;:—])\s*{_MARK}"
_FOR = r"(?:for|in\s+the\s+case\s+of)"
# "At the maximum rate in Part 1", but not "at the same rate" or "at the half of that rate".
_AT_THE_RATE = (
    r"at\s+the\s+(?:(?!(?:same|of)\b)[a-z]+\s+){0,3}rate"
    rf"(?:\s+(?:(?:set\s+out|specified)\s+)?in\s+{_PLACE})?"
)
# A paragraph beside it: "for a single person without a child, at the maximum rate in Part
# 1", "in any other case, 40". Any other word could take some of the people out ("aged
# under 20"), limit the rate ("for a further period") or change it for all of them (",
# reduced in each case by 10").
_NOT_JUST_PEOPLE = (
    r"(?:who|whose|that|which|with|aged|under|over|such|in|of|from|at|on|to|or|and"
    r"|during|while|receiving|living|abroad|stay|absence|case|purpose"
    r"|(?:period|day|night|week|fortnight|month|quarter|term|winter|summer|year)s?)\b"
)
_BESIDE = (
    rf"(?:{_FOR}\s+(?:an?|any|one)\s+(?P<who>(?!{_NOT_JUST_PEOPLE})[^\W\d]+"
    rf"(?:\s+(?!{_NOT_JUST_PEOPLE})[^\W\d]+)*+)"
    rf"|in\s+any\s+other\s+case),\s+(?:{_AT_THE_RATE}|\$?\d(?:[\d,.]*\d)?+)\s*"
)
_PARAGRAPH = re.compile(rf"{_OPENS}(?:{_FOR}|in\s+any\s+other\s+case)\b", re.I)
_FIRST = re.compile(_OPENS + _BESIDE, re.I)
_NEXT = re.compile(rf"\s*[;:]\s*{_MARK}{_BESIDE}", re.I)
# The words before the first paragraph have no paragraph of another form: "(a) in winter,
# 10; or".
_LEAD = re.compile(rf"[^;:—]*(?:[:—]\s*{_MARK})?", re.I)
# What may stand between the last paragraph and the form, and after the last one.
_UP_TO_IT = re.compile(rf"[;:]\s*{_MARK}", re.I)
_END = re.compile(r"\s*[.,;:]?\s*(?:and|or)?\s*", re.I)
# The one form in which the law itself says whom the rate is for: a paragraph that says
# nothing else. Other words could add a condition or say the opposite ("the usual rate
# instead of the rate as if ...").
_FORM = re.compile(
    rf"{_OPENS}(?P<paragraph>{_FOR}\s+an?\s+(?P<who>[^\s;:.—][^;:.—]*),\s+"
    rf"{_AT_THE_RATE},?\s+as\s+if\s+(?P<test>{_NAMED})\s+appl(?:ied|ies)"
    rf"(?:\s+to\s+that\s+rate)?(?:\s+instead\s+of\s+(?P<other>{_NAMED}))?)",
    re.I,
)
# Whom the sentence is about: "(a) for a single person without a child,", "a person who is
# not a beneficiary".
_WHOM = re.compile(rf"{_OPENS}{_FOR}\b[^,;:]*,|\bwho\s+\w+\s+not\b", re.I)
_GIVES_NOTHING = re.compile(
    r"\b(?:nothing|nobody|none|nil|zero|exempt|waiv|ceas|stop|withdr|cancel|abolish"
    # A sum of paragraphs gives more than this one.
    r"|total|sum|aggregate)",
    re.I,
)
# "Mr. Smith" doesn't end a sentence, so only a full stop at the end of a line does.
_SENTENCE_END = re.compile(r"\.(?=\s*\n)")
# A name may add these to the words for whom the rate is: `applicant_is_sole_parent`.
_ABOUT = _LEFT_OUT_WORDS | {"is", "person", "applicant"}
# `rate_before_income_test_3` is not the rate under the test, as "not" would say too.
_TURNS_AWAY = {
    "before",
    "excluding",
    "ignoring",
    "except",
    "exempt",
    "other",
    "instead",
    "pre",
    "prior",
    "outside",
    "less",
    "unabated",
    "disregarded",
}


class _Form(NamedTuple):
    """One such paragraph: its parts as names, and whom those before it are for."""

    who: str
    test: str
    other: str
    before: tuple


def _name(text, left_out=_LEFT_OUT_WORDS):
    """The words of the text as a name: "a whānau carer" is `whanau_carer`."""
    text = re.sub(r"['’]s\b", "", text or "")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    words = re.findall(r"[a-z0-9]+", text.lower())
    return "_".join(word for word in words if word not in left_out)


def _words(name):
    return _word_list(name.replace("_", " "))


def _times(name, wanted):
    """How often the name has all these words in a row, a number included."""
    words, wanted = _words(name), _words(wanted)
    return sum(words[at : at + len(wanted)] == wanted for at in range(len(words)))


def _people(text, at, following, end):
    """For whom each of these paragraphs is, or None if one has another form."""
    found, match = [], following.match(text, at)
    while match:
        if match["who"]:
            found.append(_words(_name(match["who"], _ABOUT)))
        at = match.end()
        match = _NEXT.match(text, at)
    # "For any person" is for the same people too.
    return found if end.fullmatch(text, at) and all(found) else None


def _form(branch, source_text, citation):
    match = _FORM.search(branch.text)
    if (
        match is None
        # The "if" of the "as if" is the only condition word of the clause.
        or len(sc._source_exception_or_applicability_matches(branch.text)) != 1
        # A Canadian clause about where somebody lives has a check of its own.
        or citation.startswith("ca/")
        and sc._is_residence_applicability_candidate(branch.text)
    ):
        return None
    start = match.start("paragraph")
    before = source_text[: branch.start] + branch.text[:start]
    after = branch.text[start:] + source_text[branch.end :]
    opening, rest = _SENTENCE_END.split(before)[-1], _SENTENCE_END.split(after)[0]
    others = rest.removeprefix(match["paragraph"])
    # "No benefit is payable— (a) for ..." says that the rate is not given.
    given = _WHOM.sub("", opening + others)
    first = _PARAGRAPH.search(opening)
    before_it = _people(opening, first.start(), _FIRST, _UP_TO_IT) if first else []
    lead = opening[: first.start()] if first else opening
    after_it = _people(others, 0, _NEXT, _END)
    who, test = _name(match["who"], _ABOUT), _name(match["test"])
    if (
        _LEAD.fullmatch(lead) is None
        or before_it is None
        or after_it is None
        or sc._states_negative_effect(given)
        or _GIVES_NOTHING.search(given)
        or not who
        # "(b) for a young parent, ..." could take some of them out.
        or _times(_name(opening + rest, _ABOUT), who) != 1
        or any(set(_words(who)) & set(words) for words in before_it + after_it)
        # A second paragraph with the test gives the rate to somebody else too.
        or _times(_name(opening + rest, ()), test) != 1
    ):
        return None
    return _Form(
        who,
        test,
        _name(match["other"]),
        tuple(before_it),
    )


def _holds(name, wanted):
    return bool(wanted) and _times(name, wanted) > 0


def _formulas(rule):
    return [
        sc._mask_formula_comments(str(version.get("formula") or ""))
        for version in (rule or {}).get("versions") or ()
        if isinstance(version, dict)
    ]


def _read(names, reads, stop=None):
    """These names and all that their rules read, without looking into ``stop``."""
    seen, pending = set(), list(names)
    while pending:
        name = pending.pop()
        if name not in seen and name != stop:
            seen.add(name)
            pending += reads.get(name, ())
    return seen


def _named_words(selector):
    """The words of a fact's name, without those that a name may add."""
    name = sc._normalized_selector_name(selector).replace("_", " ")
    return _words(_name(name, _ABOUT))


def _given_for(fact, formula, before):
    """What the formula gives when an "if" asks for the fact alone and finds it.

    Nothing is added to the result or taken from it outside the "if". Before the fact it
    asks only for the people of an earlier paragraph of the sentence.
    """
    node = sc._first_formula_branch_node(formula)
    if (
        node is None
        or node.kind != "if"
        or not sc._formula_branch_spans_expression(formula, node)
    ):
        return None
    for selector, choice in zip(node.selectors, node.choices):
        if selector == fact:
            return choice
        if not selector.isidentifier() or _named_words(selector) not in before:
            return None
    return _given_for(fact, node.choices[-1], before)


def _always_reads(test, formula, rules, known):
    """Every result of the formula reads the test's name, if need be through a rule."""
    node = sc._first_formula_branch_node(formula)
    if node is not None:
        rest = formula[: node.start] + formula[node.end :]
        return _always_reads(test, rest, rules, known) or all(
            _always_reads(test, choice, rules, known) for choice in node.choices
        )
    for name in sc._formula_read_names(formula):
        # `level_without_income_test_3` says the opposite.
        if (
            _holds(name, test)
            and not sc._selector_identifier_negation_count(name)
            and _TURNS_AWAY.isdisjoint(name.lower().split("_"))
        ):
            return True
        if name not in known:
            known[name] = False
            formulas = _formulas(rules.get(name))
            known[name] = bool(formulas) and all(
                _always_reads(test, text, rules, known) for text in formulas
            )
        if known[name]:
            return True
    return False


def _gives_it_to(fact, form, formula, rules, reads):
    """The formula gives the rate of the form when the fact is true, and only then."""
    given = _given_for(fact, formula, form.before)
    if given is None or not _always_reads(form.test, given, rules, {}):
        return False
    read = Counter(sc._FORMULA_IDENTIFIER.findall(formula))
    given_names = Counter(sc._FORMULA_IDENTIFIER.findall(given))
    return (
        # It asks for the fact once, and no rule that it reads asks again.
        read.pop(fact) == 1
        and fact not in _read(read, reads)
        and not any(_holds(name, form.other) for name in _read(given_names, reads))
        and not any(
            _holds(name, form.test) for name in _read(read - given_names, reads)
        )
    )


def _changes(name, pair, rules):
    """The two cases state different results for this rule."""
    return len(pair) == 2 and sc._exception_effect_changes(
        *(
            sc._test_case_asserted_output_value(case, name, principal_rules=rules)
            for case in pair
        )
    )


def _is_the_rate(name, fact, pair, form, rules, reads):
    """The rule gives an amount, and the rest of the module takes the rate from it.

    An amount that is worked out from it, in each of its versions, changes in the pair
    too and doesn't ask for the fact again. No amount gets one of the two tests past this
    rule: "level 1 plus level 3 less this one" would turn it round. Every other amount is
    read by this rule or enters one result with it: a supplement that doesn't would not
    use the rate at all.
    """
    dtypes = {
        other: str(rule.get("dtype") or "").lower() for other, rule in rules.items()
    }
    amounts = {
        other: _read([other], reads)
        for other, dtype in dtypes.items()
        if dtype not in sc._NON_NUMERIC_INPUT_DTYPES
    }
    if name not in amounts or dtypes[name] in {"", *sc._INTEGER_NUMERIC_DTYPES}:
        return False
    # What this rule reads is judged with it.
    for other in amounts.keys() - amounts[name]:
        past = _read([other], reads, stop=name)
        if any(_holds(one, form.test) or _holds(one, form.other) for one in past):
            return False
        if name in amounts[other]:
            if (
                fact in past
                or not _changes(other, pair, rules)
                or not all(
                    name in _read(sc._FORMULA_IDENTIFIER.findall(formula), reads)
                    for formula in _formulas(rules[other])
                )
            ):
                return False
        elif dtypes[other] != "count" and not any(
            {name, other} <= names for names in amounts.values()
        ):
            return False
    return True


def witnesses(branch, candidates, *, source_text, citation, rules, asserted):
    """The candidates that show whom the rate is for.

    The mark lets them add a match, but never take a pair from another condition.
    """
    form = _form(branch, source_text, citation)
    if form is None:
        return set()
    reads = {
        name: set(sc._FORMULA_IDENTIFIER.findall("\n".join(_formulas(rule))))
        for name, rule in rules.items()
    }
    cases = {id(case): case for found in asserted.values() for case in found}
    return {
        replace(witness, one_version=True)
        for witness in candidates
        if witness.active_value
        and _named_words(witness.selector_name) == _words(form.who)
        and all(
            _gives_it_to(witness.selector_name, form, formula, rules, reads)
            for formula in _formulas(rules[witness.rule_name])
        )
        and _is_the_rate(
            witness.rule_name,
            witness.selector_name,
            [cases[key] for key in witness.case_pair_identity if key in cases],
            form,
            rules,
            reads,
        )
    }


def feedback(branches, source_text, citation):
    """What a clause of the one form asks for, to end the finding with."""
    said = {}
    for branch in branches:
        form = _form(branch, source_text, citation)
        if form is not None:
            fact, test, other = f"is_{form.who}", form.test, form.other
            said[branch] = (
                f' The words after "as if" say how the rate is worked out. Let one rule '
                f"for an amount ask for a fact named `{fact}` alone (`if {fact}:`), once "
                f"and with nothing around that `if`, in each of its versions. Before it, the "
                f"rule may ask only for the people of an earlier paragraph. Each result "
                f"that it then gives, and no other, reads a name that holds `{test}` and "
                f"no word such as `not` or `without`"
                f"{f'; none of these results reads one that holds `{other}`' if other else ''}"
                f". No other amount reads such a name, unless this rule reads that "
                f"amount. An amount that is worked out from this rule doesn't ask for "
                f"`{fact}` again, and both cases of the pair assert it, with different "
                f"values. Every other amount of the module is worked out with this one."
            )
    return said
