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
# The one form in which the law itself says whom the rate is for: a paragraph that says
# nothing else. Other words could add a condition or say the opposite ("the usual rate
# instead of the rate as if ...").
_FORM = re.compile(
    rf"{_OPENS}(?P<paragraph>{_FOR}\s+an?\s+(?P<who>[^\s;:.—][^;:.—]*),\s+"
    r"at\s+the\s+(?:[a-z]+\s+){0,3}rate"
    rf"(?:\s+(?:(?:set\s+out|specified)\s+)?in\s+{_PLACE})?"
    rf",?\s+as\s+if\s+(?P<test>{_NAMED})\s+appl(?:ied|ies)"
    rf"(?:\s+to\s+that\s+rate)?(?:\s+instead\s+of\s+(?P<other>{_NAMED}))?)",
    re.I,
)
# Up to the end of the sentence, only the paragraphs beside it may follow: "; or (c) for
# any other person, 40".
_OTHERS = re.compile(
    rf"(?:\s*+[;:]\s*{_MARK}(?:{_FOR}|in\s+any\s+other\s+case)\b[^,;:.—]*+,"
    r"(?:[^;:.—]|\.(?!\s))*+)*+\s*+[.,;:]?+\s*+(?:and|or)?+\s*+",
    re.I,
)
# Whom the sentence is about: "(a) for a single person without a child,", "a person who is
# not a beneficiary".
_WHOM = re.compile(rf"{_OPENS}{_FOR}\b[^,;:]*,|\bwho\s+\w+\s+not\b", re.I)
_GIVES_NOTHING = re.compile(r"\b(?:nothing|nil|exempt|waiv|ceas)", re.I)
# "Mr. Smith" doesn't end a sentence, so only a full stop at the end of a line does.
_SENTENCE_END = re.compile(r"\.(?=\s*\n)")
# A name may add these to the words for whom the rate is: `applicant_is_sole_parent`.
_ABOUT = _LEFT_OUT_WORDS | {"is", "person", "applicant"}
_NO_AMOUNT = sc._NON_NUMERIC_INPUT_DTYPES | sc._INTEGER_NUMERIC_DTYPES


class _Form(NamedTuple):
    """One such paragraph: its parts as names, its sentence and the text around."""

    who: str
    test: str
    other: str
    sentence: str
    around: tuple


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
    who, test = _name(match["who"], _ABOUT), _name(match["test"])
    if (
        _OTHERS.fullmatch(others) is None
        or sc._states_negative_effect(given)
        or _GIVES_NOTHING.search(given)
        or not who
        # A second paragraph with the test gives the rate to somebody else too.
        or _times(_name(opening + rest, ()), test) != 1
    ):
        return None
    return _Form(
        who,
        test,
        _name(match["other"]),
        sc._collapse_text(opening + rest),
        (
            sc._collapse_text(before.removesuffix(opening)),
            sc._collapse_text(after.removeprefix(rest)),
        ),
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


def _given_for(fact, formula):
    """What the formula gives when an "if" asks for the fact alone and finds it.

    Nothing is added to the result or taken from it outside the "if".
    """
    node = sc._first_formula_branch_node(formula)
    if (
        node is None
        or node.kind != "if"
        or not sc._formula_branch_spans_expression(formula, node)
    ):
        return None
    if fact in node.selectors:
        return node.choices[node.selectors.index(fact)]
    return next(filter(None, (_given_for(fact, text) for text in node.choices)), None)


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
        if _holds(name, test) and not sc._selector_identifier_negation_count(name):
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
    given = _given_for(fact, formula)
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


def _quotes(rule, form, citation):
    """The proof quotes some of the sentence, or words that stand nowhere around it."""
    return any(
        path.strip("/").lower() == citation.strip("/").lower()
        and (
            (text := sc._collapse_text(excerpt)) in form.sentence
            or not any(text in part for part in form.around)
        )
        for path, excerpt in sc._rule_formula_source_excerpts(rule)
    )


def _changes(name, pair, rules):
    """The two cases state different results for this rule."""
    return len(pair) == 2 and sc._exception_effect_changes(
        *(
            sc._test_case_asserted_output_value(case, name, principal_rules=rules)
            for case in pair
        )
    )


def _is_the_rate(name, fact, pair, form, citation, rules, reads):
    """The rule gives an amount, and the rest of the module takes the rate from it.

    An amount that is worked out from it, in each of its versions, changes in the pair
    too and doesn't ask for the fact again. No amount gets one of the two tests past this
    rule: "level 1 plus level 3 less this one" would turn it round. Every other amount
    from the sentence is read by this rule or enters one result with it.
    """
    amounts = {
        other: _read([other], reads)
        for other, rule in rules.items()
        if str(rule.get("dtype") or "text").lower() not in _NO_AMOUNT
    }
    if name not in amounts:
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
        elif _quotes(rules[other], form, citation) and not any(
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
        and _words(
            _name(
                sc._normalized_selector_name(witness.selector_name).replace("_", " "),
                _ABOUT,
            )
        )
        == _words(form.who)
        and all(
            _gives_it_to(witness.selector_name, form, formula, rules, reads)
            for formula in _formulas(rules[witness.rule_name])
        )
        and _is_the_rate(
            witness.rule_name,
            witness.selector_name,
            [cases[key] for key in witness.case_pair_identity if key in cases],
            form,
            citation,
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
                f"and with nothing around that `if`, in each of its versions. Each result "
                f"that it then gives, and no other, reads a name that holds `{test}` and "
                f"no word such as `not` or `without`"
                f"{f'; none of these results reads one that holds `{other}`' if other else ''}"
                f". No other amount reads such a name, unless this rule reads that "
                f"amount. An amount that is worked out from this rule doesn't ask for "
                f"`{fact}` again, and both cases of the pair assert it, with different "
                f"values. Every other amount from that sentence of the law is worked out "
                f"with this one."
            )
    return said
