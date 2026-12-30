"""The amounts and ages of the people in a labelled worked example.

A manual shows how a rule works on one made-up case: ``Example: Ms. C reports
rent of $175 per month.`` The amount belongs to Ms. C; it is no value of the
rule. Complete-source numeric recall would ask the module to name it. This rule
reads an amount or an age as a fact of the example when all of this holds:

1. The example has its printed label with a mark (``Example:``, ``EXAMPLE 2 -``),
   where a line or a sentence opens, and a sentence of the unit stands before the
   first label: a unit that opens with its example states no rule beside it.
2. The number stands in the example's own text: the rest of the paragraph of the
   label, up to the next label, note, exception, bullet or list mark.
3. The first sentence of that text names the case: a person or a household, with
   an article, a title, or a letter behind ``Household``.
4. The number is an amount in dollars or the age of a person. A count, a time
   span, an ordinal, a percent and a date keep their demand.
5. The sentence that first gives the number holds no word of a rule (``limit``,
   ``must``, ``deduction``, ``more than``). This list only narrows the release: a
   word on it keeps the demand. Behind that sentence the same amount is the same
   fact, up to the end of the example.
6. The number does not first come up as the second part of a calculation
   (``$7,050 – $4,650``, ``the market value less $4,650``): the case has its own
   amounts before it calculates, so such a number can be the rule's.

A number that fails 5 or 6 in one example keeps its demand in every example of the
unit.

Only the place in the example is discharged. The same number in the text of the
rule keeps its demand.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

RULE_WORKED_EXAMPLE_FACT = "worked-example/amount-or-age-of-the-case"

#: The registered rule and what it proves.
WORKED_EXAMPLE_RULES = {
    RULE_WORKED_EXAMPLE_FACT: "an amount or an age of the case in a labelled example",
}

_Span = tuple[int, int]

_LABEL = re.compile(
    r"(?:(?<=\n)|(?<=\A)|(?<=[.;:)?!][ ])|(?<=[.;:)?!][ ]{2}))(?:[-•*][ ])?"
    r"(?:EXAMPLE|Example)(?:[ ]?#?[0-9]{1,2}|[ ][A-Z])?[ ]?(?:[:–—]|-(?=[ ]))[ ]?"
)
_REGION_ENDS = re.compile(
    r"\n[ \t]*\r?\n"
    r"|(?<=[.;:)?!”\"])[ ]+(?=(?:NOTE|Note|EXCEPTION|Exception)S?\b|\(?[0-9]{1,2}[.)][ ]"
    r"|\(?[a-zA-Z][.)][ ]|[•●▪])"
    r"|\n(?=[ \t]*(?:(?:NOTE|Note|EXCEPTION|Exception)S?\b|\(?[0-9]{1,2}[.)][ ]|[•●▪-][ ]))"
)
_PEOPLE = (
    r"(?:individual|household|EDG|customer|client|recipient|applicant|person|couple|family"
    r"|farmer|unit|AG|group|member|parent|mother|father|student|child|worker|spouse|man|woman)"
)
_CASE = re.compile(
    rf"(?<![A-Za-z])(?:(?:Mr|Mrs|Ms|Miss|Dr)\.?[ ][A-Z]|Household[ ][A-Z]\b"
    rf"|(?:[Aa]n?|[Tt]he|[Tt]wo)[ ](?:[\w()/’'-]+[ ]){{0,7}}?{_PEOPLE}(?:s|’s|'s)?\b)"
)
# The first word of the example is the name of its person: `Clara applies`.
_NAME_OPENS = re.compile(
    r"\s*[A-Z][a-z]+(?:’s|'s)?[ ](?:is|has|receives|applies|applied|reports|pays|owns|earns|works|and)\b"
)
_SENTENCE = re.compile(r"(?:(?:Mr|Mrs|Ms|Dr)\.|\.(?=[0-9])|[^.;!?])+")
# Five words that end with a mark: more than a heading.
_STATEMENT = re.compile(
    r"(?:[A-Za-z][\w’'-]*[^\w.;:!?\n]+){4,}[A-Za-z][\w’'-]*[)”\"]?[.;:]"
)
_AMOUNT = re.compile(
    r"\$[ ]?(?P<amount>[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]{2})?|[0-9]+(?:\.[0-9]{2})?)"
    r"(?![0-9])"
)
_AGE = re.compile(
    r"(?<![A-Za-z])(?:\(age[ ](?P<bracket>[1-9][0-9]?)\)"
    r"|(?:[Aa]n?|[Hh]er|[Hh]is|[Tt]heir|and|the)[ ](?P<old>[1-9][0-9]?)[ -]years?[ -]old(?![A-Za-z]))"
)
# Narrows only: a sentence with one of these words can state the rule itself.
_RULE_WORD = re.compile(
    r"(?i:\b(?:must|shall|may[ ]not|limits?|maximum|minimum|least|most|no[ ]more|not[ ]more"
    r"|(?:less|more|greater|fewer|older|younger|higher|lower)[ ]than|or[ ](?:more|less|older|younger|over|under)"
    r"|exceed\w*|percent|standards?|exclusions?|exclud\w+|deduct\w*|disregard\w*|threshold"
    r"|allowances?|allow(?:s|ed|able)|require[sd]?|requirements?|within|up[ ]to|over|under|above|below"
    r"|per[ ]capita|eligib\w+|ineligib\w+|exempt\w*|poverty|rates?|caps?|ceiling|first|each|every|any)\b)|%"
)


# The number stands behind an operator or a word for one.
_OPERAND = re.compile(
    r"(?:(?<![A-Za-z])(?i:less|minus|plus|times|by|subtract(?:s|ed|ing)?|add(?:s|ed|ing)?|multipl\w+|divid\w+)"
    r"(?:[ ](?:the|a|an))?|[-–—−+*/x×÷])\s*\Z"
)


def _examples(text: str) -> Iterator[tuple[_Span, list[_Span]]]:
    """Each labelled example of a case, and its sentences."""

    labels = list(_LABEL.finditer(text))
    if not labels or _STATEMENT.search(text, 0, labels[0].start()) is None:
        return
    for index, label in enumerate(labels):
        start = label.end()
        stop = labels[index + 1].start() if index + 1 < len(labels) else len(text)
        ending = _REGION_ENDS.search(text, start, stop)
        end = ending.start() if ending else stop
        sentences = [match.span() for match in _SENTENCE.finditer(text, start, end)]
        if sentences and (
            _CASE.search(text, *sentences[0]) or _NAME_OPENS.match(text, start, end)
        ):
            yield (label.start(), end), sentences


def worked_example_fact_spans(text: str) -> Iterator[tuple[str, _Span, _Span]]:
    """The rule, the number and the example of each fact of a labelled example."""

    found: list[tuple[tuple[str, str], _Span, _Span]] = []
    refused: set[tuple[str, str]] = set()
    for example, sentences in _examples(text):
        known: set[tuple[str, str]] = set()
        for first, last in sentences:
            states_rule = _RULE_WORD.search(text, first, last) is not None
            for kind, pattern in (("amount", _AMOUNT), ("age", _AGE)):
                for match in pattern.finditer(text, first, last):
                    number = str(match.lastgroup)
                    fact = (kind, match[number].replace(",", "").removesuffix(".00"))
                    if fact not in known and (
                        states_rule
                        or _OPERAND.search(
                            text, max(first, match.start() - 24), match.start()
                        )
                    ):
                        refused.add(fact)
                    known.add(fact)
                    found.append((fact, match.span(number), example))
    for fact, span, example in found:
        if fact not in refused:
            yield RULE_WORKED_EXAMPLE_FACT, span, example
