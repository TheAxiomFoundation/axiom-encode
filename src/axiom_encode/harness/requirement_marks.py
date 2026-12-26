"""The mark that says "nobody gets this benefit without passing this test".

A page can state a requirement for a benefit: "A household must live in the
State in which it files an application." The rule that encodes it says who
passes. Nothing in the rule says that failing it means no benefit, so a tool
that joins rules into a program can't tell a requirement from a definition.
The mark says it, in the rule's own ``metadata``::

    metadata:
      requirement:
        benefit: snap
        puts_out: household
        quote: "A household must live in the State in which it files an application."

The encoder writes the mark (``REQUIREMENT_MARK_PROTOCOL`` in
``prompts/encoder.py``). :func:`find_requirement_mark_issues` refuses a finished
file whose mark is wrong in form, in its values, in the rule that it stands on, or
in a quote that isn't on the page. It can't tell whether the sentence states a
requirement, whether the quote leaves out a "No" or an exception, whether the rule
holds for whoever passes, or whether a mark is missing. A reader has to.

``requirement: null`` is no mark. A repair that sends a rule again without its mark
loses the mark.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import yaml

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check

#: The rule ``metadata`` key that holds the mark.
MARK_KEY = "requirement"
#: The benefits that a mark can name.
BENEFITS = ("snap",)
#: Whom a failed test puts out, and the entity of the rule that says so.
PUTS_OUT_ENTITY = {"household": "Household", "person": "Person"}
FIELDS = ("benefit", "puts_out", "quote")

CHECK_REQUIREMENT_MARK = declare_check(
    "rulespec:requirement-mark/invalid",
    title="A requirement mark is wrong",
    requires=(
        "`metadata.requirement` is one mapping with exactly `benefit` (`snap`), "
        "`puts_out` (`household` or `person`) and `quote`. It stands on a rule of "
        "`kind: derived` and `dtype: Judgment` about the entity that it puts out "
        "(`Household` or `Person`). The quote stands word for word in the text of "
        "the module's own `corpus_citation_path`."
    ),
    why=(
        "A program joins the marked rules and answers no when one of them fails. "
        "A wrong mark refuses a household or a person that the law lets in."
    ),
    fix=(
        "Correct what the message names. If the page states no requirement for the "
        "benefit, write `requirement: null`."
    ),
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/requirement_marks.py:find_requirement_mark_issues",
)
_NONE = f"write `{MARK_KEY}: null` if the page states no such requirement"


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _shown(value: Any) -> str:
    """A value of the file in a message: quoted, on one line, cut at 80 characters."""
    return repr(value)[:80]


def _problems(
    rule: Mapping[Any, Any], mark: Any, page: Callable[[], str | None]
) -> Iterator[str]:
    """What is wrong with a mark, each as the end of a sentence."""
    if (
        not isinstance(mark, Mapping)
        or set(mark) != set(FIELDS)
        or not all(isinstance(value, str) and value.strip() for value in mark.values())
        or mark["puts_out"] not in PUTS_OUT_ENTITY
    ):
        yield (
            "is not one mapping with exactly the texts `benefit`, `puts_out` "
            f"(`household` or `person`) and `quote`. Write it so, or {_NONE}."
        )
        return
    if mark["benefit"] not in BENEFITS:
        yield (
            f"names the benefit {_shown(mark['benefit'])}. Known: "
            + ", ".join(f"`{known}`" for known in BENEFITS)
            + f". Write the known name, or {_NONE}."
        )
    whom = mark["puts_out"]
    needed = {"kind": "derived", "dtype": "Judgment", "entity": PUTS_OUT_ENTITY[whom]}
    if any(rule.get(key) != value for key, value in needed.items()):
        yield (
            f"puts out a {whom}, but the rule is: "
            + ", ".join(f"{key} {_shown(rule.get(key))}" for key in needed)
            + f". Put the mark on the yes/no rule about the {whom} that holds for "
            "whoever passes ("
            + ", ".join(f"{key} {value}" for key, value in needed.items())
            + f"), correct `puts_out`, or {_NONE}."
        )
    if (text := page()) is None:
        yield (
            "can't be confirmed: the law release gives no text for the module's page. "
            f"Name the page in `module.source_verification`, or {_NONE}."
        )
    elif _one_line(mark["quote"]) not in _one_line(text):
        yield (
            "quotes words that don't stand on this page. Copy the whole sentence that "
            "states the requirement word for word from the page, from its first word "
            f"to its full stop, or {_NONE}."
        )


def find_requirement_mark_issues(
    content: str,
    *,
    page_text: Callable[[], str | None],
    module: str | None = None,
) -> list[ValidationIssue]:
    """One issue for each thing that is wrong with a requirement mark.

    ``page_text`` reads the module's own page from the law release. It is called
    once, and only for a mark whose form is right. A file without a mark gives no
    issue, also one that does not parse: other steps report that.
    """
    try:
        payload = yaml.safe_load(content)
    except (yaml.YAMLError, ValueError, RecursionError):
        return []
    rules = payload.get("rules") if isinstance(payload, dict) else None
    page = functools.cache(page_text)
    issues: list[ValidationIssue] = []
    for index, rule in enumerate(rules if isinstance(rules, list) else ()):
        metadata = rule.get("metadata") if isinstance(rule, dict) else None
        mark = metadata.get(MARK_KEY) if isinstance(metadata, dict) else None
        if mark is None:
            continue
        name = _one_line(str(rule.get("name") or "?"))[:80]
        issues.extend(
            ValidationIssue(
                f"[rulespec:requirement-mark] The requirement mark of rule `{name}` "
                f"{problem}",
                check=CHECK_REQUIREMENT_MARK,
                subject=IssueSubject(
                    module=module,
                    rule=name,
                    field=f"rules[{index}].metadata.{MARK_KEY}",
                ),
            )
            for problem in _problems(rule, mark, page)
        )
    return issues
