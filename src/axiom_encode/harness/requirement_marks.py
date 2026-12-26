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

``puts_out`` names whom a failed test puts out: the whole ``household`` or one
``person``. ``quote`` is the sentence of the module's own page that says so.

The encoder writes the mark (``REQUIREMENT_MARK_PROTOCOL`` in
``prompts/encoder.py``). The rules engine reads over a rule's ``metadata``, so
a mark changes no result. :func:`find_requirement_mark_issues` checks what can
be checked without a reader:

* the mark has its three fields and no other;
* ``benefit`` is one of :data:`BENEFITS`;
* the rule is a yes/no rule (``kind: derived``, ``dtype: Judgment``) about the
  entity that it puts out;
* ``quote`` stands word for word on the page, by the test that proof excerpts
  pass.

It never asks for a mark. Whether a sentence states a requirement, whether the
rule holds for whoever passes, and whether a mark is missing are questions for
a reader: the reviewer (``GENERALIST_REVIEWER_PROMPT``) and the
statutory-fidelity referee (``judges/statutory_fidelity.py``) are asked.

``requirement: null`` is no mark. A repair writes it to take a mark away,
because leaving the mark out keeps it (:func:`keep_requirement_marks`).
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import yaml

from axiom_encode.checks import (
    Check,
    IssueSubject,
    ValidationIssue,
    declare_check,
)

from .proof_validator import align_proof_excerpt, source_contains_proof_evidence

#: The rule ``metadata`` key that holds the mark.
MARK_KEY = "requirement"
#: The benefits that a mark can name. A closed list: a program joins the marks
#: of one benefit, so a second spelling of a name would drop a test.
BENEFITS = ("snap",)
#: Whom a failed test puts out, and the entity of the rule that says so.
PUTS_OUT_ENTITY = {"household": "Household", "person": "Person"}
FIELDS = ("benefit", "puts_out", "quote")

_SITE = "axiom_encode/harness/requirement_marks.py:find_requirement_mark_issues"
_CATEGORY = "rulespec:requirement-mark"
_WHY = (
    "A program joins the marked rules and answers no when one of them fails. "
    "A wrong mark refuses a household or a person that the law lets in."
)
# A mark that a repair merely leaves out is kept, so the message names `null`.
_NONE = f"write `{MARK_KEY}: null` if the page states no such requirement"
_REMOVE = (
    "If the page states no requirement for the benefit, write "
    f"`{MARK_KEY}: null`: a repair that only leaves the mark out keeps it."
)

CHECK_SHAPE = declare_check(
    f"{_CATEGORY}/shape",
    title="A requirement mark is not written in its one form",
    requires=(
        "`metadata.requirement` is one mapping with exactly `benefit`, "
        "`puts_out` (`household` or `person`) and `quote`."
    ),
    why=_WHY,
    fix=(
        "Write the mark as `requirement:` with the three keys `benefit`, "
        "`puts_out` and `quote`, each a text, and `puts_out` as `household` or "
        "`person`. One rule takes one mark; a second requirement is a second "
        "rule. " + _REMOVE
    ),
    cause="encoder_output",
    gate="ci",
    site=_SITE,
)
CHECK_BENEFIT = declare_check(
    f"{_CATEGORY}/benefit",
    title="A requirement mark names an unknown benefit",
    requires="`metadata.requirement.benefit` is one of: "
    + ", ".join(f"`{name}`" for name in BENEFITS)
    + ".",
    why=_WHY,
    fix=(
        "Write the benefit as the list spells it. A requirement for any other "
        "benefit takes no mark. " + _REMOVE
    ),
    cause="encoder_output",
    gate="ci",
    site=_SITE,
)
CHECK_RULE = declare_check(
    f"{_CATEGORY}/rule",
    title="A requirement mark stands on a rule that can't put anybody out",
    requires=(
        "A marked rule is `kind: derived` with `dtype: Judgment`, and its "
        "`entity` is the one that the mark puts out: `Household` for "
        "`puts_out: household`, `Person` for `puts_out: person`."
    ),
    why=_WHY,
    fix=(
        "Move the mark to the yes/no rule that holds for whoever passes the "
        "test; write that rule if there is none. Make `puts_out` and the "
        "rule's `entity` agree with the sentence. " + _REMOVE
    ),
    cause="encoder_output",
    gate="ci",
    site=_SITE,
)
CHECK_QUOTE = declare_check(
    f"{_CATEGORY}/quote",
    title="The quote of a requirement mark is not on the page",
    requires=(
        "`metadata.requirement.quote` stands word for word in the text of the "
        "module's own `corpus_citation_path`."
    ),
    why=_WHY,
    fix=(
        "Copy the sentence that states the requirement word for word from this "
        "page, without an ellipsis. A requirement that only another page "
        "states takes no mark here. " + _REMOVE
    ),
    cause="encoder_output",
    gate="ci",
    site=_SITE,
)


def requirement_mark(rule: Any) -> Any:
    """What a rule holds under ``metadata.requirement``, or ``None``."""
    metadata = rule.get("metadata") if isinstance(rule, Mapping) else None
    return metadata.get(MARK_KEY) if isinstance(metadata, Mapping) else None


def _shape_problem(metadata: Mapping[Any, Any]) -> tuple[str, str] | None:
    """What is wrong with the form of a mark, and what stands there."""
    if "requirements" in metadata:
        return "is written under `requirements`, which nothing reads", "requirements"
    mark = metadata[MARK_KEY]
    if not isinstance(mark, Mapping):
        return "is not a mapping", type(mark).__name__
    missing = [name for name in FIELDS if name not in mark]
    unknown = sorted(str(key) for key in mark if key not in FIELDS)
    if missing or unknown:
        return (
            "has "
            + " and ".join(
                f"{label} {', '.join(f'`{name}`' for name in names)}"
                for label, names in (("no", missing), ("the unknown key", unknown))
                if names
            ),
            ", ".join(map(str, mark)) or "nothing",
        )
    for name in FIELDS:
        if not isinstance(mark[name], str) or not mark[name].strip():
            return f"has a `{name}` that is not a text", repr(mark[name])[:80]
    if mark["puts_out"] not in PUTS_OUT_ENTITY:
        return (
            f"puts out `{mark['puts_out']}`, not `household` or `person`",
            mark["puts_out"][:80],
        )
    return None


def _mark_issues(
    rule: Mapping[Any, Any],
    metadata: Mapping[Any, Any],
    *,
    index: int,
    source_text: str | None,
    module: str | None,
) -> Iterator[ValidationIssue]:
    name = str(rule.get("name") or "?")

    def issue(
        check: Check, message: str, *, expected: str, found: str, key: str = ""
    ) -> ValidationIssue:
        return ValidationIssue(
            f"[{_CATEGORY}] The requirement mark of rule `{name}` {message}",
            check=check,
            subject=IssueSubject(
                module=module,
                rule=name,
                field=f"rules[{index}].metadata.{MARK_KEY}{key}",
            ),
            expected=expected,
            found=found,
        )

    problem = _shape_problem(metadata)
    if problem is not None:
        yield issue(
            CHECK_SHAPE,
            f"{problem[0]}. Write `requirement:` with `benefit`, `puts_out` "
            f"(`household` or `person`) and `quote`, or {_NONE}.",
            expected="one mapping with benefit, puts_out and quote",
            found=problem[1],
        )
        return
    mark = metadata[MARK_KEY]
    if mark["benefit"] not in BENEFITS:
        yield issue(
            CHECK_BENEFIT,
            f"names the benefit `{mark['benefit'][:80]}`. Known: "
            + ", ".join(f"`{known}`" for known in BENEFITS)
            + f". Write the known name, or {_NONE}.",
            expected=", ".join(BENEFITS),
            found=mark["benefit"][:80],
            key=".benefit",
        )
    whom = mark["puts_out"]
    expected = f"kind derived, dtype Judgment, entity {PUTS_OUT_ENTITY[whom]}"
    found = ", ".join(
        f"{key} {str(rule.get(key) or 'none')[:80]}"
        for key in ("kind", "dtype", "entity")
    )
    if found != expected:
        yield issue(
            CHECK_RULE,
            f"puts out a {whom}, but the rule is: {found}. Put the mark on the "
            f"yes/no rule about the {whom} that holds for whoever passes "
            f"({expected}), correct `puts_out`, or {_NONE}.",
            expected=expected,
            found=found,
            key=".puts_out",
        )
    if source_text is None:
        yield issue(
            CHECK_QUOTE,
            "can't be confirmed: the text of the module's page is not available "
            f"here. Name the page in `module.source_verification`, or {_NONE}.",
            expected="a sentence of the module's page, word for word",
            found="no page text",
            key=".quote",
        )
    elif not source_contains_proof_evidence(
        source_text=source_text, evidence_text=mark["quote"]
    ):
        printed = align_proof_excerpt(source_text=source_text, excerpt=mark["quote"])
        yield issue(
            CHECK_QUOTE,
            "quotes words that don't stand on this page. Copy the sentence that "
            f"states the requirement word for word from the page, or {_NONE}."
            + (f' The page prints: "{printed}"' if printed else ""),
            expected="a sentence of the module's page, word for word",
            found=mark["quote"][:200],
            key=".quote",
        )


def find_requirement_mark_issues(
    content: str, *, source_text: str | None, module: str | None = None
) -> list[ValidationIssue]:
    """One issue for each thing that is wrong with a requirement mark.

    ``source_text`` is the text of the module's own page. Without it no quote
    can be confirmed, so every mark is refused. A document that does not parse
    or is no ``rulespec/v1`` mapping gives no issue: other steps report it. A
    rule without a mark gives no issue either; no check asks for one.
    """
    try:
        payload = yaml.safe_load(content)
    except (yaml.YAMLError, ValueError, RecursionError):
        return []
    if not isinstance(payload, dict) or payload.get("format") != "rulespec/v1":
        return []
    rules = payload.get("rules")
    issues: list[ValidationIssue] = []
    for index, rule in enumerate(rules if isinstance(rules, list) else ()):
        metadata = rule.get("metadata") if isinstance(rule, dict) else None
        if isinstance(metadata, dict) and (
            metadata.get(MARK_KEY) is not None or "requirements" in metadata
        ):
            issues.extend(
                _mark_issues(
                    rule,
                    metadata,
                    index=index,
                    source_text=source_text,
                    module=module,
                )
            )
    return issues


def keep_requirement_marks(rules: Iterable[Any], earlier: Any) -> list[str]:
    """Keep the marks of the rules that a repair sends again without them.

    A repair that sends a rule again replaces the earlier rule whole. A mark
    that it leaves out would be lost without a word, and the program would
    then lack a test. So the earlier mark comes back; ``requirement: null``
    takes it away. ``rules`` are changed in place. Returns one label for each
    mark that came back (``requirement:<rule>``) or was taken away
    (``removed_requirement:<rule>``).
    """
    marks = {
        rule["name"]: mark
        for rule in (earlier if isinstance(earlier, list) else ())
        if isinstance(rule, dict)
        and isinstance(rule.get("name"), str)
        and (mark := requirement_mark(rule)) is not None
    }
    labels: list[str] = []
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        name = rule.get("name")
        metadata = rule.get("metadata")
        if isinstance(metadata, dict) and MARK_KEY in metadata:
            if metadata[MARK_KEY] is None:
                del metadata[MARK_KEY]
                if name in marks:
                    labels.append(f"removed_requirement:{name}")
        elif name in marks and (metadata is None or isinstance(metadata, dict)):
            rule["metadata"] = {
                **(metadata or {}),
                MARK_KEY: copy.deepcopy(marks[name]),
            }
            labels.append(f"requirement:{name}")
    return labels
