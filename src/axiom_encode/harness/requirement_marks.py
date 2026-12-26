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
``person``. ``quote`` is the whole sentence of the module's own page that says so.

The encoder writes the mark (``REQUIREMENT_MARK_PROTOCOL`` in
``prompts/encoder.py``). The rules engine reads over a rule's ``metadata``, so
a mark changes no result. :func:`find_requirement_mark_issues` checks what can
be checked without a reader:

* the mark has its three fields and no other;
* ``benefit`` is one of :data:`BENEFITS`;
* the rule is a yes/no rule (``kind: derived``, ``dtype: Judgment``) about the
  entity that it puts out;
* ``quote`` stands letter for letter and in one piece on the page that the module
  cites. White space counts as one space. The page comes from the bound law
  release, never from a caller.

It doesn't see whether the quote is the whole sentence. A "No" or an "Only"
before it or an exception behind it can be missing. So the advisory check
:data:`CHECK_CONTEXT` records what stands on both sides of each quote, and the
reviewer is asked.

It never asks for a mark. Whether a sentence states a requirement, whether the
rule holds for whoever passes, and whether a mark is missing are questions for
a reader: the reviewer (``GENERALIST_REVIEWER_PROMPT``) and the
statutory-fidelity referee (``judges/statutory_fidelity.py``) are asked. In a run
without them nobody answers.

``requirement: null`` is no mark. A repair writes it to take a mark away,
because leaving the mark out keeps it (:func:`keep_requirement_marks`).

A file with a mark has to be plain YAML (:func:`mark_yaml_problem`): a doubled key
or an alias could hide or change a mark on the way.
"""

from __future__ import annotations

import copy
import functools
import itertools
import json
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

import yaml

from axiom_encode.checks import (
    Check,
    IssueSubject,
    ValidationIssue,
    declare_check,
)

from .unique_key_yaml import safe_load_unique_keys_with_position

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
        "Copy the whole sentence that states the requirement word for word from "
        "this page, from its first word to its full stop, without an ellipsis. A "
        "requirement that only another page states takes no mark here. " + _REMOVE
    ),
    cause="encoder_output",
    gate="ci",
    site=_SITE,
)
CHECK_CONTEXT = declare_check(
    f"{_CATEGORY}/context",
    title="What stands around the quote of a requirement mark",
    requires=(
        'No word that changes the requirement, such as a "No", an "Only" or an '
        "exception, stands beside the quote and is missing from it."
    ),
    why=(
        "The validator only looks whether the quote stands on the page. It writes "
        "this for every mark, right or wrong, so that a reader sees the page's own "
        "words on both sides."
    ),
    fix="Quote the sentence with the words that change it, and encode them.",
    cause="encoder_output",
    gate="ci",
    site=_SITE,
    enforcement="advisory",
)

#: What the reader gets of the page: characters on each side, and places.
CONTEXT_CHARS = 300
MAX_PLACES = 3


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _shown(value: Any) -> str:
    """A value of a model in a message: on one line, cut at 80 characters."""
    text = str(value)
    return (text if text == _one_line(text) else json.dumps(text))[:80]


# --- reading a file with a mark -------------------------------------------------


def _under(node: Any, key: str) -> list[yaml.Node]:
    """All values under ``key``, also doubled ones and those of a merge key."""
    found: list[yaml.Node] = []
    pending, seen = [node], set()
    while pending:
        node = pending.pop()
        if not isinstance(node, yaml.MappingNode) or id(node) in seen:
            continue
        seen.add(id(node))
        for name, value in node.value:
            if name.value == key:
                found.append(value)
            elif name.tag == "tag:yaml.org,2002:merge":
                listed = isinstance(value, yaml.SequenceNode)
                pending.extend(value.value if listed else [value])
    return found


def holds_requirement_mark(content: str, *, unread: bool = False) -> bool:
    """Whether a rule of the file has a mark. ``requirement: null`` is none.

    Asked of the parsed nodes, where every key is spelled out and none is lost.
    With ``unread`` a file that YAML can't parse has one if it writes the key.
    """
    try:
        root = yaml.compose(content, Loader=yaml.SafeLoader)
    except (yaml.YAMLError, RecursionError, ValueError, OverflowError):
        return unread and f"{MARK_KEY}:" in content
    return any(
        mark.tag != "tag:yaml.org,2002:null"
        for rules in _under(root, "rules")
        if isinstance(rules, yaml.SequenceNode)
        for rule in rules.value
        for metadata in _under(rule, "metadata")
        for mark in _under(metadata, MARK_KEY)
    )


def mark_yaml_problem(content: str, *, marked: bool = False) -> str | None:
    """Why a file with a mark isn't plain YAML; ``None`` for any other file.

    Asked before a step loads the file: loading keeps the last of two equal keys,
    and a value that doesn't fit its tag stops it with a Python error. ``marked``
    is for a repair answer without a mark that changes a file with one.
    """
    if not (marked or holds_requirement_mark(content)):
        return None
    found, line = "", 0
    try:
        for event in yaml.parse(content, Loader=yaml.SafeLoader):
            line = event.start_mark.line + 1
            if isinstance(event, yaml.AliasEvent):
                found = "an alias"
            elif getattr(event, "anchor", None):
                found = "an anchor"
            elif getattr(event, "tag", None):
                found = "a tag"
            elif isinstance(event, yaml.ScalarEvent) and event.value == "<<":
                found = "a merge key" if event.implicit[0] else ""
            if found:
                break
    except (yaml.YAMLError, RecursionError):
        return None  # A text that YAML can't parse: other steps report it.
    if not found:
        try:
            safe_load_unique_keys_with_position(content)
            return None
        except yaml.YAMLError as exc:
            found = "a doubled key or a value that YAML can't read"
            line = exc.problem_mark.line + 1
    return (
        "A file with a requirement mark has to be written without anchors, aliases, "
        "merge keys, tags, doubled keys and values that YAML can't read, and this one "
        f"holds {found} on line {line}."
    )


def requirement_mark(rule: Any) -> Any:
    """What a rule holds under ``metadata.requirement``, or ``None``."""
    metadata = rule.get("metadata") if isinstance(rule, Mapping) else None
    return metadata.get(MARK_KEY) if isinstance(metadata, Mapping) else None


def without_mark(rule: Any) -> Any:
    """The rule without its mark. The words of a quote refer to no input."""
    if requirement_mark(rule) is None:
        return rule
    metadata = {k: v for k, v in rule["metadata"].items() if k != MARK_KEY}
    return {**rule, "metadata": metadata}


# --- the checks -------------------------------------------------------------------


def _page_around(page: str, quote: str) -> str:
    """The page where the quote stands, unedited, with the quote in brackets."""
    words = re.compile(r"\s+".join(map(re.escape, quote.split())))
    places = [
        f"{page[max(0, at.start() - CONTEXT_CHARS) : at.start()]}[[{at.group()}]]"
        f"{page[at.end() : at.end() + CONTEXT_CHARS]}"
        for at in itertools.islice(words.finditer(page), MAX_PLACES)
    ]
    count = _one_line(page).count(_one_line(quote))
    return "".join(
        f"\nPlace {number} of {count}: {place}"
        for number, place in enumerate(places, start=1)
    )


def _shape_problem(mark: Any) -> tuple[str, str] | None:
    """What is wrong with the form of a mark, and what stands there."""
    if not isinstance(mark, Mapping):
        return "is not a mapping", type(mark).__name__
    missing = [name for name in FIELDS if name not in mark]
    unknown = sorted(_shown(key) for key in mark if key not in FIELDS)
    if missing or unknown:
        return (
            "has "
            + " and ".join(
                f"{label} {', '.join(f'`{name}`' for name in names)}"
                for label, names in (("no", missing), ("the unknown key", unknown))
                if names
            ),
            ", ".join(map(_shown, mark)) or "nothing",
        )
    for name in FIELDS:
        if not isinstance(mark[name], str) or not mark[name].strip():
            return f"has a `{name}` that is not a text", repr(mark[name])[:80]
    if mark["puts_out"] not in PUTS_OUT_ENTITY:
        return (
            f"puts out `{_shown(mark['puts_out'])}`, not `household` or `person`",
            _shown(mark["puts_out"]),
        )
    return None


def _mark_issues(
    rule: Mapping[Any, Any],
    *,
    index: int,
    page: Callable[[], str | None],
    module: str | None,
) -> Iterator[ValidationIssue]:
    name = _shown(rule.get("name") or "?")
    mark = requirement_mark(rule)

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

    problem = _shape_problem(mark)
    if problem is not None:
        yield issue(
            CHECK_SHAPE,
            f"{problem[0]}. Write `requirement:` with `benefit`, `puts_out` "
            f"(`household` or `person`) and `quote`, or {_NONE}.",
            expected="one mapping with benefit, puts_out and quote",
            found=problem[1],
        )
        return
    if mark["benefit"] not in BENEFITS:
        yield issue(
            CHECK_BENEFIT,
            f"names the benefit `{_shown(mark['benefit'])}`. Known: "
            + ", ".join(f"`{known}`" for known in BENEFITS)
            + f". Write the known name, or {_NONE}.",
            expected=", ".join(BENEFITS),
            found=_shown(mark["benefit"]),
            key=".benefit",
        )
    whom = mark["puts_out"]
    expected = f"kind derived, dtype Judgment, entity {PUTS_OUT_ENTITY[whom]}"
    found = ", ".join(
        f"{key} {_shown(rule.get(key) or 'none')}"
        for key in ("kind", "dtype", "entity")
    )
    if [rule.get(key) for key in ("kind", "dtype", "entity")] != [
        "derived",
        "Judgment",
        PUTS_OUT_ENTITY[whom],
    ]:
        yield issue(
            CHECK_RULE,
            f"puts out a {whom}, but the rule is: {found}. Put the mark on the "
            f"yes/no rule about the {whom} that holds for whoever passes "
            f"({expected}), correct `puts_out`, or {_NONE}.",
            expected=expected,
            found=found,
            key=".puts_out",
        )
    expected = "a whole sentence of the module's page, word for word"
    if (text := page()) is None:
        yield issue(
            CHECK_QUOTE,
            "can't be confirmed: the law release gives no text for the module's page. "
            f"Name the page in `module.source_verification`, or {_NONE}.",
            expected=expected,
            found="no page text",
            key=".quote",
        )
    elif _one_line(mark["quote"]) not in _one_line(text):
        yield issue(
            CHECK_QUOTE,
            "quotes words that don't stand on this page. Copy the whole sentence that "
            "states the requirement word for word from the page, from its first word "
            f"to its full stop, or {_NONE}.",
            expected=expected,
            found=mark["quote"][:200],
            key=".quote",
        )
    else:
        yield issue(
            CHECK_CONTEXT,
            f"puts out a {whom}. Here is the page with {CONTEXT_CHARS} characters on "
            "both sides of the quote, which stands between [[ and ]]:"
            + _page_around(text, mark["quote"]),
            expected="a quote that leaves out nothing that changes it",
            found=mark["quote"][:200],
            key=".quote",
        )


def mark_yaml_issue(content: str, module: str | None = None) -> ValidationIssue | None:
    """:func:`mark_yaml_problem` as a finding."""
    problem = mark_yaml_problem(content)
    if problem is None:
        return None
    return ValidationIssue(
        f"[{_CATEGORY}] {problem}",
        check=CHECK_SHAPE,
        subject=IssueSubject(module=module, field="rules"),
    )


def find_requirement_mark_issues(
    content: str,
    *,
    page_text: Callable[[], str | None],
    module: str | None = None,
) -> list[ValidationIssue]:
    """What is wrong with each mark, and for each right quote the page around it.

    ``page_text`` reads the module's own page from the law release. It is called
    once, and only for a mark whose form is right. Without a text no quote can be
    confirmed, so the mark is refused. A file without a mark gives no issue, also
    one that does not parse: other steps report that.
    """
    if (issue := mark_yaml_issue(content, module)) is not None:
        return [issue]
    if not holds_requirement_mark(content):
        return []
    page = functools.cache(page_text)
    return [
        issue
        for index, rule in enumerate(yaml.safe_load(content)["rules"])
        if requirement_mark(rule) is not None
        for issue in _mark_issues(rule, index=index, page=page, module=module)
    ]


def keep_requirement_marks(rules: Iterable[Any], earlier: Any) -> list[str]:
    """Keep the marks of the rules that a repair sends again without them.

    A repair that sends a rule again replaces the earlier rule whole. A mark
    that it leaves out would be lost without a word, and the program would
    then lack a test. So the earlier mark comes back; ``requirement: null``
    takes it away. Where there is no mark to take away, ``null`` stays as it was
    written. A rule whose ``metadata`` is no mapping has no place for the mark:
    ``ValueError``. ``rules`` are changed in place.

    Returns one label for each mark that is not what it was before the repair or
    in it: ``requirement:<rule>`` for one that came back, and
    ``removed_requirement:``, ``added_requirement:`` or ``changed_requirement:``
    for one that the answer took away, added or wrote differently.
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
        name, shown = rule.get("name"), _shown(rule.get("name") or "?")
        metadata = rule.get("metadata")
        if isinstance(metadata, dict) and MARK_KEY in metadata:
            mark = metadata[MARK_KEY]
            if mark is None:
                if name in marks:
                    del metadata[MARK_KEY]
                    labels.append(f"removed_requirement:{shown}")
            elif mark != marks.get(name):
                change = "changed" if name in marks else "added"
                labels.append(f"{change}_requirement:{shown}")
        elif name in marks:
            if metadata is not None and not isinstance(metadata, dict):
                raise ValueError(
                    f"rule `{shown}` carries a requirement mark, and the repair "
                    "writes its `metadata` as something other than a mapping, so "
                    "the mark would be lost; write `metadata` as a mapping, and "
                    f"`{MARK_KEY}: null` in it to take the mark away"
                )
            rule["metadata"] = {
                **(metadata or {}),
                MARK_KEY: copy.deepcopy(marks[name]),
            }
            labels.append(f"requirement:{shown}")
    return labels
