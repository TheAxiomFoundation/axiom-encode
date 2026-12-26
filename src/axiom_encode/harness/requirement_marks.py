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
* ``quote`` stands word for word on the page and is at least one whole sentence
  or list item of it, so that no "unless" is left out (:class:`_Page`). The page
  is the cited one in the bound law release, never a text that a caller hands in.

It never asks for a mark. Whether a sentence states a requirement, whether the
rule holds for whoever passes, and whether a mark is missing are questions for
a reader: the reviewer (``GENERALIST_REVIEWER_PROMPT``) and the
statutory-fidelity referee (``judges/statutory_fidelity.py``) are asked. In a run
without them nobody answers.

``requirement: null`` is no mark. A repair writes it to take a mark away,
because leaving the mark out keeps it (:func:`keep_requirement_marks`).
"""

from __future__ import annotations

import copy
import re
from bisect import bisect_left, bisect_right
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
        "module's own `corpus_citation_path` and is at least one whole sentence "
        "or list item of it."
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


# --- the page and its sentences ---------------------------------------------------

_MARKER = (
    r"(?:\((?:\d{1,3}|[A-Za-z]|[ivxIVX]{1,6})\)|(?:\d{1,3}|[A-Za-z])[.)]|[•●▪◦–-])"
)
_CLOSERS = "[\"'”’)\\]]*"
# A stored paragraph or list item: after a blank line, or on a line with a marker.
_BLOCK_GAP = re.compile(rf"\n\s*\n|\n(?=\s*{_MARKER}\s)")
_OWN_MARKER = re.compile(rf"{_MARKER} ")
# A full stop, unless the text goes on in lower case ("U.S. unless"); a next item
# may begin with a small letter as its marker ("b. ").
_FULL_STOP = re.compile(rf"(?<=\S)[.?!]{_CLOSERS}(?=$| (?:[a-z][.)] |[^a-z]))")
_NO_FULL_STOP = re.compile(r"\b(?:[A-Za-z]|Nos?|Secs?|Art|Ch|Vol|Mrs?|Ms|Dr|St)$")
# "...; or (B) ..." on one line.
_RUN_IN_ITEM = re.compile(
    rf"(?P<before>[.?!:;,]){_CLOSERS}(?: (?:and|or))? (?P<item>{_MARKER}) "
)
_SMALL_WORDS = frozenset("a an and at by for from in of on or the to with".split())
# Words that change what a sentence says, so that text with one is no heading.
_TURNING_WORDS = frozenset(
    "after all any before certain during each every except few if many most neither "
    "never no nor not only other some such under unless until upon when where while "
    "without".split()
)
_SAME_PRINT = str.maketrans("“”„‘’‚‐‑‒–—", "\"\"\"'''-----")
_MAX_SHOWN_SENTENCE = 700


def _one_line(text: str) -> str:
    return " ".join(text.split())


class _Page:
    """The text of a page on one line, with the places where sentences part.

    It reads punctuation, line breaks and list markers, no grammar. A place that
    it does not know makes a quote longer, never impossible: from the page's
    beginning, and to its end, every quote is whole. Built once for each check,
    so that a long page is read once however many quotes it has.
    """

    def __init__(self, text: str) -> None:
        blocks = [block for raw in _BLOCK_GAP.split(text) if (block := _one_line(raw))]
        self.text = " ".join(blocks)
        self.same_print = self.text.translate(_SAME_PRINT)
        starts, stops = {0}, {len(self.text)}
        # Where a list item begins and ends without a full stop.
        self.item_starts: set[int] = set()
        self.item_ends: set[int] = set()
        position = 0
        for index, block in enumerate(blocks):
            marker = _OWN_MARKER.match(block)
            if marker or not block[0].islower():
                starts.add(position)
            if marker:
                self.item_starts |= {position, position + marker.end()}
            end = position + len(block)
            following = blocks[index + 1] if index + 1 < len(blocks) else ""
            goes_on = following[:1].islower() and not _OWN_MARKER.match(following)
            if block[-1] != ":" and not goes_on:
                listed = marker or block[-1] in ";," or block.endswith((" and", " or"))
                (self.item_ends if listed else stops).add(end)
            position = end + 1
        for stop in _FULL_STOP.finditer(self.text):
            before = self.text[max(0, stop.start() - 8) : stop.start()]
            if not _NO_FULL_STOP.search(before):
                stops.add(stop.end())
                starts.add(stop.end() + 1)
        for run_in in _RUN_IN_ITEM.finditer(self.text):
            self.item_starts |= {run_in.start("item"), run_in.end()}
            if run_in["before"] in ";,":
                self.item_ends.add(run_in.end("before"))
        self.starts = sorted(starts | self.item_starts)
        self.stops = sorted(stops)
        self._start_set, self._stop_set = set(self.starts), stops

    def _after_heading(self, start: int) -> bool:
        """Whether only a heading without a full stop stands before ``start``.

        "7.1 Residency A household must ..." begins at "A". Text that can belong to
        the sentence ("No Household may ...", "In Ohio Guests may ...") is no
        heading.
        """
        heading = self.text[self.starts[bisect_right(self.starts, start) - 1] : start]
        words = heading.split()
        return (
            not self.text[start].islower()
            and heading.endswith(" ")
            and words[-1][-1] not in ",:;"
            and words[0].lower() not in _SMALL_WORDS
            and all(w in _SMALL_WORDS or not w[0].islower() for w in words)
            and not any(w.lower().strip(".,:;()") in _TURNING_WORDS for w in words)
        )

    def _is_whole(self, start: int, end: int) -> bool:
        if start in self.item_starts and end in self.item_ends:
            return True
        return end in self._stop_set and (
            start in self._start_set or self._after_heading(start)
        )

    @staticmethod
    def _places(quote: str, text: str) -> Iterator[tuple[int, int]]:
        start = text.find(quote)
        while start >= 0:
            yield start, start + len(quote)
            start = text.find(quote, start + 1)

    def quote_problem(self, quote: str) -> str | None:
        """What is wrong with a quote, with the printed sentence if one fits."""
        quote = _one_line(quote)
        if any(self._is_whole(*place) for place in self._places(quote, self.text)):
            return None
        on_page = quote in self.text
        printed: set[str] = set()
        for start, end in self._places(quote.translate(_SAME_PRINT), self.same_print):
            first = self.starts[bisect_right(self.starts, start) - 1]
            printed.add(self.text[first : self.stops[bisect_left(self.stops, end)]])
            if len(printed) > 1:
                break
        shown = printed.pop() if len(printed) == 1 else ""
        if not 0 < len(shown) <= _MAX_SHOWN_SENTENCE:
            shown = ""
        return (
            "quotes only a part of a sentence"
            if on_page
            else "quotes words that don't stand on this page"
        ) + (
            ". Copy the whole sentence that states the requirement word for word "
            f"from the page, from its first word to its full stop, or {_NONE}."
            + (f' The page prints: "{shown}"' if shown else "")
        )


# --- the mark -----------------------------------------------------------------------


def requirement_mark(rule: Any) -> Any:
    """What a rule holds under ``metadata.requirement``, or ``None``."""
    metadata = rule.get("metadata") if isinstance(rule, Mapping) else None
    return metadata.get(MARK_KEY) if isinstance(metadata, Mapping) else None


def _shown_name(rule: Mapping[Any, Any]) -> str:
    """The rule's name on one line: it comes from a model and goes into messages."""
    return _one_line(str(rule.get("name") or "?"))[:80]


def repeated_mark_problem(content: str) -> str | None:
    """Which rule writes its mark twice, asked before anything loads the text.

    YAML keeps the last of two equal keys. After the first step that loads and
    writes a file nobody could see that it had held another mark.
    """

    def values(node: yaml.Node, key: str) -> list[yaml.Node]:
        entries = node.value if isinstance(node, yaml.MappingNode) else ()
        return [value for name, value in entries if name.value == key]

    if MARK_KEY not in content:
        return None  # Most files have none; reading a large one takes seconds.
    try:
        root = yaml.compose(content, Loader=yaml.SafeLoader)
    except (yaml.YAMLError, RecursionError):
        return None
    for listed in values(root, "rules") if root is not None else ():
        for index, rule in enumerate(listed.value):
            blocks = values(rule, "metadata")
            found = [mark for block in blocks for mark in values(block, MARK_KEY)]
            if found and (len(blocks) > 1 or len(found) > 1):
                names = [str(name.value) for name in values(rule, "name")]
                name = _shown_name({"name": names[0]}) if names else f"rules[{index}]"
                twice = MARK_KEY if len(found) > 1 else "metadata"
                return (
                    f"The requirement mark of rule `{name}` is not clear, because the "
                    f"rule writes `{twice}` twice. Write it once."
                )
    return None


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
    page: Callable[[], _Page | None],
    module: str | None,
) -> Iterator[ValidationIssue]:
    name = _shown_name(rule)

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
    elif (quote_problem := text.quote_problem(mark["quote"])) is not None:
        yield issue(
            CHECK_QUOTE,
            quote_problem,
            expected=expected,
            found=mark["quote"][:200],
            key=".quote",
        )


def find_requirement_mark_issues(
    content: str,
    *,
    page_text: Callable[[], str | None],
    module: str | None = None,
) -> list[ValidationIssue]:
    """One issue for each thing that is wrong with a requirement mark.

    ``page_text`` reads the module's own page from the law release. It is called
    once, and only for a mark whose form is right. Without a text no quote can be
    confirmed, so the mark is refused. A document that does not parse or is no
    ``rulespec/v1`` mapping gives no issue: other steps report it. A rule without
    a mark gives no issue either; no check asks for one.
    """
    if MARK_KEY not in content:
        return []
    if (repeated := repeated_mark_problem(content)) is not None:
        return [
            ValidationIssue(
                f"[{_CATEGORY}] {repeated}",
                check=CHECK_SHAPE,
                subject=IssueSubject(module=module, field=f"metadata.{MARK_KEY}"),
                expected="one mapping with benefit, puts_out and quote",
                found="two",
            )
        ]
    try:
        payload = safe_load_unique_keys_with_position(content)
    except (yaml.YAMLError, RecursionError):
        return []

    pages: list[_Page | None] = []

    def page() -> _Page | None:
        if not pages:
            text = page_text()
            pages.append(None if text is None else _Page(text))
        return pages[0]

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
                    page=page,
                    module=module,
                )
            )
    return issues


def keep_requirement_marks(rules: Iterable[Any], earlier: Any) -> list[str]:
    """Keep the marks of the rules that a repair sends again without them.

    A repair that sends a rule again replaces the earlier rule whole. A mark
    that it leaves out would be lost without a word, and the program would
    then lack a test. So the earlier mark comes back; ``requirement: null``
    takes it away. A rule whose ``metadata`` is no mapping has no place for the
    mark: ``ValueError``. ``rules`` are changed in place.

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
        name, shown = rule.get("name"), _shown_name(rule)
        metadata = rule.get("metadata")
        if isinstance(metadata, dict) and MARK_KEY in metadata:
            mark = metadata[MARK_KEY]
            if mark is None:
                del metadata[MARK_KEY]
            if mark != marks.get(name):
                change = (
                    "removed"
                    if mark is None
                    else "changed"
                    if name in marks
                    else "added"
                )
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
