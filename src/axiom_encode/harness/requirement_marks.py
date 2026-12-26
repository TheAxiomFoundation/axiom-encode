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
  of it, so that no "unless" is left out (:class:`_Page`). The page is the cited
  one in the bound law release, never a text that a caller hands in.

It never asks for a mark. Whether a sentence states a requirement, whether the
rule holds for whoever passes, and whether a mark is missing are questions for
a reader: the reviewer (``GENERALIST_REVIEWER_PROMPT``) and the
statutory-fidelity referee (``judges/statutory_fidelity.py``) are asked. In a run
without them nobody answers.

``requirement: null`` is no mark. A repair writes it to take a mark away,
because leaving the mark out keeps it (:func:`keep_requirement_marks`).

A rule with a mark is read from the parsed nodes (:func:`_marked_rules`). A
loaded file no longer shows a key that stood twice or came in by a merge.
"""

from __future__ import annotations

import contextlib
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

_BULLETS = "•●▪◦*–—-"
_MARKER = re.compile(
    rf"(?:^|(?<= ))(?:\((?:\d{{1,3}}|[A-Za-z]|[ivxIVX]{{1,6}})\)"
    rf"|(?:\d{{1,3}}|[A-Za-z]|[ivxIVX]{{1,6}})[.)]|[{_BULLETS}])(?= )"
)
_CLOSERS = "[\"'”’)\\]]*"
# A full stop, unless the text goes on in lower case ("U.S. unless"); a next item
# may begin with a small letter as its marker ("b. ").
_FULL_STOP = re.compile(rf"(?<=\S)[.?!]{_CLOSERS}(?=$| (?:[a-z][.)] |[^a-z]))")
# What stands before a full stop that may belong to a list marker or a shortened
# word. "By March 31." is one too: then a quote has to go on to a clear end.
_UNCLEAR_STOP = re.compile(
    r"(?:(?:^|[ (])\d{1,3}|(?:^|[ (.])(?:[A-Za-z]|[ivxIVX]{1,6})|(?<![A-Za-z])(?i:"
    "adm|amt|apr|approx|appx|ariz|ark|art|assn|assoc|aug|ave|avg|bldg|calif|ch|"
    "chap|cl|co|colo|comm|conn|corp|dec|del|dep|dept|dist|div|dr|ed|eff|est|etc|"
    "excl|exec|feb|fed|fig|fla|ga|gen|gov|govt|hr|hrs|ill|inc|incl|ind|jan|jr|jul|"
    "jun|kan|ky|lb|lbs|ltd|mar|max|md|mich|min|minn|miss|mo|mont|mr|mrs|ms|natl|"
    "neb|nev|no|nos|nov|oct|okla|op|org|oz|pa|par|para|pg|pp|prev|pt|pub|reg|regs|"
    "rev|sec|secs|sect|sen|sept|sep|sr|st|stat|subch|subd|subpt|subsec|supp|tenn|"
    "tex|tit|treas|univ|va|vol|vs|vt|wis|yr|yrs))$"
)
# Words that take back or narrow what stands before them.
_TAKES_BACK = re.compile(
    rf"[ {re.escape(_BULLETS)}\"'“”‘’(\[]*(?:\(?\w{{1,4}}[.)] +)?(?i:note:? +)?"
    r"(?i:except|exceptions?|excepted|excepting|excluding|"  # an exception
    r"unless|provided|otherwise|or|"  # a condition or another way
    r"but|yet|however|though|although|nonetheless|nevertheless|notwithstanding)\b"
)
# A paragraph that ends like this goes on in the next one.
_GOES_ON = re.compile(
    r"(?:[,;:–—-]|\b(?i:a|an|and|any|are|as|at|be|by|can|each|except|for|from|has|"
    r"have|if|in|is|may|must|neither|no|nor|not|of|on|only|or|shall|some|such|than|"
    r"that|the|this|to|under|unless|until|was|were|when|where|which|who|will|with|"
    r"without))$"
)
_SAME_PRINT = str.maketrans("“”„‘’‚‐‑‒–—", "\"\"\"'''-----")
_MAX_SHOWN_SENTENCE = 700
_MAX_MISSING_WORDS = 300
_LEFT_OUT = "[...]"


_GAP = re.compile(r"\n\s*\n")


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _cut(words: str) -> str:
    """Words of the page for a message, cut in the middle over 300 characters."""
    if len(words) <= _MAX_MISSING_WORDS:
        return words
    half = _MAX_MISSING_WORDS // 2 - len(_LEFT_OUT)
    head, tail = words[:half].rsplit(" ", 1)[0], words[-half:].split(" ", 1)[-1]
    return f"{head} {_LEFT_OUT} {tail}"


def _shown(value: Any) -> str:
    """A value of a model in a message: on one line, cut at 80 characters."""
    return _one_line(str(value))[:80]


class _Page:
    """The text of a page on one line, with the places where a quote may begin or end.

    It reads punctuation, paragraphs and list markers, no grammar, and it refuses
    where it would have to guess:

    * A quote begins at the beginning of a paragraph or after the end of a
      sentence. After a heading without a full stop, after a marker such as
      "(a)" or on a wrapped line it doesn't.
    * It ends at the end of a sentence, but not where "except", "unless" or the
      like comes next, and not between the items of a list.
    * An item needs the introduction of its list ("must not: (a) ... (b) ..."). Only
      where the page itself begins with a marker nothing is known of one.

    So a quote may have to be longer than one sentence. Built once for each check,
    so that a long page is read once however many quotes it has.
    """

    def __init__(self, text: str) -> None:
        paragraphs = [one for raw in _GAP.split(text) if (one := _one_line(raw))]
        self.text = text = " ".join(paragraphs)
        self.same_print = text.translate(_SAME_PRINT)
        starts: set[int] = set()
        ends: set[int] = set()
        position = 0
        for paragraph in paragraphs:
            goes_on = paragraph[0].islower() or _GOES_ON.search(text, 0, position - 1)
            if position == 0 or not (goes_on or _MARKER.match(paragraph)):
                starts.add(position)
            position += len(paragraph) + 1
        for stop in _FULL_STOP.finditer(text):
            if not _UNCLEAR_STOP.search(text, max(0, stop.start() - 9), stop.start()):
                starts.add(stop.end() + 1)
                if not _TAKES_BACK.match(text, stop.end()):
                    ends.add(stop.end())
        # A marker in the middle of a sentence opens a list. Where that list ends is
        # not known, so from there on no marker is a border of a quote.
        in_list = False
        for marker in _MARKER.finditer(text):
            in_list = in_list or marker.start() not in starts
            if in_list:
                starts.discard(marker.start())
                ends.discard(marker.start() - 1)
        self.starts, self.ends = sorted(starts), sorted(ends)
        self._start_set, self._end_set = starts, ends

    @staticmethod
    def _places(quote: str, text: str) -> Iterator[tuple[int, int]]:
        start = text.find(quote)
        while start >= 0:
            yield start, start + len(quote)
            start = text.find(quote, start + 1)

    def quote_problem(self, quote: str) -> str | None:
        """What is wrong with a quote, with the words that it lacks if that is clear."""
        quote = _one_line(quote)
        if any(
            start in self._start_set and end in self._end_set
            for start, end in self._places(quote, self.text)
        ):
            return None
        on_page = quote in self.text
        longer: dict[str, tuple[int, int, int, int]] = {}
        for start, end in self._places(quote.translate(_SAME_PRINT), self.same_print):
            first = bisect_right(self.starts, start) - 1
            last = bisect_left(self.ends, end)
            if first >= 0 and last < len(self.ends):
                begin, stop = self.starts[first], self.ends[last]
                longer.setdefault(self.text[begin:stop], (begin, start, end, stop))
            if len(longer) > 1:
                break
        hint = ""
        if len(longer) == 1:
            ((printed, place),) = longer.items()
            if on_page:
                hint = self._missing_words(*place)
            elif len(printed) <= _MAX_SHOWN_SENTENCE:
                hint = f' The page prints: "{printed}"'
        return (
            "quotes only a part of a sentence"
            if on_page
            else "quotes words that don't stand on this page"
        ) + (
            ". Copy the whole sentence that states the requirement word for word "
            f"from the page, from its first word to its full stop, or {_NONE}.{hint}"
        )

    def _missing_words(self, begin: int, start: int, end: int, stop: int) -> str:
        """The page's words from the border before a quote up to the quote's first
        word, and from its last word to the border after it.

        The quote stands at ``start`` to ``end``, its borders are ``begin`` and
        ``stop``. Its first and last word are printed too, as places to join on.
        """
        text = self.text
        needs = []
        if begin < start:
            word = text.rfind(" ", begin, start) + 1 or begin
            first = text[word:].split(" ", 1)[0]
            missing = _cut(text[begin:word].rstrip())
            needs.append(f'begin at "{" ".join(filter(None, (missing, first)))}"')
        if end < stop:
            word = text.find(" ", end, stop)
            word = stop if word < 0 else word
            last = text[:word].rsplit(" ", 1)[-1]
            missing = _cut(text[word:stop].lstrip())
            needs.append(f'end with "{" ".join(filter(None, (last, missing)))}"')
        return (
            f" Here the quote has to {' and to '.join(needs)}, also where that takes "
            "in a heading or an exception."
            + (
                f' Where "{_LEFT_OUT}" stands, copy the words between from the page.'
                if any(_LEFT_OUT in need for need in needs)
                else ""
            )
        )


# --- the mark -----------------------------------------------------------------------


def requirement_mark(rule: Any) -> Any:
    """What a rule holds under ``metadata.requirement``, or ``None``."""
    metadata = rule.get("metadata") if isinstance(rule, Mapping) else None
    return metadata.get(MARK_KEY) if isinstance(metadata, Mapping) else None


def _shown_name(rule: Mapping[Any, Any]) -> str:
    """The rule's name for a message."""
    return _shown(rule.get("name") or "?")


_MERGE = "tag:yaml.org,2002:merge"
# What PyYAML raises for a value that does not fit its type (`!!bool nope`).
_UNREADABLE = (
    yaml.YAMLError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
    RecursionError,
)


def _entries(node: yaml.Node | None) -> list[tuple[yaml.Node, yaml.Node]]:
    """The entries of a mapping, with those that its merge keys bring in."""
    if not isinstance(node, yaml.MappingNode):
        return []
    entries = list(node.value)
    for key, value in node.value:
        if key.tag == _MERGE:
            sources = value.value if isinstance(value, yaml.SequenceNode) else [value]
            for source in sources:
                entries += _entries(source)
    return entries


def _mappings(node: yaml.Node) -> Iterator[yaml.MappingNode]:
    """Every mapping in a node, the outer ones first."""
    pending, seen = [node], set()
    while pending:
        node = pending.pop()
        if id(node) in seen or isinstance(node, yaml.ScalarNode):
            continue
        seen.add(id(node))
        children = node.value
        if isinstance(node, yaml.MappingNode):
            yield node
            children = [child for entry in node.value for child in entry]
        pending.extend(reversed(children))


def _marked_rules(
    content: str,
) -> tuple[yaml.SafeLoader, yaml.Node | None, list[tuple[int, str, yaml.Node]]]:
    """The rules that write a mark somewhere, each with its index and its name.

    Read from the parsed nodes: there a key is as YAML reads it, however it is
    spelled, and nothing is lost yet. A text that YAML can't parse has none.
    """
    try:
        loader = yaml.SafeLoader(content)
        root = loader.get_single_node()
        rules = [
            rule
            for key, value in _entries(root)
            if key.value == "rules" and isinstance(value, yaml.SequenceNode)
            for rule in value.value
        ]
        marked = []
        for index, rule in enumerate(rules):
            if any(
                key.value in (MARK_KEY, "requirements")
                for mapping in _mappings(rule)
                for key, _value in mapping.value
            ):
                names = [v.value for k, v in _entries(rule) if k.value == "name"]
                name = names[0] if names and isinstance(names[0], str) else ""
                marked.append((index, _shown(name) or f"rules[{index}]", rule))
        return loader, root, marked
    except (yaml.YAMLError, RecursionError):
        return yaml.SafeLoader(""), None, []


def unclear_mark_problem(content: str) -> str | None:
    """Which rule with a mark holds a doubled key or a merge key.

    Asked before anything loads the text: YAML keeps the last of two equal keys
    and lets a written key win over a merged one. After the first step that loads
    and writes a file nobody could see that it had held another mark.
    """
    _loader, root, marked = _marked_rules(content)
    for _index, name, rule in marked:
        opening = f"The requirement mark of rule `{name}` is not clear, because the "
        top = [root] if isinstance(root, yaml.MappingNode) else []
        for mapping in (*top, *_mappings(rule)):
            holder = "file" if mapping is root else "rule"
            found: set[object] = set()
            for key, _value in mapping.value:
                if key.tag == _MERGE:
                    return (
                        f"{opening}{holder} holds a merge key `<<`. Write out what it "
                        "brings in."
                    )
                if not isinstance(key, yaml.ScalarNode):
                    return f"{opening}{holder} holds a key that is not a text."
                if key.value in found:
                    return (
                        f"{opening}{holder} writes `{_shown(key.value)}` twice. "
                        "Write it once."
                    )
                found.add(key.value)
    return None


def has_requirement_mark(content: str) -> bool:
    """Whether a rule of the text carries a mark. ``requirement: null`` is none."""
    loader, _root, marked = _marked_rules(content)
    for _index, _name, node in marked:
        with contextlib.suppress(*_UNREADABLE):
            if requirement_mark(loader.construct_object(node, deep=True)) is not None:
                return True
    return False


def mark_quote_spans(content: str) -> list[tuple[int, int]]:
    """Where the quotes of the marks stand in the text, so that no step edits them."""
    return [
        (quote.start_mark.index, quote.end_mark.index)
        for _index, _name, rule in _marked_rules(content)[2]
        for mapping in _mappings(rule)
        for key, mark in mapping.value
        if key.value == MARK_KEY and isinstance(mark, yaml.MappingNode)
        for field, quote in mark.value
        if field.value == "quote"
    ]


def without_mark(rule: Any) -> Any:
    """The rule without its mark. The words of a quote refer to no input."""
    if requirement_mark(rule) is None:
        return rule
    metadata = {k: v for k, v in rule["metadata"].items() if k != MARK_KEY}
    return {**rule, "metadata": metadata}


def _shape_problem(metadata: Mapping[Any, Any]) -> tuple[str, str] | None:
    """What is wrong with the form of a mark, and what stands there."""
    if "requirements" in metadata:
        return "is written under `requirements`, which nothing reads", "requirements"
    mark = metadata[MARK_KEY]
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
    a mark gives no issue either; no check asks for one. A rule with a mark that
    holds a value that YAML can't build gives one, and no error.
    """
    loader, root, marked = _marked_rules(content)
    if not marked or "rulespec/v1" not in [
        value.value for key, value in _entries(root) if key.value == "format"
    ]:
        return []

    def shape_issue(message: str, field: str, found: str) -> ValidationIssue:
        return ValidationIssue(
            f"[{_CATEGORY}] {message}",
            check=CHECK_SHAPE,
            subject=IssueSubject(module=module, field=field),
            expected="one mapping with benefit, puts_out and quote",
            found=found,
        )

    if (unclear := unclear_mark_problem(content)) is not None:
        return [shape_issue(unclear, f"metadata.{MARK_KEY}", "two")]

    pages: list[_Page | None] = []

    def page() -> _Page | None:
        if not pages:
            text = page_text()
            pages.append(None if text is None else _Page(text))
        return pages[0]

    issues: list[ValidationIssue] = []
    for index, name, node in marked:
        try:
            rule = loader.construct_object(node, deep=True)
        except _UNREADABLE as exc:
            issues.append(
                shape_issue(
                    f"The requirement mark of rule `{name}` can't be read, because the "
                    "rule holds a value that YAML can't build "
                    f"({_shown(f'{type(exc).__name__}: {exc}')}). Write the value as "
                    "its type asks, or without the type.",
                    f"rules[{index}]",
                    "a value that YAML can't build",
                )
            )
            continue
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
        name, shown = rule.get("name"), _shown_name(rule)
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
