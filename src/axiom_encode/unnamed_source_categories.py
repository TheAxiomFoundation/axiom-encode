"""List the categories that a source list names and no input names (report only).

A module often spreads a list of its source ("premiums, deductibles, or
coinsurance") over the terms of a sum, one input for each member. When one
member has no input that names it, its amount is either lost or carried by a
general input that does not say so. This module finds that from structure.

**Nothing here changes a verdict.** No gate, prompt, score or persisted or
signed eval row reads the report. The evaluation computes it only when
``REPORT_UNNAMED_SOURCE_CATEGORIES`` is ``True`` in this file. For one module
and its source text, without an evaluation::

    python -m axiom_encode.unnamed_source_categories module.yaml source.txt

The rule
--------
1. A *series* is a run of three or more members in one of three layouts:
   ``marked`` items (``(a)``, ``1.``, a bullet) of one marker kind in sequence;
   ``separated`` phrases, by commas or semicolons, that end with "and" or "or";
   ``flattened`` phrases after a colon, without separators, that each start with
   a capital letter.
2. A name *names* a member when their words agree in one direction: the name
   and its description hold at least half of the member's words, or the member
   holds at least half of the words of the name. A word weighs one over the
   number of times the source prints it, so words that a text repeats (articles,
   "income" in an income section) decide little.
3. The series is *spread* when the names that one formula adds together name at
   least two thirds of its members, and at least two of them each have a member
   of their own.
4. A member of a spread series that no input, parameter, relation, import or
   deferred output of the module names is a *finding*. Not reported: a member
   that shares a word of its own with a term of the sum that names no member; a
   marked item that is a paragraph or opens a list; a separated or flattened
   phrase that is much longer than the named ones (a clause between commas); and
   the separated parts before the first named one, when the series opens its
   sentence (they hold the lead-in).

Known misses: a list inside parentheses, a list of two, a list whose members
are the terms of more than one formula, and a member that a description
mentions for another reason. Known false findings: the lead-in after a caption
with a colon ("Note: Under this rule, ..."), and a marked paragraph whose second
sentence starts on a new line.

The English words that the rule reads are conjunctions: "and" and "or" close a
series, and a part that starts with "but" is not a member. There is no list of
category words, of general words ("other") or of function words, so the report
does not depend on a program. A finding is a place to look at, not a defect.
Conditions that a formula joins with ``or`` are not read: on stored modules
almost every such finding was wrong.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.harness import formula_nodes as nodes
from axiom_encode.harness.source_statement_checks import formula_tree

#: Off: with ``False`` the evaluation does not compute the report. When it is
#: on, the run-log event of the CI gate gets it.
REPORT_UNNAMED_SOURCE_CATEGORIES = False

SCHEMA_VERSION = "axiom-encode/unnamed-source-categories/v1"
#: The in-process attribute of the eval metrics that holds the report.
METRICS_ATTR = "unnamed_source_categories"

#: A member is named when the words that agree have this share of the weight.
NAMED_SHARE = 0.5
#: The same for a term of the sum that names no member and shares a word.
HINT_SHARE = 0.2
MIN_MEMBERS = 3
MIN_NAMED = 2
#: The names that one sum adds must name this share of the members.
SPREAD_SHARE = 2 / 3
#: Bounds: a source, module or series past them has no finding, and a module
#: past the comparisons has a report with the error ``WorkBoundError``.
MAX_SOURCE_CHARS = 200_000
MAX_NAMES = 1_000
MAX_SERIES = 400
MAX_MEMBERS = 200
MAX_MEMBER_WORDS = 40
#: Comparisons of a name with a member (about two seconds).
MAX_COMPARISONS = 100_000
MAX_LOGGED_FINDINGS = 50

_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)?")
_MARKER = re.compile(
    r"(?:(?<=\s)|^)(?:(?P<bullet>[●•▪◦‣○■□►▸➢✓✔◆◇])"
    r"|\((?P<paren>[0-9]{1,3}|[A-Za-z]{1,5})\)"
    r"|(?P<dotted>[0-9]{1,3}|[A-Za-z])[.)])\s+(?=\S)"
)
_SENTENCE_END = re.compile(
    r"(?<=[^\s.][^\s.])[.?!][\"'”’)\]]*(?=\s|$)|(?<=[^\s,;])[ \t]*\n\s*\n"
)
_INNER_END = re.compile(r"[;:—]|\s\((?:1|a|i|A)\)\s")
_CLOSER = re.compile(r"^(?:and/or|and|or)\b\s*", re.IGNORECASE)
_CAPITAL_START = re.compile(r"(?<=[a-z)])\s+(?=[A-Z][a-z])")
_ROMAN = re.compile(r"[ivxlc]+", re.IGNORECASE)
_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}


class WorkBoundError(Exception):
    """The module and its source need more comparisons than the bound."""


@dataclass(frozen=True)
class Finding:
    """One member of a spread series that no name of the module names."""

    category: str
    start: int
    end: int
    layout: str
    named_by: tuple[str, ...]
    rule: str


@dataclass(frozen=True)
class _Member:
    text: str
    start: int
    end: int
    words: frozenset[str]
    #: The same words with each hyphenated word as one ("postsecondary").
    joined: frozenset[str]
    #: ``False`` for the first member of a series that opens its sentence (it
    #: carries the lead-in) and for a marked item that is a paragraph: each can
    #: be named but is not reported.
    reported: bool = True


@dataclass(frozen=True)
class _Name:
    label: str
    name_words: frozenset[str]
    all_words: frozenset[str]


def _words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).replace("_", " ")
    return [re.sub("['’]", "", word.casefold()) for word in _WORD.findall(text)]


def _same_word(first: str, second: str) -> bool:
    """Equal, or one inflection of the other: they differ only in the ending."""

    if first == second:
        return True
    short, long = sorted((first, second), key=len)
    if len(short) == 3 and long in (f"{short}s", f"{short}es"):
        return True
    if len(short) < 4 or not short.isalpha() or not long.isalpha():
        return False
    shared = 0
    for a, b in zip(short, long):
        if a != b:
            break
        shared += 1
    return shared >= 4 and len(short) - shared <= 3 and len(long) - shared <= 5


def _in(word: str, words: frozenset[str]) -> bool:
    if word in words:
        return True
    return len(word) >= 3 and any(
        other[:3] == word[:3] and _same_word(word, other) for other in words
    )


def _ordinals(match: re.Match[str]) -> tuple[tuple[str, int], ...]:
    if match["bullet"]:
        return ((match["bullet"], 0),)
    label = match["paren"] or match["dotted"]
    kind = "()" if match["paren"] else match[0].strip()[-1]
    if label.isdigit():
        return ((f"1{kind}", int(label)),)
    case = "a" if label.islower() else "A" if label.isupper() else ""
    if not case:
        return ()
    found = []
    if len(set(label)) == 1 and len(label) <= 2:
        found.append(
            (f"{case}{kind}", ord(label[0].lower()) - 96 + 26 * (len(label) - 1))
        )
    if _ROMAN.fullmatch(label):
        total = 0
        values = [_ROMAN_VALUES[letter] for letter in label.lower()]
        for index, value in enumerate(values):
            after = values[index + 1] if index + 1 < len(values) else 0
            total += -value if value < after else value
        found.append((f"i{case}{kind}", total))
    return tuple(found)


def _markers(source: str) -> list[re.Match[str]]:
    """Item markers; "31) " that closes an open parenthesis is not one."""

    found = []
    for match in _MARKER.finditer(source):
        if match["dotted"] and match[0].strip()[-1] == ")":
            before = source[max(0, match.start() - 300) : match.start()]
            if before.rfind("(") > before.rfind(")"):
                continue
        found.append(match)
    return found


def _member(source: str, start: int, end: int, reported: bool = True) -> _Member | None:
    while start < end and (source[start].isspace() or source[start] in ",;:.-–—"):
        start += 1
    closer = _CLOSER.match(source[start:end])
    if closer:
        start += closer.end()
    while end > start and (source[end - 1].isspace() or source[end - 1] in ",;:.-–—"):
        end -= 1
    text = source[start:end]
    words = _words(text)
    if not words or words[0] == "but" or len(words) > MAX_MEMBER_WORDS:
        return None
    if not any(len(word) > 1 and word.isalpha() for word in words):
        return None
    joined = frozenset(_words(re.sub(r"(?<=\w)-(?=\w)", "", text)))
    return _Member(
        " ".join(text.split()), start, end, frozenset(words), joined, reported
    )


def _head(source: str, start: int, end: int) -> tuple[int, bool]:
    """The end of an item's own phrase, and whether the item is one phrase.

    An item that goes on with another sentence on its line, a colon or a dash is
    a paragraph or a heading, not one category.
    """

    ends = [match.start() for match in [_INNER_END.search(source, start, end)] if match]
    sentence = _SENTENCE_END.search(source, start, end)
    if sentence:
        ends.append(sentence.start())
    head = min([end, *ends])
    whole = source[head : head + 1] not in (":", "—")
    if sentence and _words(source[sentence.end() : end].partition("\n")[0]):
        whole = False
    return head, whole


def _marked(source: str) -> Iterable[list[_Member]]:
    markers = [(match, _ordinals(match)) for match in _markers(source)]
    open_runs: list[tuple[str, int, list[int]]] = []
    done: list[list[int]] = []
    for position, (_, ordinals) in enumerate(markers):
        for depth in range(len(open_runs) - 1, -1, -1):
            kind, last, run = open_runs[depth]
            number = dict(ordinals).get(kind)
            if number is not None and number in (0, last + 1):
                run.append(position)
                done.extend(item[2] for item in open_runs[depth + 1 :])
                open_runs[depth:] = [(kind, number, run)]
                break
        else:
            starts = [(kind, number) for kind, number in ordinals if number < 2]
            for depth, (kind, _, _) in enumerate(open_runs):
                if any(kind == started for started, _ in starts):
                    # The same kind starts again: the older list is over.
                    done.extend(item[2] for item in open_runs[depth:])
                    del open_runs[depth:]
                    break
            open_runs += [(kind, number, [position]) for kind, number in starts]
    done.extend(item[2] for item in open_runs)
    for run in done:
        members, own = [], set(run)
        for position in run:
            match = markers[position][0]
            following = markers[position + 1 : position + 2]
            end = following[0][0].start() if following else len(source)
            head, whole = _head(source, match.end(), end)
            if (
                position + 1 not in own
                and head == end
                and source[match.end() : head].rstrip()[-1:] not in (".", ";", ",")
                and any(n < 2 for _, ordinals in following for _, n in ordinals)
            ):
                whole = False  # the item opens a list of its own
            member = _member(source, match.end(), head, whole)
            if member:
                members.append(member)
        # Mostly paragraphs: the outline of a section, not a list.
        if sum(member.reported for member in members) >= SPREAD_SHARE * len(members):
            yield members


def _sentences(source: str) -> Iterable[tuple[int, int]]:
    start = 0
    for match in _SENTENCE_END.finditer(source):
        yield start, match.start()
        start = match.end()
    yield start, len(source)


def _top_level(source: str, start: int, end: int, separators: str) -> list[int]:
    depth, found = 0, []
    for index in range(start, end):
        character = source[index]
        if character in "([":
            depth += 1
        elif character in ")]":
            depth = max(0, depth - 1)
        elif character in separators and depth == 0:
            if not (
                source[index - 1].isdigit() and source[index + 1 : index + 2].isdigit()
            ):
                found.append(index)
    return found


def _separated(source: str) -> Iterable[list[_Member]]:
    markers = [(match.start(), match.end()) for match in _markers(source)]
    for start, end in _sentences(source):
        for piece_start, piece_end in _pieces(source, start, end, markers):
            cuts = _top_level(source, piece_start, piece_end, ",;")
            edges = [piece_start, *[cut + 1 for cut in cuts], piece_end]
            parts = [
                (edges[index], edges[index + 1] - (index + 2 < len(edges)))
                for index in range(len(edges) - 1)
            ]
            run: list[tuple[int, int]] = []
            for part in parts:
                run.append(part)
                if _CLOSER.match(source[part[0] : part[1]].lstrip()):
                    yield from _run(source, run)
                    run = []
            if len(run) >= MIN_MEMBERS - 1:
                yield from _run(source, _split_last(source, run))


def _split_last(source: str, run: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """``a, b or c``: a series that ends without a comma before the closer."""

    start, end = run[-1]
    match = re.search(r"\s(?:and/or|and|or)\s", source[start:end])
    if match is None:
        return []
    return [*run[:-1], (start, start + match.start()), (start + match.end(), end)]


def _pieces(
    source: str, start: int, end: int, markers: list[tuple[int, int]]
) -> Iterable[tuple[int, int]]:
    """The parts of a sentence between colons, dashes and item markers."""

    cuts = [(at, at + 1) for at in _top_level(source, start, end, ":—")]
    cuts += [cut for cut in markers if start <= cut[0] < end]
    begin = start
    for cut_start, cut_end in sorted(cuts):
        if cut_start >= begin:
            yield begin, cut_start
            begin = cut_end
    yield begin, end


def _run(source: str, parts: list[tuple[int, int]]) -> Iterable[list[_Member]]:
    opens = source[: parts[0][0]].rstrip()[-1:] if parts else ""
    # After a colon or a dash, or after a paragraph break inside a sentence, the
    # first part is a member; at the start of a sentence it holds the lead-in.
    listed = opens in (":", "—") or (
        opens.isalnum() and source[parts[0][0] : parts[0][1]].lstrip()[:1].islower()
    )
    members = [
        _member(source, start, end, index > 0 or listed)
        for index, (start, end) in enumerate(parts)
    ]
    if len(parts) >= MIN_MEMBERS:
        yield [member for member in members if member]


def _flattened(source: str) -> Iterable[list[_Member]]:
    for match in re.finditer(r":\s+(?=[A-Z])", source):
        stop = re.search(r"[.;:,\n]", source[match.end() :])
        end = match.end() + stop.start() if stop else len(source)
        edges = [match.end()]
        edges += [m.end() for m in _CAPITAL_START.finditer(source, match.end(), end)]
        edges.append(end)
        yield [
            member
            for index in range(len(edges) - 1)
            if (member := _member(source, edges[index], edges[index + 1]))
        ]


def source_series(source: str) -> list[tuple[str, tuple[_Member, ...]]]:
    """Every series of three or more members, with its layout."""

    series: list[tuple[str, tuple[_Member, ...]]] = []
    for layout, runs in (
        ("marked", _marked(source)),
        ("separated", _separated(source)),
        ("flattened", _flattened(source)),
    ):
        for members in runs:
            if MIN_MEMBERS <= len(members) <= MAX_MEMBERS:
                series.append((layout, tuple(members)))
                if len(series) >= MAX_SERIES:
                    return series
    return series


def _share(words: Iterable[str], others: frozenset[str], counts: Counter[str]) -> float:
    total = agreed = 0.0
    for word in words:
        weight = 1 / max(1, counts[word])
        total += weight
        if _in(word, others):
            agreed += weight
    return agreed / total if total else 0.0


def _agreement(name: _Name, member: _Member, counts: Counter[str]) -> float:
    return max(
        _share(member.words, name.all_words, counts),
        _share(member.joined, name.all_words, counts),
        _share(name.name_words, member.joined, counts),
        _share(name.name_words, member.words, counts),
    )


def _hints(
    name: _Name, members: tuple[_Member, ...], index: int, counts: Counter[str]
) -> bool:
    """Whether a name without a member of its own shares a word with this one.

    The word must be printed by no other member, so that a name that repeats
    the subject of the whole series ("child support") is no hint, and it must
    hold some of the weight of the name.
    """

    member = members[index]
    if _share(name.name_words, member.words | member.joined, counts) < HINT_SHARE:
        return False
    return any(
        len(word) >= 4
        and _in(word, member.words | member.joined)
        and not any(
            _in(word, other.words)
            for position, other in enumerate(members)
            if position != index
        )
        for word in name.name_words
    )


def _mappings(value: Any) -> list[Mapping[str, Any]]:
    return [item for item in value or [] if isinstance(item, Mapping)]


def _name(entry: Mapping[str, Any]) -> _Name:
    label = str(entry.get("name") or "")
    name_words = frozenset(_words(label))
    described = _words(str(entry.get("description") or ""))
    return _Name(label, name_words, name_words | frozenset(described))


def _added_names(tree: nodes.Node) -> list[frozenset[str]]:
    """The names that the formula adds together, one set for each sum."""

    def terms(node: nodes.Node) -> Iterable[nodes.Node]:
        if isinstance(node, nodes.Bin) and node.op in ("+", "-"):
            yield from terms(node.left)
            if node.op == "+":
                yield from terms(node.right)
        else:
            yield node

    sums: list[frozenset[str]] = []
    for node in nodes.walk(tree):
        if isinstance(node, nodes.Bin) and node.op == "+":
            names = frozenset(
                item.id for item in terms(node) if isinstance(item, nodes.Name)
            )
            if len(names) >= MIN_NAMED and not any(names <= seen for seen in sums):
                sums.append(names)
    return sums


def unnamed_source_categories(
    module: Mapping[str, Any], source: str
) -> tuple[Finding, ...]:
    """The members of spread series that no name of ``module`` names."""

    if len(source) > MAX_SOURCE_CHARS:
        return ()
    rules = _mappings(module.get("rules"))
    declared = [*_mappings(module.get("inputs")), *rules]
    declared += _mappings(module.get("relations"))
    header = module.get("module")
    if isinstance(header, Mapping):  # an output that the module says it leaves out
        declared += [
            {"name": entry.get("output"), "description": entry.get("reason")}
            for entry in _mappings(header.get("deferred_outputs"))
        ]
    names = {name.label: name for name in map(_name, declared) if name.label}
    for path in module.get("imports") or []:
        label = str(path).rsplit("#", 1)[-1]
        words = frozenset(_words(label))
        names.setdefault(label, _Name(label, words, words))
    sums: list[tuple[str, frozenset[str]]] = []
    for rule in rules:
        for version in _mappings(rule.get("versions")):
            tree = formula_tree(str(version.get("formula") or ""))
            if tree is None:
                continue
            for node in nodes.walk(tree):
                if isinstance(node, nodes.Name):
                    words = frozenset(_words(node.id))
                    names.setdefault(node.id, _Name(node.id, words, words))
            sums += [
                (str(rule.get("name") or ""), added) for added in _added_names(tree)
            ]
    if not sums or len(names) > MAX_NAMES:
        return ()
    counts = Counter(_words(source))
    added_labels = sorted(set().union(*(added for _, added in sums)))
    derived = {str(rule.get("name")) for rule in rules if rule.get("kind") == "derived"}
    found: dict[tuple[int, int], Finding] = {}
    comparisons = 0
    for layout, members in source_series(source):
        comparisons += len(members) * (
            len(added_labels) + sum(len(added) for _, added in sums) // 20
        )
        if comparisons > MAX_COMPARISONS:
            raise WorkBoundError
        table = {
            label: [_agreement(names[label], member, counts) for member in members]
            for label in added_labels
        }
        for rule_name, added in sums:
            owner: dict[int, str] = {}
            for label in sorted(added, key=lambda item: (-max(table[item]), item)):
                best = max(table[label])
                if best >= NAMED_SHARE:
                    owner.setdefault(table[label].index(best), label)
            if len(owner) < MIN_NAMED:
                continue
            unnamed = [
                index
                for index in range(len(members))
                if all(table[label][index] < NAMED_SHARE for label in added)
            ]
            if len(members) - len(unnamed) < SPREAD_SHARE * len(members):
                continue
            known = [index for index in range(len(members)) if index not in unnamed]
            longest = max(len(members[index].words) for index in known)
            for index in unnamed:
                member = members[index]
                if layout != "marked" and len(member.words) > longest + 2:
                    continue  # a clause, not a member like the others
                if (
                    layout == "separated"
                    and index < known[0]
                    and not members[0].reported
                ):
                    continue  # a part of the sentence's lead-in
                key = (member.start, member.end)
                if key in found or not member.reported:
                    continue
                comparisons += len(names)
                if any(
                    _agreement(name, member, counts) >= NAMED_SHARE
                    or (
                        label in added
                        and max(table[label]) < NAMED_SHARE
                        and _hints(name, members, index, counts)
                    )
                    for label, name in names.items()
                    if label not in derived or label in added
                ):
                    continue
                found[key] = Finding(
                    category=member.text,
                    start=member.start,
                    end=member.end,
                    layout=layout,
                    named_by=tuple(owner[i] for i in sorted(owner)),
                    rule=rule_name,
                )
    return tuple(found[key] for key in sorted(found))


def report(content: str, source: str) -> dict[str, Any]:
    """The report for one module text. It never raises: it is not a gate."""

    try:
        module = yaml.safe_load(content)
        findings = (
            unnamed_source_categories(module, source)
            if isinstance(module, Mapping)
            else ()
        )
    except Exception as exc:  # noqa: BLE001 - a report must not stop an evaluation
        return {"schema": SCHEMA_VERSION, "error": type(exc).__name__, "findings": []}
    return {
        "schema": SCHEMA_VERSION,
        "error": None,
        "findings": [asdict(finding) for finding in findings],
    }


def run_log_attrs(value: Any) -> dict[str, Any]:
    """The report for the run log: positions in the source, without its text."""

    if not isinstance(value, Mapping):
        return {}
    findings = _mappings(value.get("findings"))
    return {
        METRICS_ATTR: {
            "schema": value.get("schema"),
            "error": value.get("error"),
            "count": len(findings),
            "findings": [
                {key: item for key, item in finding.items() if key != "category"}
                for finding in findings[:MAX_LOGGED_FINDINGS]
            ],
        }
    }


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m axiom_encode.unnamed_source_categories",
        description="List the source categories that no input of a module names.",
    )
    parser.add_argument("module", type=Path)
    parser.add_argument("source", type=Path, help="the source text of the module")
    options = parser.parse_args(arguments)
    result = report(
        options.module.read_text(encoding="utf-8"),
        options.source.read_text(encoding="utf-8"),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if result["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
