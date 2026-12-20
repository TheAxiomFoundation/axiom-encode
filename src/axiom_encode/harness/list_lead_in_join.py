"""Refuse a source list whose lead-in is not joined to its items.

A source list is a lead-in sentence that ends with a colon, directly followed
by a run of marked items (a bullet such as ``●`` or ``•``, or an enumeration
such as ``(1)``, ``(a)``, ``(i)`` or ``1.``). The lead-in governs its items:
the module must have one rule that applies the lead-in to the items. Two
shapes break that join (gap note "computed but unread", form A2c and A1):

``split`` (A2c)
    The lead-in says that all, each or both of the following hold. Two or
    more ``Judgment`` item rules cite two or more items, and at least one of
    them has no read path to or from a rule that cites the lead-in. No
    derived rule reads every cited condition item (directly or through the
    rules it reads), and no rule that cites the lead-in's paragraph is read,
    for each cited item, by a condition rule on that item. The conjunction
    the lead-in states is encoded by no rule.

``unread-gate`` (A1)
    A derived Judgment that no rule reads and that is not a declared or
    deferred output cites the lead-in and no text after the last item. An
    item rule has no read path to or from any rule that cites the lead-in,
    and it cites an item that the gate does not cite or no rule reads it and
    it is not an output (proof citations alone do not apply the lead-in).
    The gate is computed
    but governs at least one item that it does not reach. A count or an
    amount on another entity than the gate is exempt: it may take the
    gate's result as an aggregated input.

An item rule is a derived rule that cites an item by an excerpt the source
prints once and that reads something (a rule with a constant formula is
not an item rule).

Both shapes are read from layout and from the rule graph: the colon, the item
markers, proof excerpt positions in the source, and formula reads. The
source words read are the closed quantifier "all/each/both of the following"
of the ``split`` lead-in, which narrows the refusal to lists that state a
conjunction, and the block label ``NOTE``, which marks an annotation between
items. A section heading inside an item is read by its number pattern (four
digits, a period, four digits) and a capital letter, not by words.
The list is read locally, from its lead-in to the end of its item run; the
rest of the unit is not parsed.
"""

from __future__ import annotations

import bisect
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check
from axiom_encode.formula_tokens import formula_identifiers
from axiom_encode.harness.proof_validator import (
    _source_proof_evidence_spans,
    _typographic_source_evidence_spans,
)

_SITE = "axiom_encode/harness/list_lead_in_join.py"

CHECK_LIST_LEAD_IN_UNJOINED = declare_check(
    "complete-source-unit:list/lead-in-unjoined",
    title="A source list's lead-in is not joined to its items",
    requires=(
        "When the source introduces a run of marked items with a lead-in that "
        "ends with a colon, each item rule is joined to the lead-in: it cites "
        "the lead-in, it has a read path to or from a rule that cites the "
        "lead-in, or a rule reads every condition item together. Refused "
        "shapes: a lead-in that says all, each or both of the following, "
        "whose condition items are split over two or more Judgment rules that "
        "nothing joins; and an unread derived Judgment that cites a lead-in "
        "while an item rule has no read path to or from any rule that "
        "cites the lead-in."
    ),
    why=(
        "A lead-in governs its items. When the items are encoded as separate "
        "rules and nothing combines them, or the lead-in is a gate that no "
        "rule reads, the module computes each item but never the requirement "
        "the list states, and every test of a single item still passes."
    ),
    fix=(
        "Encode one rule that applies the lead-in to its items: it reads the "
        "item rules, or the item rules read it, and its proof cites the "
        "lead-in. Do not leave the lead-in gate unread, and do not split a "
        "conjunctive list into rules that nothing combines."
    ),
    cause="encoder_output",
    gate="ci",
    site=f"{_SITE}:list_lead_in_join_issues",
)

_DERIVED_KINDS = frozenset({"derived", "derived_relation"})
# Amount dtypes: a count or an amount may aggregate a member result.
_AMOUNT_DTYPES = frozenset({"Money", "Count", "Integer", "Decimal", "Rate"})
# An excerpt printed more often than this is skipped (read as unlocated).
_MAX_OCCURRENCES = 20

# A list item marker at the start of a line: a bullet, or an enumeration in
# parentheses or followed by a period or a closing parenthesis.
_BULLETS = "●•▪◦‣○■□►▸➢✓✔◆◇–—*-"
_MARKER = re.compile(
    r"[ \t]*(?:"
    rf"(?P<bullet>[{re.escape(_BULLETS)}])"
    r"|\((?P<paren>[0-9]{1,3}|[A-Za-z]{1,2}|[ivxlcdmIVXLCDM]{1,7})\)"
    r"|(?P<dotted>[0-9]{1,3}|[A-Za-z]|[ivxlcdmIVXLCDM]{1,7})(?P<closer>[.)])"
    r")[ \t]+(?=\S)"
)
_ROMAN = re.compile(r"[ivxlcdm]+|[IVXLCDM]+")
_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
_ALL_EACH_BOTH = re.compile(r"\b(?:all|each|both)\s+of\s+the\s+following\b", re.I)
# A layout label of an annotation block between items (manual sources).
_ANNOTATION = re.compile(r"NOTE\b")
# A sentence end inside a lead-in paragraph. A chain of single letters with
# periods ("U.S.", "e.g.") is an abbreviation, not a sentence end.
_SENTENCE_END = re.compile(r"[.;?!][\"'”’)\]]*\s+")
_ABBREVIATION_TAIL = re.compile(r"(?:^|[^A-Za-z])(?:[A-Za-z]\.)+$")


@dataclass(frozen=True)
class _Marker:
    """One item marker: its kind candidates as ``(kind, ordinal)`` pairs."""

    candidates: tuple[tuple[str, int | None], ...]


@dataclass(frozen=True)
class _Block:
    start: int
    end: int
    body_start: int
    marker: _Marker | None


@dataclass(frozen=True)
class SourceList:
    """A colon lead-in and the marked items directly under it."""

    lead_in: tuple[int, int]
    items: tuple[tuple[int, int], ...]
    conjunctive: bool
    #: The whole paragraph that ends with the lead-in (join evidence only).
    paragraph: tuple[int, int] = (0, 0)


def _roman_value(text: str) -> int | None:
    if not _ROMAN.fullmatch(text):
        return None
    total = 0
    values = [_ROMAN_VALUES[c] for c in text.lower()]
    for index, value in enumerate(values):
        if index + 1 < len(values) and value < values[index + 1]:
            total -= value
        else:
            total += value
    return total


def _marker(line: str) -> tuple[_Marker, int] | None:
    match = _MARKER.match(line)
    if match is None:
        return None
    if match.group("bullet"):
        return _Marker(((f"bullet:{match.group('bullet')}", None),)), match.end()
    label = match.group("paren") or match.group("dotted")
    wrapper = "()" if match.group("paren") else match.group("closer")
    candidates: list[tuple[str, int | None]] = []
    if label.isdigit():
        candidates.append((f"digit{wrapper}", int(label)))
    else:
        roman = _roman_value(label)
        case = "lower" if label.islower() else "upper"
        if roman is not None:
            candidates.append((f"roman-{case}{wrapper}", roman))
        if len(label) == 1:
            candidates.append((f"letter-{case}{wrapper}", ord(label.lower()) - 96))
        elif len(label) == 2 and label[0] == label[1]:
            # "(aa)" continues "(z)" in some outlines.
            candidates.append(
                (f"letter-{case}{wrapper}", 26 + ord(label[0].lower()) - 96)
            )
        if not candidates:
            return None
    return _Marker(tuple(candidates)), match.end()


def _blocks(source_text: str) -> list[_Block]:
    """Paragraph blocks; a line that starts with an item marker starts one."""

    blocks: list[_Block] = []
    current: list[int] | None = None  # [start, end, body_start]
    current_marker: _Marker | None = None
    position = 0
    for line in source_text.splitlines(keepends=True):
        start = position
        position += len(line)
        text = line.rstrip("\r\n")
        if not text.strip():
            if current is not None:
                blocks.append(
                    _Block(current[0], current[1], current[2], current_marker)
                )
            current, current_marker = None, None
            continue
        marked = _marker(text)
        end = start + len(text.rstrip())
        if marked is not None or current is None:
            if current is not None:
                blocks.append(
                    _Block(current[0], current[1], current[2], current_marker)
                )
            leading = len(text) - len(text.lstrip())
            body = start + (marked[1] if marked is not None else leading)
            current = [start + leading, end, body]
            current_marker = marked[0] if marked is not None else None
        else:
            current[1] = end
    if current is not None:
        blocks.append(_Block(current[0], current[1], current[2], current_marker))
    return blocks


def _ends_with_colon(text: str) -> bool:
    stripped = text.rstrip()
    return bool(stripped) and unicodedata.normalize("NFKC", stripped[-1]) == ":"


def _lead_in_start(source_text: str, block: _Block) -> int:
    """Start of the last sentence of a colon-ended block."""

    body = source_text[block.body_start : block.end]
    start = 0
    for match in _SENTENCE_END.finditer(body):
        if match.end() >= len(body):
            break
        head = body[: match.start() + 1].rstrip("\"'”’)]")
        if _ABBREVIATION_TAIL.search(head, max(0, len(head) - 40)):
            continue
        start = match.end()
    return block.body_start + start


def _is_annotation(source_text: str, block: _Block) -> bool:
    text = source_text[block.start : block.end]
    return (
        block.marker is None
        and _ANNOTATION.match(text) is not None
        and not _ends_with_colon(text)
    )


# A manual section number (four digits, a period, four digits, an optional
# period and two digits) followed by a capitalized title, inside running
# text: a corpus row may print the next sections after the last item.
_SECTION_HEADING = re.compile(r"(?<!\S)\d{4}\.\d{4}(?:\.\d{2})?\s+[A-Z]")


def _section_heading_end(source_text: str, start: int, end: int) -> int:
    """The end of an item: the first section heading inside it, or ``end``."""

    match = _SECTION_HEADING.search(source_text, start, end)
    if match is None or match.start() == start:
        return end
    return len(source_text[: match.start()].rstrip())


def _item_run(
    source_text: str, blocks: Sequence[_Block], lead_index: int
) -> tuple[tuple[int, int], ...]:
    """The marked items directly under the block at ``lead_index``.

    The first item opens a sequence (ordinal 1, or a bullet) and is not the
    next sibling of a marked lead-in (for a bullet lead-in, the same
    bullet). The run keeps the kind of its first marker. A sibling has that
    kind and a later ordinal; a marker of another kind that opens its own
    sequence (ordinal 1, or a bullet) or continues the nested sequence
    belongs to the current item. An annotation block is skipped. An
    unmarked paragraph that is not a lead-in and is followed by the next
    enumerated sibling (the exact next ordinal; a skipped letter gets no
    continuation) continues the item before it. Bullets of the same glyph
    are siblings, also after an item that ends with a colon. Anything else
    ends the run. An item ends at a section heading printed inside its
    text.

    Limit: each colon block is read as a lead-in with its own run, so a
    source of many colon items that alternate marker kinds reads in time
    quadratic in the number of blocks (the runs overlap). Corpus sources do
    not show it; a full landed scan takes about half a minute.
    """

    items: list[list[int]] = []
    run_kind: str | None = None
    run_ordinal: int | None = None
    nested: tuple[str, int | None] | None = None
    lead = blocks[lead_index].marker
    index = lead_index + 1
    while index < len(blocks):
        block = blocks[index]
        index += 1
        if block.marker is None:
            if _is_annotation(source_text, block):
                continue
            # A continuation paragraph: unmarked, not a lead-in, and followed
            # (after more such paragraphs or annotations) by the next
            # enumerated sibling of the run.
            if not items or run_ordinal is None:
                break
            ahead = index - 1
            while (
                ahead < len(blocks)
                and blocks[ahead].marker is None
                and not _ends_with_colon(
                    source_text[blocks[ahead].body_start : blocks[ahead].end]
                )
            ):
                ahead += 1
            if (
                ahead < len(blocks)
                and ahead > index - 1
                and blocks[ahead].marker is not None
                and (run_kind, run_ordinal + 1) in blocks[ahead].marker.candidates
            ):
                items[-1][1] = blocks[ahead - 1].end
                index = ahead
                continue
            break
        candidates = block.marker.candidates
        if run_kind is None:
            # The first item opens a sequence, and it is not the next sibling
            # of a marked lead-in ("(3) ... records:" then "(4)"; "(h) ...:"
            # then "(i)" read as the letter after "h").
            # A bullet lead-in followed by the same bullet: the blocks are its
            # siblings, and layout does not bound a list under it.
            if lead is not None and any(
                c[0] == k
                and (
                    (c[1] is None and o is None)
                    or (c[1] is not None and o is not None and c[1] == o + 1)
                )
                for c in candidates
                for k, o in lead.candidates
            ):
                break
            choice = next((c for c in candidates if c[1] in (None, 1)), None)
            if choice is None:
                break
            run_kind, run_ordinal = choice
            items.append([block.body_start, block.end])
            continue
        # A sibling has the run's kind and a later ordinal (a source may skip
        # a letter); the next ordinal is preferred when a label has two
        # readings, such as "(i)" after "(h)".
        siblings = [
            c
            for c in candidates
            if c[0] == run_kind
            and (run_ordinal is None or (c[1] is not None and c[1] > run_ordinal))
        ]
        sibling = next(
            (
                c
                for c in siblings
                if run_ordinal is not None and c[1] == run_ordinal + 1
            ),
            siblings[0] if siblings else None,
        )
        if sibling is not None:
            run_ordinal = sibling[1]
            nested = None
            items.append([block.body_start, block.end])
            continue
        inner = next(
            (
                c
                for c in candidates
                if c[0] != run_kind
                and (
                    c[1] in (None, 1)
                    or (
                        nested is not None
                        and c[0] == nested[0]
                        and nested[1] is not None
                        and c[1] == nested[1] + 1
                    )
                )
            ),
            None,
        )
        if inner is None:
            break
        nested = inner
        items[-1][1] = block.end
    return tuple(
        (start, _section_heading_end(source_text, start, end)) for start, end in items
    )


def read_source_lists(source_text: str) -> tuple[SourceList, ...]:
    """Every colon lead-in with a marked item run directly under it."""

    blocks = _blocks(source_text)
    lists: list[SourceList] = []
    for index, block in enumerate(blocks):
        if not _ends_with_colon(source_text[block.start : block.end]):
            continue
        items = _item_run(source_text, blocks, index)
        if not items:
            continue
        lead_start = _lead_in_start(source_text, block)
        lead_text = source_text[lead_start : block.end]
        lists.append(
            SourceList(
                lead_in=(lead_start, block.end),
                items=items,
                conjunctive=_ALL_EACH_BOTH.search(lead_text) is not None,
                paragraph=(block.body_start, block.end),
            )
        )
    return tuple(lists)


# -- rule graph ----------------------------------------------------------------


def _strings(node: Any) -> Iterable[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, Mapping):
        for value in node.values():
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)


def _formula_texts(rule: Mapping[str, Any]) -> Iterable[str]:
    for key in ("formula", "indexed_by"):
        if isinstance(rule.get(key), str):
            yield rule[key]
    versions = rule.get("versions")
    if isinstance(versions, list):
        for version in versions:
            if isinstance(version, Mapping) and isinstance(version.get("formula"), str):
                yield version["formula"]
    if "derived_relation" in rule:
        yield from _strings(rule["derived_relation"])


def _excerpts(rule: Mapping[str, Any], citation_path: str) -> list[str]:
    metadata = rule.get("metadata")
    proof = metadata.get("proof") if isinstance(metadata, Mapping) else None
    if not isinstance(proof, Mapping):
        proof = rule.get("proof")
    atoms = proof.get("atoms") if isinstance(proof, Mapping) else None
    found: list[str] = []
    for atom in atoms if isinstance(atoms, list) else ():
        source = atom.get("source") if isinstance(atom, Mapping) else None
        if not isinstance(source, Mapping):
            continue
        excerpt = source.get("excerpt")
        path = str(source.get("corpus_citation_path") or "").strip("/").lower()
        if isinstance(excerpt, str) and excerpt.strip() and path == citation_path:
            found.append(excerpt.strip())
    return found


def _declared_outputs(module: Any) -> set[str]:
    names: set[str] = set()
    if not isinstance(module, Mapping):
        return names
    for key in ("outputs", "deferred_outputs"):
        entries = module.get(key)
        for entry in entries if isinstance(entries, list) else ():
            value = entry
            if isinstance(entry, Mapping):
                value = entry.get("output") or entry.get("name")
            if isinstance(value, str) and value.strip():
                tail = value.strip().rsplit("#", 1)[-1]
                names.add(tail)
                names.add(tail.rsplit("/", 1)[-1])
    return names


def _overlaps(spans: Sequence[tuple[int, int]], target: tuple[int, int]) -> bool:
    """Whether a span overlaps ``target``; ``spans`` is sorted by start."""

    # Only spans that start before the target ends can overlap it.
    index = bisect.bisect_left(spans, (target[1],))
    return any(end > target[0] for _start, end in spans[:index])


def _excerpt_spans(
    source_text: str, excerpt: str
) -> tuple[tuple[tuple[tuple[int, int], ...], ...], bool]:
    """The source spans of one excerpt, as proof validation locates it, and
    whether the excerpt was located only by its pieces.

    An excerpt that the source does not print as written is read as its
    pieces between ellipses (older modules quote that way, also with a
    leading or trailing ellipsis); each piece is located on its own, and the
    excerpt is located only when every piece is. An excerpt that is not
    located returns no spans.
    """

    found = _source_proof_evidence_spans(
        source_text=source_text, evidence_text=excerpt
    ) or _typographic_source_evidence_spans(
        source_text=source_text, evidence_text=excerpt
    )
    if found:
        return (found,), False
    # Pieces between ellipses: the caller counts them toward a join only.
    pieces = [piece.strip() for piece in re.split(r"\.\.\.|…", excerpt)]
    located = tuple(
        _source_proof_evidence_spans(source_text=source_text, evidence_text=piece)
        for piece in pieces
        if piece
    )
    if len(pieces) < 2 or not located or not all(located):
        return (), True
    return located, True


def _item_citations(
    source_list: SourceList, spans: Mapping[str, Sequence[tuple[int, int]]]
) -> dict[str, frozenset[int]]:
    cites = {
        name: frozenset(
            index
            for index, item in enumerate(source_list.items)
            if _overlaps(located, item)
        )
        for name, located in spans.items()
    }
    return {name: cited for name, cited in cites.items() if cited}


_FORMULA_WORDS = frozenset(
    {"and", "or", "not", "if", "else", "elif", "in", "is", "true", "false"}
    | {"True", "False", "None"}
)


def _operands(text: str) -> set[str]:
    return {name for name in formula_identifiers(text) if name not in _FORMULA_WORDS}


def _is_constant(rule: Mapping[str, Any]) -> bool:
    """A rule whose formulas read nothing (a literal such as ``false``)."""

    texts = list(_formula_texts(rule))
    return bool(texts) and not any(_operands(text) for text in texts)


def _is_unread_gate(
    name: str,
    rule: Mapping[str, Any],
    source_list: SourceList,
    *,
    readers: set[str],
    outputs: set[str],
    spans_any: Sequence[tuple[int, int]],
    spans_unique: Sequence[tuple[int, int]],
) -> bool:
    """A derived Judgment that cites the lead-in and that nothing reads.

    It cites the lead-in by an excerpt the source prints once and cites no
    text after the last item, so it cites no text that the local reading
    did not reach. It may also cite items.
    """

    return (
        str(rule.get("dtype") or "").strip() == "Judgment"
        and name not in readers
        and name not in outputs
        and _overlaps(spans_unique, source_list.lead_in)
        and all(start < source_list.items[-1][1] for start, _ in spans_any)
    )


def list_lead_in_join_issues(
    payload: Mapping[str, Any],
    source_text: str,
    *,
    corpus_citation_path: str,
) -> tuple[ValidationIssue, ...]:
    """Typed refusals for source lists whose lead-in is not joined."""

    rules = payload.get("rules")
    if not isinstance(rules, list):
        return ()
    named = {
        str(rule.get("name")).strip(): rule
        for rule in rules
        if isinstance(rule, Mapping) and str(rule.get("name") or "").strip()
    }
    derived = {
        name
        for name, rule in named.items()
        if str(rule.get("kind") or "").strip().lower() in _DERIVED_KINDS
    }
    if len(derived) < 2:
        return ()
    lists = read_source_lists(source_text)
    if not lists:
        return ()

    reads = {
        name: {
            identifier
            for text in _formula_texts(rule)
            for identifier in formula_identifiers(text)
            if identifier in named and identifier != name
        }
        for name, rule in named.items()
    }
    readers = {name for targets in reads.values() for name in targets}

    closures: dict[str, frozenset[str]] = {}

    def closure(name: str) -> frozenset[str]:
        if name not in closures:
            seen: set[str] = set()
            todo = list(reads.get(name, ()))
            while todo:
                current = todo.pop()
                if current not in seen:
                    seen.add(current)
                    todo.extend(reads.get(current, ()))
            closures[name] = frozenset(seen)
        return closures[name]

    # A proof excerpt locates every place the source prints it. A refusal
    # rests only on excerpts of derived rules that the source prints once, as
    # written; an excerpt printed more than once (a repeated lead-in such as
    # "An individual who is:"), pieces between ellipses and the excerpts of
    # parameters only ever count toward a join. An excerpt printed many times
    # is not located at every place (it is join evidence nowhere useful).
    citation = corpus_citation_path.strip("/").lower()
    spans_any: dict[str, tuple[tuple[int, int], ...]] = {}
    spans_unique: dict[str, tuple[tuple[int, int], ...]] = {}
    # A rule with an excerpt that is not located may cite text that this
    # reading cannot see; it is never read as a gate.
    unlocated: set[str] = set()
    for name, rule in named.items():
        located: set[tuple[int, int]] = set()
        unique: set[tuple[int, int]] = set()
        for excerpt in _excerpts(rule, citation):
            pieces, by_pieces = _excerpt_spans(source_text, excerpt)
            # An excerpt printed too often is skipped: the rule may cite any
            # of those places, so it is read like an unlocated one.
            if not pieces or any(len(found) > _MAX_OCCURRENCES for found in pieces):
                unlocated.add(name)
                continue
            for found in pieces:
                located.update(found)
                if not by_pieces and len(found) == 1:
                    unique.update(found)
        spans_any[name] = tuple(sorted(located))
        spans_unique[name] = tuple(sorted(unique)) if name in derived else ()
    outputs = _declared_outputs(payload.get("module"))
    constant = {name for name in derived if _is_constant(named[name])}

    def entity(name: str) -> str:
        return str(named[name].get("entity") or "").strip()

    def dtype(name: str) -> str:
        return str(named[name].get("dtype") or "").strip()

    def connected(left: str, right: str) -> bool:
        return left == right or left in closure(right) or right in closure(left)

    refusals: list[ValidationIssue] = []
    for source_list in lists:
        lead_citers = {
            name for name in derived if _overlaps(spans_any[name], source_list.lead_in)
        }
        paragraph_citers = {
            name for name in named if _overlaps(spans_any[name], source_list.paragraph)
        }
        # Evidence that refuses: non-constant derived rules that cite an item
        # by a unique excerpt. Evidence that joins: any rule that may cite an
        # item.
        item_rules = {
            name: cited
            for name, cited in _item_citations(source_list, spans_unique).items()
            if name not in constant
        }
        item_any = _item_citations(source_list, spans_any)

        def covered(name: str) -> frozenset[int]:
            return frozenset().union(
                *(
                    item_any.get(member, frozenset())
                    for member in {name, *closure(name)}
                )
            )

        def shared_paragraph_rule(members: Iterable[str]) -> bool:
            """One rule that cites the lead-in's paragraph is read, for each
            cited item, by a member that cites that item."""

            members = list(members)
            cited = frozenset().union(*(item_rules[m] for m in members))
            return bool(cited) and any(
                all(
                    any(
                        shared in closure(member)
                        for member in members
                        if index in item_rules[member]
                    )
                    for index in cited
                )
                for shared in paragraph_citers
            )

        form: str | None = None
        detail = ""
        # An item rule is joined to the lead-in when it cites the lead-in
        # itself or has a read path to a rule that cites it.
        unjoined = sorted(
            name
            for name in item_rules
            if not any(connected(name, citer) for citer in lead_citers)
        )
        # The split reads the condition items: Judgment item rules, one of
        # them with no read path to a lead-in citer, that no rule joins. A
        # count, an amount, a date or a text item is a value, not a condition.
        # The join test below implies two or more condition rules on two or
        # more items: one rule, or rules on one item, each cover all cited.
        conditions = {
            name: cited
            for name, cited in item_rules.items()
            if dtype(name) == "Judgment"
        }
        if source_list.conjunctive and any(name in conditions for name in unjoined):
            cited = frozenset().union(*conditions.values())
            unjoined_conditions = [name for name in unjoined if name in conditions]
            if not any(
                covered(name) >= cited for name in derived
            ) and not shared_paragraph_rule(conditions):
                form = "split"
                detail = (
                    "the lead-in states that all of the items apply, but the items "
                    f"are encoded in {len(conditions)} condition rules "
                    f"({', '.join(f'`{n}`' for n in sorted(conditions))}) that no "
                    "rule reads together, and "
                    f"{', '.join(f'`{n}`' for n in unjoined_conditions)} "
                    f"{'has' if len(unjoined_conditions) == 1 else 'have'} no read path "
                    "to a rule that cites the lead-in"
                )
        if form is None:
            for gate in sorted(lead_citers - unlocated):
                if not _is_unread_gate(
                    gate,
                    named[gate],
                    source_list,
                    readers=readers,
                    outputs=outputs,
                    spans_any=spans_any[gate],
                    spans_unique=spans_unique[gate],
                ):
                    continue
                # An item rule is loose when it has no read path to or from
                # any rule that cites the lead-in (the gate included).
                own = item_any.get(gate, frozenset())
                loose = sorted(
                    name
                    for name in unjoined
                    # An item rule on items that the gate also cites is not
                    # loose only when a rule reads it or it is an output:
                    # proof citations alone do not apply the lead-in.
                    if not (
                        item_rules[name] <= own and (name in readers or name in outputs)
                    )
                    # A count or an amount on another entity than the gate may
                    # take the gate's result as an aggregated input (a sum
                    # over members), which is not a formula read that this
                    # check sees. Any other item rule on another entity (a
                    # condition, a date, a text) still needs a read path.
                    and not (
                        entity(name)
                        and entity(gate)
                        and entity(name) != entity(gate)
                        and dtype(name) in _AMOUNT_DTYPES
                    )
                )
                if loose and shared_paragraph_rule(loose):
                    loose = []
                if loose:
                    form = "unread-gate"
                    detail = (
                        f"the unread Judgment `{gate}` cites the lead-in, but the "
                        f"item rule(s) {', '.join(f'`{n}`' for n in loose)} have no "
                        f"read path to or from `{gate}`, so the lead-in governs "
                        "nothing"
                    )
                    break
        if form is None:
            continue
        lead_start, lead_end = source_list.lead_in
        lead_text = re.sub(r"\s+", " ", source_text[lead_start:lead_end]).strip()
        shown = lead_text if len(lead_text) <= 200 else lead_text[:197] + "..."
        refusals.append(
            ValidationIssue(
                "[complete-source-unit:list] The source list introduced by "
                f"`{shown}` ({len(source_list.items)} marked items) is not "
                f"joined to its lead-in: {detail}. Encode one rule that applies "
                "the lead-in to its items: it reads the item rules, or the item "
                "rules read it, and its proof cites the lead-in.",
                check=CHECK_LIST_LEAD_IN_UNJOINED,
                subject=IssueSubject(
                    citation=corpus_citation_path or None,
                    clause=shown,
                    span=f"{lead_start}:{lead_end}",
                ),
                expected="one rule that joins the lead-in and its items",
                found=form,
                evidence=shown,
            )
        )
    return tuple(refusals)
