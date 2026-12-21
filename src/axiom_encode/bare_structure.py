"""Conservative recognition of outlines whose labels occupy separate lines.

The walk authenticates a whole outline before exposing any marker offsets. A
partial walk is unsafe: a skipped duplicate, a table cell, or a broken sequence
could make a later number appear to be a subsection label.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class BareLabel:
    token: str
    path: tuple[str, ...]
    start: int
    marker_end: int
    end: int
    # False for a root that only the ordered walk, not the text, places: a
    # root after the highest subsection the section cites. Its outline
    # position stands, but its number stays a source obligation.
    proven: bool = True


_NUMBER = re.compile(r"([1-9]\d*)([A-Z]?)\Z")
_NUMERIC_TOKEN = re.compile(r"\d[\dA-Za-z]*\Z")
_LETTER = re.compile(r"[a-z]+\Z")
_ROMAN = re.compile(
    r"(?=[ivxlcdm]+\Z)m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})\Z"
)
_TABLE = re.compile(r"\b(?:table|tabular|columns?|rows?|grid)\b", re.IGNORECASE)
_PARENTHETICAL = re.compile(r"^\s*\((?:[1-9]\d*[A-Z]?|[a-z]+)\)(?:\s|$)")
_LIST_INTRO = re.compile(r"[:—–-](?:\s+(?:and|or))?\s*$")
_SENTENCE_END = re.compile(r"[.;:—–-](?:\s+(?:and|or))?\s*$")
_PREDICATE = re.compile(
    r"\b(?:is|are|must|shall|may|has|have|applies|apply|means|includes|"
    r"overrides|does|do|was|were|can|cannot|will|ends|ceases|continues|"
    r"requires|entitles|prohibits|permits|provides)\b"
)
_NUMERIC_SUBJECT_INTRO = re.compile(
    r"^(?:a|an|the|another|this|these|those|he|she|it|they|you|we)\s+",
    re.IGNORECASE,
)
_NUMERIC_LOCAL_PREDICATE = re.compile(_PREDICATE.pattern, re.IGNORECASE)
_TEMPORAL_UNIT = (
    r"(?:seconds?|minutes?|hours?|days?|weeks?|fortnights?|months?|quarters?|"
    r"years?|decades?|centur(?:y|ies)|millenni(?:um|a))"
)
_NUMERIC_TEMPORAL_FREQUENCY = re.compile(
    r"^(?:a|an|the|another|this|these|those)\s+(?:(?:whole|entire)\s+)?"
    + _TEMPORAL_UNIT
    + r"\b",
    re.IGNORECASE,
)
_NUMERIC_DISTRIBUTIVE_POSSESSION = re.compile(
    r"^each\s+(?P<subject>[A-Za-z][A-Za-z ’'-]{0,159}?)\s+has\s+"
    r"(?:a|an|the)\s+\S",
    re.IGNORECASE,
)
_NUMERIC_CONDITIONAL_INTRO = re.compile(
    r"^(?:if|unless|where|when|whenever|while|whether)\s+", re.IGNORECASE
)
_NUMERIC_DISCOURSE_INTRO = re.compile(
    r"^(?:however|otherwise|accordingly|therefore)(?:,\s+|\s+)", re.IGNORECASE
)
_NUMERIC_SCOPE_INTRO = re.compile(r"^in\s+this\s+section,\s+", re.IGNORECASE)
_NUMERIC_NAMED_MAIN_CLAUSE = re.compile(
    r"^[A-Z]{2,16}\s+(?:must|shall|may|can|cannot|will)\s+"
)
_NUMERIC_RELATIVE_SUBJECT = re.compile(
    r"\b(?:which|that|who|whom|whose|where|when)\b", re.IGNORECASE
)
# A follower headed by cited legal units, such as `Sections 219 and 436 do not
# apply ...`. It is admitted only inside a self-cited complete section.
_NUMERIC_LEGAL_SUBJECT = re.compile(
    r"^(?:sections?|subsections?|paragraphs?|clauses?|subclauses?|parts?|"
    r"schedules?|chapters?|regulations?|articles?)\s+"
    r"[1-9]\d*[A-Z]*(?:\([A-Za-z0-9]+\))*"
    r"(?:\s*(?:,\s*(?:(?:and|or)\s+)?|(?:and|or|to)\s+)"
    r"[1-9]\d*[A-Z]*(?:\([A-Za-z0-9]+\))*)*\s+",
    re.IGNORECASE,
)
# The statutory body of exactly one section: `<jurisdiction>/statute/.../
# section/<id>`, with an ordinary section number (`220`, `32a`, `dg-18`), no
# subsection fragment or anchor, and no schedule, appendix, annex, table,
# form, repealed or nested-section segment. Only such a body must contain
# every subsection it cites.
_COMPLETE_SECTION_PATH = re.compile(
    r"[a-z]{2}(?:-[a-z]{2})?/statute/"
    r"(?:(?![a-z0-9-]*(?:sch|appendix|annex|table|form|repeal|section))"
    r"[a-z0-9-]+/)*"
    r"section/(?:[a-z]{1,3}-)?[0-9]+[A-Za-z]{0,3}"
)
_SUBSECTION_REFERENCE = re.compile(
    r"\bsubsections?\s+(?P<labels>\([1-9]\d*[A-Z]?\)"
    r"(?:\s*(?:,\s*(?:(?:and|or)\s+)?|(?:and|or|to)\s+)\([1-9]\d*[A-Z]?\))*)",
    re.IGNORECASE,
)
_REFERENCE_LABEL = re.compile(r"\((?P<label>[1-9]\d*[A-Z]?)\)")
# A reference qualified by another unit (`subsection (2) of section 71`) does
# not name a unit of this section.
_QUALIFIED_REFERENCE_SUFFIX = re.compile(r"\s*(?:of|in)\b", re.IGNORECASE)
# Words that could make a citation address another unit, quote or amend text,
# or describe the numbers as values. Each form is listed, so each is tested.
# Table words are absent: main's walk already rejects any text naming them.
_FOREIGN_REFERENCE_WORDS = (
    # Other units and instruments.
    "s", "ss", "sch", "section", "sections", "act", "acts", "code", "codes",
    "title", "titles", "statute", "statutes", "law", "laws", "ordinance",
    "ordinances", "order", "orders", "decree", "decrees", "instrument",
    "instruments", "provision", "provisions", "schedule", "schedules", "part",
    "parts", "subpart", "subparts", "division", "divisions", "subdivision",
    "subdivisions", "chapter", "chapters", "article", "articles", "paragraph",
    "paragraphs", "subparagraph", "subparagraphs", "clause", "clauses",
    "subclause", "subclauses", "item", "items", "rule", "rules", "regulation",
    "regulations",
    # Amendment verbs.
    "replace", "replaces", "replaced", "insert", "inserts", "inserted",
    "repeal", "repeals", "repealed", "omit", "omits", "omitted", "substitute",
    "substitutes", "substituted", "amend", "amends", "amended", "amendment",
    "amendments", "following",
    # Value words.
    "size", "sizes", "figure", "figures", "number", "numbers", "numeral",
    "numerals", "count", "counts", "persons", "people",
)  # fmt: skip
_FOREIGN_REFERENCE_SYMBOLS = '"“”‘’«»§¶'
_FOREIGN_REFERENCE_CONTEXT = re.compile(
    r"\b(?:"
    + "|".join(_FOREIGN_REFERENCE_WORDS)
    + r")\b|["
    + re.escape(_FOREIGN_REFERENCE_SYMBOLS)
    + "]",
    re.IGNORECASE,
)
# Any other parenthesized spelling of a root, glued, spaced or full-width.
_ROOT_MARKER = r"[(（]\s*({})\s*[)）]"


def _own_subsection_references(
    text: str, root_spans: list[tuple[int, int]]
) -> tuple[set[str], bool]:
    """Labels this text cites as its own subsections, and whether all are clean.

    The second value is false when any unqualified subsection reference sits in
    a root unit, children included, whose text could address another unit,
    amend or quote text, or call the numbers values; such text proves nothing.
    """
    labels: set[str] = set()
    root_starts = [start for start, _end in root_spans]
    clean_units: set[int] = set()
    for reference in _SUBSECTION_REFERENCE.finditer(text):
        if _QUALIFIED_REFERENCE_SUFFIX.match(text, reference.end()):
            continue
        index = bisect_right(root_starts, reference.start()) - 1
        if index < 0:
            return set(), False
        if index not in clean_units:
            # A reference holds none of these words itself, so one search of
            # the whole unit covers every reference inside it.
            if _FOREIGN_REFERENCE_CONTEXT.search(text, *root_spans[index]):
                return set(), False
            clean_units.add(index)
        labels.update(
            label["label"]
            for label in _REFERENCE_LABEL.finditer(reference.group("labels"))
        )
    return labels, True


def _self_cited_numeric_roots(
    text: str, labels: list[BareLabel], *, first_line_is_label: bool
) -> set[str] | None:
    """The bare roots a complete section's text cites as its own subsections.

    A complete section that cites its own `subsection (N)` contains that
    subsection. When no other `(N)` marker exists and the walk is a single
    ordered outline from the first line, the bare root `N` is the only unit
    that can be subsection N, and the roots before it are subsections 1 to
    N - 1. Nothing proves the roots after the highest cited one, so callers
    keep their numbers. Returns ``None`` when the text proves nothing.

    Repealed subsections: the NZ corpus drops a repealed subsection from its
    section's text entirely, with no label line and no tombstone. A repeal
    before a live subsection therefore leaves a gap in the bare roots
    (`1`, `3`, `4`), and the ordered walk rejects the gap before this proof
    runs, so it proves nothing and callers keep main's numbers. The proof can
    go wrong only if a stray bare number fills the gap exactly. Bodies the
    corpus resolver composes from descendant rows also drop repealed rows,
    but they join chunks with blank lines, which the walk rejects too.
    """
    if not first_line_is_label:
        return None
    roots = [label for label in labels if len(label.path) == 1]
    root_spans = [
        (
            root.marker_end,
            roots[index + 1].start if index + 1 < len(roots) else len(text),
        )
        for index, root in enumerate(roots)
    ]
    cited, clean = _own_subsection_references(text, root_spans)
    tokens = {root.token for root in roots}
    if not clean or not cited or not cited <= tokens:
        return None
    # Positions of the label parentheses inside subsection references; any
    # other spelling of a root marker could be the cited subsection itself.
    cited_markers = {
        reference.start("labels") + label.start()
        for reference in _SUBSECTION_REFERENCE.finditer(text)
        for label in _REFERENCE_LABEL.finditer(reference.group("labels"))
    }
    # One pass for every root token keeps the scan linear in the text.
    root_marker = re.compile(
        _ROOT_MARKER.format("|".join(map(re.escape, sorted(tokens, key=len)[::-1])))
    )
    if not all(
        marker.start() in cited_markers for marker in root_marker.finditer(text)
    ):
        return None
    return cited


def _legal_subject_follower(text: str) -> bool:
    subject = _NUMERIC_LEGAL_SUBJECT.match(text)
    return bool(subject and _NUMERIC_LOCAL_PREDICATE.match(text, subject.end()))


def is_complete_section_path(corpus_citation_path: str) -> bool:
    return bool(_COMPLETE_SECTION_PATH.fullmatch(corpus_citation_path or ""))


# Neither a definition's term nor the text after its comma ends in a space
# or tab. Wherever ``[ \t]*,`` or ``[ \t]+means`` can start inside a run of
# spaces and tabs, it can also start at the run's first character, right
# after the character before the run, and the lazy repeat reaches that end
# first. So each lazy repeat ends only at another character, and the run
# after it has one way through the pattern. When a lazy repeat could end
# anywhere inside a run, the run split n + 1 ways between the repeat and the
# whitespace after it, so a line that failed after the run backtracked
# quadratically in the run.
# tests/test_whitespace_run_patterns.py holds both patterns to the matches of
# the ones they replaced.
_DEFINITION = re.compile(
    r"^[ \t]*(?P<term>[^\W\d_]"
    r"(?:(?:[^\W_]|[ \t'’()/-])*?(?:[^\W_]|['’()/-]))??)"
    r"(?:[ \t]*,(?:[^\n|]*?[^ \t\n|])??)?[ \t]+means\b",
    re.MULTILINE,
)
# The header's term can also start inside the line's indent. The one match
# whose term ends in a space is the second alternative's: when two or more
# spaces or tabs open the line before "means" and the first alternative
# finds no match, the term is the next-to-last of them. Spelled as
# ``^[ \t]*(?P<term>[^|\r\n]+?)[ \t]+means``, the indent, the term and the
# whitespace before "means" could each take part of one run, which made a
# line that failed after its indent cubic in the indent.
_DEFINITION_HEADER = re.compile(
    r"^[ \t]*(?P<term>[^ \t|\r\n](?:[^|\r\n]*?[^ \t|\r\n])??"
    r"|[ \t](?=[ \t]means\b))[ \t]+means\b"
)
_ROW_CAPTION = re.compile(
    r"^(?:number|count|amount|rate|percentage|year|annual|weekly|monthly|"
    r"first|second|third|fourth|fifth|total|subtotal)\b",
    re.IGNORECASE,
)
_NUMERIC_CONTINUATION = re.compile(
    r"^(?:%|(?:" + _TEMPORAL_UNIT + r"|child(?:ren)?|persons?|people|members?|"
    r"depend[ae]nts?|percent|per\s+cent|dollars?|cents?|or\s+more)\b)",
    re.IGNORECASE,
)
_VALUE_INTRO = re.compile(
    r"\b(?:is|are|equals?|totals?|(?:as )?follows|as shown|"
    r"(?:given|set out|specified|prescribed|listed) below|the following|"
    r"number|count|amount|rate|percentage|year|total|value)"
    r"[.;:—–-]?\s*$",
    re.IGNORECASE,
)
_VALUE_CONTEXT = re.compile(
    r"\b(?:lists?|entries|following|below|listed|shown|"
    r"(?:this|that|as|so)\s+many)\b",
    re.IGNORECASE,
)
_QUANTITY_NOUN = (
    r"(?:counts?|amounts?|rates?|percentages?|numbers?|years?|"
    r"totals?|values?|figures?|columns?|rows?|quantit(?:y|ies)|"
    r"limits?|ceilings?|caps?|thresholds?|maximums?|maxima|minimums?|minima)"
)
_UNRESOLVED_QUANTITY = re.compile(rf"\b{_QUANTITY_NOUN}\b", re.IGNORECASE)
_QUANTITY_ASSIGNMENT = re.compile(
    _QUANTITY_NOUN + r"(?:\s+of\s+[A-Za-z ’'-]{1,120})?"
    r"\s+(?:is|are|equals?|totals?)\s+\$?\d+(?:\.\d+)?(?:%|\b)",
    re.IGNORECASE,
)
_LINE_ENDINGS = "\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029"
_VARIABLE_INTRO = re.compile(
    r"\b(?:where|formula|symbols?|variables?)\b", re.IGNORECASE
)
_VARIABLE_MEANING = re.compile(r"^(?:is|means|represents|denotes|equals)\b")
_VARIABLE_EXPRESSION = re.compile(r"\b[a-zA-Z]\s*(?:[+*/÷×=]|−|\s-\s)")
_REFERENCE_INTRO = re.compile(
    r"\b(?:sections?|subsections?|paragraphs?|subparagraphs?|clauses?|"
    r"subclauses?|parts?|schedules?|chapters?|regulations?|articles?|see)\s*$",
    re.IGNORECASE,
)


def _roman_value(token: str) -> int | None:
    if not _ROMAN.fullmatch(token):
        return None
    values = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
    total = 0
    previous = 0
    for letter in reversed(token):
        value = values[letter]
        total += -value if value < previous else value
        previous = max(previous, value)
    return total


def _ordinal(token: str, kind: str) -> tuple[int, int] | None:
    if kind == "number":
        match = _NUMBER.fullmatch(token)
        if match and len(match[1]) <= 9:
            return int(match[1]), ord(match[2]) - 64 if match[2] else 0
    elif kind == "roman":
        value = _roman_value(token)
        if value is not None:
            return value, 0
    elif len(token) <= 32 and _LETTER.fullmatch(token):
        value = 0
        for letter in token:
            value = value * 26 + ord(letter) - 96
        return value, 0
    return None


def _successor(
    previous: str, current: str, kind: str, *, numbered_letters: bool = False
) -> bool:
    earlier = _ordinal(previous, kind)
    later = _ordinal(current, kind)
    if earlier is None or later is None:
        return False
    if later == (earlier[0] + 1, 0):
        return True
    if kind == "number":
        return later == (earlier[0], earlier[1] + 1)
    if kind == "letter" and not numbered_letters:
        # NZ insertions retain the original sibling's label: c, ca, cb, d.
        # Also admit ordinary multi-letter numbering: ... z, aa, ab, ... .
        return current == previous + "a" or (
            len(previous) > 1
            and current == chr(ord(previous[0]) + 1)
            and previous[0] != "z"
        )
    return False


def _is_token(line: str) -> bool:
    return bool(
        _NUMERIC_TOKEN.fullmatch(line)
        or _LETTER.fullmatch(line)
        or _ROMAN.fullmatch(line)
    )


def _numeric_main_clause_has_subject(text: str) -> bool:
    """Use only the first comma-bounded clause's own subject and predicate."""
    clause = text.split(",", 1)[0]
    if _NUMERIC_TEMPORAL_FREQUENCY.match(clause):
        return False
    subject = _NUMERIC_SUBJECT_INTRO.match(clause)
    if subject is None:
        return False
    predicate = _NUMERIC_LOCAL_PREDICATE.search(clause, subject.end())
    if predicate is None or _NUMERIC_RELATIVE_SUBJECT.search(
        clause, subject.end(), predicate.start()
    ):
        return False
    introduction = subject.group().strip().casefold()
    if introduction in {"a", "an", "the", "another"} and not re.search(
        r"[^\W\d_]", clause[subject.end() : predicate.start()]
    ):
        return False
    return not (
        introduction in {"a", "an"}
        and predicate.group().casefold() in {"are", "were", "have"}
    )


def _numeric_follower_is_independent_prose(text: str) -> bool:
    """Require a subject, not a quantity's noun or relative continuation."""
    possession = _NUMERIC_DISTRIBUTIVE_POSSESSION.match(text)
    if possession is not None:
        subject = possession.group("subject")
        return not (
            _PREDICATE.search(subject.lower())
            or _NUMERIC_RELATIVE_SUBJECT.search(subject)
        )
    if _NUMERIC_SUBJECT_INTRO.match(text):
        return _numeric_main_clause_has_subject(text)
    discourse = _NUMERIC_DISCOURSE_INTRO.match(text)
    if discourse is not None:
        return _numeric_main_clause_has_subject(text[discourse.end() :])
    scope = _NUMERIC_SCOPE_INTRO.match(text)
    if scope is not None:
        remainder = text[scope.end() :]
        return bool(
            _numeric_main_clause_has_subject(remainder) or _DEFINITION.match(remainder)
        )
    if _NUMERIC_CONDITIONAL_INTRO.match(text):
        # A conditional fragment can qualify an operative count. Only an
        # independently headed clause after the final comma supplies evidence
        # of a new subsection. Earlier commas may introduce appositives inside
        # the condition; unsupported complex main clauses retain obligations.
        _condition, comma, remainder = text.rpartition(",")
        if comma and remainder[:1].isspace():
            remainder = remainder.lstrip()
            return bool(
                _numeric_main_clause_has_subject(remainder)
                or _NUMERIC_NAMED_MAIN_CLAUSE.match(remainder)
            )
    return False


def bare_outline(
    text: str, *, corpus_citation_path: str = "", _nz_example_prefix: bool = False
) -> tuple[BareLabel, ...] | None:
    """Return one positively ordered outline, otherwise retain all obligations.

    All token-shaped lines participate in the walk, including lines whose
    follower cannot authenticate a label. Never silently skip one. Explicit
    table evidence, mixed parenthetical layouts, gaps, and duplicate labels
    reject the entire interpretation. Numeric-only prose lists lack evidence
    distinguishing subsection labels from count/table entries and are retained.

    One exception needs positive evidence from the text itself. When
    ``corpus_citation_path`` names one complete section and the section cites
    its own ``subsection (N)`` for a bare root N (see
    ``_self_cited_numeric_roots``), a root follower may be headed by cited
    legal units. Every other check holds, including the nested-label one.
    The citation proves only the cited roots and the roots before them: a
    later root, and everything under it, is returned with ``proven=False``,
    so ``mask_bare_labels`` keeps its number and ``slice_bare_path`` refuses
    it.
    """
    section_scope = is_complete_section_path(corpus_citation_path)
    legal_subject_roots = False
    local_override = False
    lines = text.splitlines(keepends=True)
    starts: list[int] = []
    offset = 0
    for line in lines:
        starts.append(offset)
        offset += len(line)
    candidates = [index for index, line in enumerate(lines) if _is_token(line.strip())]
    if not candidates:
        return None
    if any(
        _NUMERIC_TOKEN.fullmatch(token := lines[index].strip())
        and _NUMBER.fullmatch(token) is None
        for index in candidates
    ):
        # Unknown numeric spellings may name a sibling rather than continue
        # the preceding paragraph. Retain them without inventing legal paths.
        return None
    if any(
        "\t" in line or "|" in line or _TABLE.search(line) or _PARENTHETICAL.match(line)
        for line in lines
    ):
        return None
    for index in candidates:
        if index:
            if _REFERENCE_INTRO.search(lines[index - 1].strip()):
                # A wrapped citation can imitate the next sibling ordinal.
                # Its referenced label remains running text, not a child unit.
                return None
            # Formula variables can look exactly like an alphabetic outline.
            # Their symbols are operands, rather than statutory child paths.
            nearby_expression = any(
                _VARIABLE_EXPRESSION.search(line)
                for line in lines[max(0, index - 4) : index]
            )
            if (
                index + 1 < len(lines)
                and _VARIABLE_MEANING.match(lines[index + 1].strip())
                and _VARIABLE_INTRO.search(lines[index - 1].strip())
            ) or nearby_expression:
                return None
    first = lines[candidates[0]].strip()
    root_kind = (
        "number" if _NUMBER.fullmatch(first) else "roman" if first == "i" else "letter"
    )
    kinds = {
        "number": ("number", "letter", "roman"),
        "letter": ("letter", "roman"),
        "roman": ("roman",),
    }[root_kind]
    stack: list[str] = []
    numbered_letters: list[bool] = []
    labels: list[BareLabel] = []
    for candidate_number, index in enumerate(candidates):
        token = lines[index].strip()
        if index + 1 >= len(lines):
            return None
        following = lines[index + 1].strip()
        if (
            not following
            or _is_token(following)
            or not re.search(r"[A-Za-z]", following)
        ):
            return None
        before = lines[index - 1].strip() if index else ""
        options = [
            level
            for level in range(len(stack) - 1, -1, -1)
            if _successor(
                stack[level],
                token,
                kinds[level],
                numbered_letters=numbered_letters[level],
            )
        ]
        child_level = len(stack)
        if (
            child_level < len(kinds)
            and _ordinal(token, kinds[child_level]) == (1, 0)
            and (not stack or _LIST_INTRO.search(before))
        ):
            options.append(child_level)
        # Competing sibling/descent readings are an ambiguity, not a choice.
        if len(options) != 1:
            return None
        depth = options[0]
        if depth == 0 and root_kind == "number":
            independent = _numeric_follower_is_independent_prose(following)
            if _nz_example_prefix:
                override = _NZ_SUBCLAUSE_OVERRIDE.fullmatch(following)
                if override:
                    references = {
                        (override[f"root{side}"], override[f"child{side}"])
                        for side in (1, 2)
                    }
                    independent = len(references) == 2 and references <= {
                        label.path for label in labels
                    }
                    local_override |= independent
                elif index == 0 and following.startswith("The amount of "):
                    # A list chapeau can leave its predicate to its children.
                    # The local subclause override must prove those children
                    # and this root belong to the regulation before we return.
                    independent = (
                        _LIST_INTRO.search(following) is not None
                        and index + 2 < len(lines)
                        and lines[index + 2].strip() == "a"
                    )
            # Provisional: the self-citation proof below must still hold.
            cited_unit_subject = (
                not independent and section_scope and _legal_subject_follower(following)
            )
            legal_subject_roots = legal_subject_roots or cited_unit_subject
            # Numeric labels must head complete prose rather than table/list
            # captions; a number embedded in a sentence cannot start a sibling.
            # Intervening unlabelled lines could introduce a count or table, so
            # they cannot authenticate a numeric sibling even if it is ordered.
            if (
                not _SENTENCE_END.search(following)
                or len(re.findall(r"[A-Za-z]+", following)) < 3
                or not _PREDICATE.search(following)
                # A noun-headed follower can complete an operative count,
                # even with a predicate and a child list of its own. Require
                # positive independent prose, rather than enumerating nouns.
                or not (independent or cited_unit_subject)
                or _ROW_CAPTION.match(following)
                # A unit/count follower can complete an operative quantity,
                # even when the remainder is a full predicate sentence.
                or _NUMERIC_CONTINUATION.match(following)
                or (index and not _SENTENCE_END.search(before))
                # A dangling introduction may be completed by an operative
                # count. It cannot authenticate a new numeric subsection.
                or (index and _LIST_INTRO.search(before))
                or (
                    index
                    and (
                        _VALUE_INTRO.search(before)
                        or _VALUE_CONTEXT.search(before)
                        or any(
                            not _QUANTITY_ASSIGNMENT.match(before, quantity.start())
                            for quantity in _UNRESOLVED_QUANTITY.finditer(before)
                        )
                        or _ROW_CAPTION.match(before)
                    )
                )
                or (
                    candidate_number
                    and index - 1 != candidates[candidate_number - 1] + 1
                )
            ):
                return None
        elif not stack and index and not _LIST_INTRO.search(before):
            return None
        numbering = depth < len(stack) and (
            numbered_letters[depth] or (stack[depth] == "z" and token == "aa")
        )
        stack = stack[:depth] + [token]
        numbered_letters = numbered_letters[:depth] + [numbering]
        labels.append(
            BareLabel(
                token,
                tuple(stack),
                starts[index],
                starts[index] + len(lines[index].rstrip(_LINE_ENDINGS)),
                len(text),
            )
        )
    if len(labels) < 2 or (_nz_example_prefix and not local_override):
        return None
    if root_kind == "number" and not any(len(label.path) > 1 for label in labels):
        # Ordered numbers and complete prose do not establish legal identity,
        # and neither does a self-citation alone: a numeric-only list keeps
        # base's obligations.
        return None
    cited: set[str] | None = None
    if legal_subject_roots:
        cited = (
            _self_cited_numeric_roots(
                text, labels, first_line_is_label=candidates[0] == 0
            )
            if section_scope
            else None
        )
        if cited is None:
            # Only the complete section's own subsection citation proves that
            # a legal-unit-headed follower opens a subsection.
            return None
    labelled_text_lines = {index + 1 for index in candidates}
    for index, line in enumerate(lines):
        header = _DEFINITION_HEADER.match(line)
        if (
            index not in labelled_text_lines
            and header is not None
            and re.search(r"[^\W\d_]", header.group("term"))
            and _DEFINITION.match(line) is None
        ):
            # Do not attach an unknown detached definition to the preceding
            # paragraph. Exotic term spellings retain the legacy obligations.
            return None
    result: list[BareLabel] = []
    definition_starts = [
        start for start, _term in bare_definition_headers(text, tuple(labels))
    ]
    introduced_definitions = {
        start
        for start in definition_starts
        if (line_index := bisect_right(starts, start) - 1) > 0
        and _LIST_INTRO.search(lines[line_index - 1].strip())
    }
    root_starts = {label.path: label.start for label in labels if len(label.path) == 1}
    # A subsequent definition is an unlabelled sibling of the enclosing
    # definition, rather than continuation text of its last paragraph.
    next_at_depth = [len(text)] * len(kinds)
    for label in reversed(labels):
        depth = len(label.path) - 1
        end = min(next_at_depth[: depth + 1])
        definition_index = bisect_right(definition_starts, label.marker_end)
        # A detached definition can end the preceding definition's child
        # list. Numeric subsection ancestors retain the later definition.
        # Require a preceding detached head in the same enclosing source
        # unit; a definition inside a labelled paragraph remains its text.
        parent_start = (
            root_starts[label.path[:1]]
            if root_kind == "number" and len(label.path) > 1
            else 0
        )
        prior_definition = bisect_right(definition_starts, label.start) - 1
        if (
            (root_kind != "number" or len(label.path) > 1)
            and definition_index < len(definition_starts)
            and prior_definition >= 0
            and definition_starts[prior_definition] >= parent_start
        ):
            if (
                definition_starts[definition_index] < end
                and definition_starts[definition_index] in introduced_definitions
            ):
                # The preceding child may explicitly introduce this head.
                # Do not move a possibly nested definition to its ancestor.
                return None
            end = min(end, definition_starts[definition_index])
        result.append(replace(label, end=end))
        next_at_depth[depth] = label.start
    ordered = tuple(reversed(result))
    by_path = {label.path: label for label in ordered}
    for label in ordered:
        for depth in range(1, len(label.path)):
            ancestor = by_path[label.path[:depth]]
            if not ancestor.start <= label.start < label.end <= ancestor.end:
                # A detached definition cannot break an ancestor's list and
                # then leave subsequent tokens attached to that ancestor.
                return None
    if cited is not None:
        # The citation proves the cited roots and the ones before them. A root
        # after the highest cited one may still be a count key, so it and its
        # children keep their numbers: only positive evidence discharges one.
        highest = max(_ordinal(token, "number") for token in cited)
        unproven = {
            label.path
            for label in ordered
            if len(label.path) == 1 and _ordinal(label.token, "number") > highest
        }
        ordered = tuple(
            replace(label, proven=False) if label.path[:1] in unproven else label
            for label in ordered
        )
    return ordered


def bare_definition_headers(
    text: str, outline: tuple[BareLabel, ...]
) -> tuple[tuple[int, str], ...]:
    """Unlabelled definition heads in a positively authenticated outline.

    A marker's following text belongs to that marker even if it says ``means``.
    Definitions never invent additional statutory citation fragments.
    """
    if not outline:
        return ()
    label_starts = {label.start for label in outline}
    labelled_text_starts: set[int] = set()
    definitions: list[tuple[int, str]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        if offset in label_starts:
            labelled_text_starts.add(offset + len(line))
        match = _DEFINITION.match(line)
        if match is not None and offset not in labelled_text_starts:
            definitions.append((offset + match.start(), match.group("term").strip()))
        offset += len(line)
    return tuple(definitions)


_NZ_EXAMPLE_HEADING = re.compile(r"Example(?: [1-9][0-9]*—[ \t]*\S.*)?\Z")
_NZ_EXAMPLE_SUBSECTION_SUBJECT = re.compile(
    r"(?:Subsection|Subclause)\s+\([1-9][0-9]*\)(?:\ufeff?\([a-z]+\))*\s+"
)
_NZ_EXAMPLE_LABEL = re.compile(
    r"(?:\d[\dA-Za-z]*(?=\Z|[\s.():\ufeff（]|[-–—])|"
    r"[a-z]{1,32}(?=\Z|[.):])|[(（][ \t]*(?:\d[\dA-Za-z]*|[a-z]+)[ \t]*[)）])"
)
_NZ_EXAMPLE_TABLE_ROW = re.compile(r"(?P<label>[0-9]+)[ \t]*\|")
_NZ_EXAMPLE_OPERAND = re.compile(r"\$[0-9][0-9., \t]*,[ \t]+which\b")
_NZ_SUBCLAUSE_OVERRIDE = re.compile(
    r"Subclause \((?P<root1>[1-9][0-9]*)\)\ufeff?\((?P<child1>[a-z]+)\) overrides "
    r"subclause \((?P<root2>[1-9][0-9]*)\)\ufeff?\((?P<child2>[a-z]+)\)\."
)
_NZ_COMPLETE_REGULATION = re.compile(
    r"nz/regulation/(?:[a-z0-9-]+/)+regulation/[1-9][0-9]*"
)
_NZ_COMPLETE_SECTION = re.compile(
    r"nz/statute/"
    r"(?:(?![a-z0-9-]*(?:sch|appendix|annex|table|form|repeal|section))"
    r"[a-z0-9-]+/)*"
    r"section/(?:[a-z]{1,3}-)?[0-9]+[a-z]{0,3}"
)
_NZ_SUBCLAUSE_REFERENCE = re.compile(
    r"\bsubclauses?\s+(?P<labels>\([1-9]\d*[A-Z]?\)"
    r"(?:\s*(?:,\s*(?:(?:and|or)\s+)?|(?:and|or|to)\s+)\([1-9]\d*[A-Z]?\))*)",
    re.IGNORECASE,
)
_NZ_ABBREVIATED_FOREIGN_UNITS = (
    r"regs?|rr?|cls?|paras?|subparas?|secs?|divs?|subpts?|chs?|pts?|schs?|scheds?|"
    r"arts?(?=\.?\s*\d)|"
    r"(?:regs?|rr?|secs?|cls?|paras?|subparas?|ss?|divs?|subpts?|schs?|scheds?|"
    r"pts?|chs?|arts?)\d+[A-Za-z]{0,3}"
)
_NZ_SECTION_ABBREVIATED_FOREIGN_UNITS = (
    _NZ_ABBREVIATED_FOREIGN_UNITS + r"|subcls?|subcls?\d+[A-Za-z]{0,3}"
)
_NZ_REGULATION_FOREIGN_REFERENCE_CONTEXT = re.compile(
    r"\b(?:"
    + "|".join(
        word
        for word in _FOREIGN_REFERENCE_WORDS
        if word not in {"subclause", "subclauses"}
    )
    + r"|"
    + _NZ_ABBREVIATED_FOREIGN_UNITS
    + r")\b|["
    + re.escape(_FOREIGN_REFERENCE_SYMBOLS)
    + "]",
    re.IGNORECASE,
)
_NZ_SECTION_FOREIGN_REFERENCE_CONTEXT = re.compile(
    r"\b(?:"
    + "|".join(_FOREIGN_REFERENCE_WORDS)
    + r"|"
    + _NZ_SECTION_ABBREVIATED_FOREIGN_UNITS
    + r")\b|["
    + re.escape(_FOREIGN_REFERENCE_SYMBOLS)
    + "]",
    re.IGNORECASE,
)
_NZ_SELF_SECTION_PHRASE = re.compile(r"\bthis\s+section\b", re.IGNORECASE)
_NZ_DEMONSTRATIVE_SUBJECT = re.compile(
    r"^That\s+(?P<noun>[A-Za-z][A-Za-z ’'-]{0,80}?)\s+"
    r"(?=(?:is|are|must|shall|may|has|have|applies|apply|means|includes|"
    r"overrides|does|do|was|were|can|cannot|will|ends|ceases|continues|"
    r"requires|entitles|prohibits|permits|provides)\b)"
)
_NZ_DEMONSTRATIVE_TEMPORAL = re.compile(
    r"^That\s+(?:(?:whole|entire)\s+)?" + _TEMPORAL_UNIT + r"\b",
    re.IGNORECASE,
)
_NZ_HEADING_FORBIDDEN_CHARS = re.compile(r"[$%×÷=+|\"\t“”‘’«»§¶]")
_NZ_HEADING_BAD_END = re.compile(r"[.;:!?—–,-]\Z")
_NZ_HEADING_VALUE_TAIL = re.compile(
    r"\b(?:is|are|equals?|totals?|follows|following|below|shown|listed|"
    r"than|exceed|least|most|more|less|fewer|of|to|for|by|with|and|or)\Z",
    re.IGNORECASE,
)
_NZ_HEADING_CLAUSE_VERB = re.compile(
    r"\b(?:must|shall|may|can|cannot|will|should|would|is|are|was|were|has|have|had)\b",
    re.IGNORECASE,
)
_NZ_HEADING_COUNT_CAPTION = re.compile(
    r"\b(?:sizes?|counts?|numbers?|numerals?|figures?|tiers?|bands?|brackets?|"
    r"rows?|columns?|household|family\s+size|maximums?|minimums?|permitted|"
    r"allowed|totals?|subtotals?|amendments?|per\s+[a-z]+)\b",
    re.IGNORECASE,
)
_NZ_FLAT_REG_CURRENCY = re.compile(
    r"[$%£€¥¢]|\bNZD\b|"
    r"(?<![\d.,])\d++(?:[.,]\d++)*+"
    r"(?:[^\S\r\n]|[\u2010-\u2015\u2212-])++"
    r"(?:(?:New[^\S\r\n]++Zealand|NZ)(?:[^\S\r\n]|[\u2010-\u2015\u2212-])++)?"
    r"(?:dollars?|cents?|percent|per\s+cent)\b",
    re.IGNORECASE,
)
_NZ_FLAT_REG_FORBIDDEN_WORDS = re.compile(
    r"\b(?:sizes?|counts?|numbers?|numerals?|figures?|integers?|values?|"
    r"how\s+many|initial|leading|keys?|ordinals?|markers?|"
    r"each\s+(?:item|label|marker|ordinal|key)|above|indicated|tiers?|bands?|"
    r"brackets?|rows?|columns?|levels?|entries|entry|digits?|preceding|previous|"
    r"ages?|(?:days?|weeks?|months?|years?)\s+(?:old|of\s+life)|"
    r"steps?|grades?|ranks?|scores?|points?|scales?)\b",
    re.IGNORECASE,
)
_NZ_VALUE_REFERENTIAL_WORDS = re.compile(
    r"\b(?:sizes?|counts?|numbers?|numerals?|figures?|integers?|values?|totals?|"
    r"how\s+many|initial|leading|keys?|ordinals?|markers?|"
    r"each\s+(?:item|label|marker|ordinal|key)|before\s+this|above|indicated|"
    r"tiers?|bands?|brackets?|rows?|columns?|entries|entry|digits?|preceding|"
    r"previous|ages?|(?:days?|weeks?|months?|years?)\s+(?:old|of\s+life))\b",
    re.IGNORECASE,
)
_NZ_SECTION_VALUE_REFERENTIAL = re.compile(
    r"\b(?:figures?|digits?|numerals?|integers?|preceding|above|indicated|"
    r"entries|tiers?|bands?|brackets?|rows?|columns?|maximum\s+number|"
    r"minimum\s+number|household\s+size|family\s+size|the\s+count\s+of|"
    r"how\s+many|leading\s+values?|initial\s+values?|required\s+counts?|"
    r"ordinals?|markers?|each\s+(?:item|label|marker|ordinal|key)|"
    r"(?:days?|weeks?|months?|years?)\s+of\s+life|"
    r"(?:this|that|as|so)\s+many)\b",
    re.IGNORECASE,
)
_NZ_QUANTITY_ASSIGNMENT = re.compile(
    _QUANTITY_NOUN
    + r"(?:[ \t]++of[ \t]++(?:[A-Za-z’'-]++[ \t]++){1,24}|[ \t]++)"
    + r"(?:is|are|equals?|totals?)[ \t]++\$?[0-9]++(?:\.[0-9]++)?(?:%|\b)",
    re.IGNORECASE,
)
_NZ_LINE_PARENTHETICAL = re.compile(
    r"(?:\A|(?<=["
    + re.escape(_LINE_ENDINGS)
    + r"]))(?:[^\S"
    + re.escape(_LINE_ENDINGS)
    + r"]|\ufeff)*+"
    r"[（(][\s\ufeff]*+(?:\d++[A-Z\uff21-\uff3a]?|[a-z\uff41-\uff5a]++)[\s\ufeff]*+[）)]"
    r"(?:\ufeff?+[（(][\s\ufeff]*+[a-z\uff41-\uff5a]++[\s\ufeff]*+[）)])*"
    r"(?:[\s\ufeff]|\Z)",
    re.UNICODE,
)
_NZ_ANY_PARENTHESIZED_ROOT = re.compile(
    r"[(（]\s*+(?P<digits>\d++)(?P<letter>[A-Z]?)\s*+[)）]",
    re.UNICODE,
)
_NZ_CHILD_PAREN = (
    r"[^\S\r\n]*+\ufeff?+[^\S\r\n]*+\([ \t\u00a0]*+[a-z]{1,8}[ \t\u00a0]*+\)"
)
_NZ_SUBCHILD_PAREN = (
    r"[^\S\r\n]*+\ufeff?+[^\S\r\n]*+\([ \t\u00a0]*+[0-9a-z]{1,8}[ \t\u00a0]*+\)"
)
_NZ_CHILD_CHAIN = rf"{_NZ_CHILD_PAREN}(?:{_NZ_SUBCHILD_PAREN})*+"
_NZ_CHILD_REF_SUFFIX = re.compile(
    rf"{_NZ_CHILD_CHAIN}"
    r"(?:\s*+(?:,\s*+(?:(?:and|or)\s++)?|(?:and|or|to)\s++)"
    rf"(?:\([1-9]\d*+[A-Z]?\)(?:{_NZ_SUBCHILD_PAREN})*+|{_NZ_CHILD_CHAIN}))*+",
    re.IGNORECASE | re.UNICODE,
)
_NZ_HEADING_ALLOWED_CITATIONS = re.compile(
    r"\bsection\s+(?:[A-Z]{2}\s+)?[1-9][0-9]*[A-Z]*\s+of\s+the\s+"
    r"(?:[A-Z][A-Za-z'-]*\s+){1,6}Act\s+(?:19|20)[0-9]{2}\b"
    r"|\bsubsections?\s+\([1-9][0-9]*[A-Z]?\)",
)
_NZ_GLUED_FORMULA_HEADING = re.compile(
    r"(?:^|\.\s+)(?P<heading>Definition\s+of\s+items\s+in\s+formula\s+(?P<token>\d[0-9A-Za-z]*))\Z",
    re.UNICODE,
)
_NZ_ANY_FORMULA_HEADING_NUMBER = re.compile(
    r"\bDefinitions?\s+of\s+items\s+in\s+formula\s+(?P<token>\d[0-9A-Za-z]*)",
    re.IGNORECASE | re.UNICODE,
)
_NZ_SECTION_EXACT_CHAPEAU = frozenset({"The formula is—", "In the formula,—"})
_NZ_SECTION_FOR_PURPOSES_PREFIX = re.compile(
    r"^For the purposes of\s+"
    r"(?:section\s+(?:[A-Z]{2}\s+)?[1-9][0-9]*[A-Z]*(?:\ufeff?\([0-9A-Za-z]+\))*|"
    r"subsections?\s+\([1-9][0-9]*[A-Z]?\)(?:\ufeff?\([a-z]{1,3}\))*"
    r"(?:\s*(?:,\s*(?:(?:and|or)\s+)?|(?:and|or|to)\s+)\([1-9][0-9]*[A-Z]?\)(?:\ufeff?\([a-z]{1,3}\))*)*|"
    r"this\s+(?:section|subpart|Part|Act))"
    r"(?:,\s+|\s+)"
)
_NZ_SECTION_COMMA_INTRO_PREFIX = re.compile(
    r"^(?:In subsection\s+\([1-9][0-9]*[A-Z]?\)(?:\ufeff?\([a-z]{1,3}\))*|"
    r"In this (?:section|subpart|Part|Act)|"
    r"(?:Subject to|Despite|Under)\s+[^,.;:—–-]{1,120}),\s+"
)
_NZ_SECTION_LEGAL_SUBJECT_OPENER = re.compile(
    r"^(?:Subsections?\s+\([1-9][0-9]*[A-Z]?\)(?:\ufeff?\([a-z]{1,3}\))*"
    r"(?:\s*(?:,\s*(?:(?:and|or)\s+)?|(?:and|or|to)\s+)\([1-9][0-9]*[A-Z]?\)(?:\ufeff?\([a-z]{1,3}\))*)*"
    r"|Sections?\s+(?:[A-Z]{2}\s+)?[1-9][0-9]*[A-Z]*(?:\ufeff?\([0-9A-Za-z]+\))*"
    r"(?:\s*(?:,\s*(?:(?:and|or)\s+)?|(?:and|or|to)\s+)(?:[A-Z]{2}\s+)?[1-9][0-9]*[A-Z]*(?:\ufeff?\([0-9A-Za-z]+\))*)*)\s+"
)
_NZ_SECTION_RELATIVE_SUBJECT_OPENER = re.compile(
    r"^(?:A|An|The)\s+(?:person|taxpayer|company|trustee|partner|applicant|"
    r"beneficiary|recipient|child|spouse|employer|employee)\s+(?P<pronoun>who|that|whose)\s+"
)
_NZ_PARENTHETICAL_STRIP = re.compile(r"\([^()]*\)")
_NZ_HEADED_PREV_END = re.compile(r"[.;]\Z")
_NZ_HEADED_PREV_VALUE_INTRO = re.compile(
    r"\b(?:is|are|equals?|totals?|(?:as\s+)?follows|as\s+shown|"
    r"(?:given|set\s+out|specified|prescribed|listed)\s+below|"
    r"the\s+following)[.;:]\Z",
    re.IGNORECASE,
)
_NZ_SUBORDINATE_OR_COORD_BEFORE_PRED = frozenset(
    {
        "who",
        "that",
        "which",
        "whom",
        "whose",
        "where",
        "when",
        "if",
        "unless",
        "while",
        "whether",
        "because",
        "although",
        "since",
        "until",
        "as",
        "and",
        "or",
        "nor",
        "but",
        "to",
    }
)
_NZ_PREDICATE_ADVERBS = frozenset(
    {
        "not",
        "still",
        "also",
        "never",
        "always",
        "often",
        "only",
        "just",
        "currently",
        "usually",
        "normally",
        "ordinarily",
        "otherwise",
        "merely",
        "already",
        "now",
        "then",
    }
)
_NZ_NON_VERB_S_ED = frozenset(
    {
        "always",
        "as",
        "besides",
        "towards",
        "unless",
        "whereas",
        "across",
        "afterwards",
        "backwards",
        "forwards",
        "otherwise",
        "sometimes",
        "perhaps",
        "thus",
        "plus",
        "less",
        "this",
        "his",
        "its",
        "us",
        "ours",
        "theirs",
        "yours",
        "hundred",
        "thousand",
        "indeed",
        "instead",
    }
)
_NZ_FINITE_LEXICAL_VERB = re.compile(r"(?=[a-z]{3,}\Z)[a-z]+(?:(?<![sui])s|ed)\Z")
_NZ_PLURAL_ONLY_PREDICATES = frozenset({"are", "were", "have", "do", "apply"})
_NZ_EXTRA_SUBORDINATORS = frozenset(
    {
        "who",
        "whom",
        "whose",
        "which",
        "where",
        "when",
        "if",
        "unless",
        "while",
        "whether",
        "because",
        "although",
        "though",
        "since",
        "until",
        "whereas",
    }
)
_NZ_PREPOSITIONS_BEFORE_THAT = frozenset(
    {
        "in",
        "of",
        "for",
        "under",
        "to",
        "by",
        "with",
        "from",
        "at",
        "on",
        "during",
        "within",
        "after",
        "before",
        "into",
        "over",
        "about",
        "as",
        "than",
        "between",
        "through",
        "without",
    }
)
_NZ_NONFINITE_PRED_PREFIX = frozenset(
    {
        "to",
        "may",
        "must",
        "shall",
        "can",
        "cannot",
        "will",
        "does",
        "do",
        "did",
        "would",
        "should",
        "could",
    }
)


def nz_example_spans(
    text: str, *, corpus_citation_path: str
) -> tuple[tuple[int, int], ...]:
    """Locate NZ worked examples using their heading and the bare root sequence.

    Coverage starts at an accepted Example heading and ends only at the next
    label continuing the root sequence or at the end of the unit (consecutive
    Example headings split that coverage into separate spans). Unlabelled text
    after the heading belongs to the example. This relies on the NZ drafting
    convention that an example ends its provision: even an apparently
    operative unlabelled sentence loses obligations that the pre-round-1
    validator would have kept. The only in-example end marker is a line
    starting ``Note: This example ``; later nonempty text other than a number
    label, a new Example heading or another such marker voids all spans.

    A bare ``Example`` heading could be the subject of a definition: when the
    next line starts with any word in ``_PREDICATE`` (ignoring case), or with
    ``represents``, ``denotes`` or ``equals``, it voids all spans.
    """
    if not corpus_citation_path.startswith("nz/") or "Example" not in text:
        return ()
    lines = text.splitlines(keepends=True)
    spans: list[tuple[int, int]] = []
    example_start: int | None = None
    last_root: str | None = None
    root_sequence = True
    closing_note = False
    in_worked_table = False
    offset = 0
    for index, raw_line in enumerate(lines):
        line = raw_line.strip()
        start = offset
        offset += len(raw_line)
        following = lines[index + 1].strip() if index + 1 < len(lines) else ""
        if _NZ_EXAMPLE_HEADING.fullmatch(line):
            if index and _LIST_INTRO.search(lines[index - 1]):
                return ()
            if line == "Example" and (
                _NUMERIC_LOCAL_PREDICATE.match(following)
                or _VARIABLE_MEANING.match(following.lower())
            ):
                # The apparent heading could be the subject of this prose.
                return ()
            if example_start is not None:
                spans.append((example_start, start))
            example_start = start
            closing_note = False
            in_worked_table = False
            continue
        if example_start is not None and line.startswith("Note: This example "):
            closing_note = True
            continue
        if closing_note and line and not _NUMBER.fullmatch(line):
            return ()
        if example_start is not None:
            table_row = _NZ_EXAMPLE_TABLE_ROW.match(line)
            if table_row is not None:
                if (
                    not in_worked_table
                    and last_root is not None
                    and _successor(last_root, table_row["label"], "number")
                ):
                    return ()
                in_worked_table = True
                continue
            in_worked_table &= line.startswith("$") and "|" in line
        if not _NUMBER.fullmatch(line):
            if (
                example_start is not None
                and _NZ_EXAMPLE_LABEL.match(line)
                # A lower-case label followed by a bare dollar operand is a
                # worked breakdown only when it continues the example's list.
                and not (
                    _NZ_EXAMPLE_OPERAND.match(following)
                    and (
                        (
                            line == "a"
                            and index
                            and lines[index - 1].strip().endswith(" is the sum of—")
                        )
                        or (
                            line == "b"
                            and index >= 2
                            and lines[index - 2].strip() == "a"
                            and _NZ_EXAMPLE_OPERAND.match(lines[index - 1].strip())
                            and re.search(r";\s+and\s*$", lines[index - 1])
                        )
                    )
                )
            ):
                return ()
            continue
        subject = _NZ_EXAMPLE_SUBSECTION_SUBJECT.match(following)
        independent = _numeric_follower_is_independent_prose(
            following.removeprefix("All or part of ")
        ) or bool(subject and _NUMERIC_LOCAL_PREDICATE.match(following, subject.end()))
        continues = independent and (
            (last_root is None and index == 0 and line == "1")
            or (last_root is not None and _successor(last_root, line, "number"))
        )
        if example_start is not None:
            # Keep everything if an apparent label could be a different root,
            # an amount on a line of its own, or the first label of a new list.
            previous = lines[index - 1].strip()
            if not root_sequence or not continues or not _SENTENCE_END.search(previous):
                return ()
            spans.append((example_start, start))
            example_start = None
            closing_note = False
        if continues:
            last_root = line
        else:
            root_sequence = False
    if example_start is not None:
        spans.append((example_start, len(text)))
    return tuple(spans)


def nz_example_prefix_label_spans(
    text: str, *, corpus_citation_path: str
) -> tuple[tuple[int, int], ...]:
    """Find bare regulation labels when a terminal example breaks the whole walk."""
    if not _NZ_COMPLETE_REGULATION.fullmatch(corpus_citation_path):
        return ()
    examples = nz_example_spans(text, corpus_citation_path=corpus_citation_path)
    if not examples or examples[-1][1] != len(text):
        return ()
    first_example = examples[0][0]
    if any(left[1] != right[0] for left, right in zip(examples, examples[1:])):
        return ()
    prefix = text[:first_example]
    if not prefix.startswith(("1\n", "1\r\n")):
        return ()
    outline = bare_outline(prefix, _nz_example_prefix=True)
    if not outline or not all(label.proven for label in outline):
        return ()
    return tuple(
        (label.start, label.marker_end)
        for label in outline
        if len(label.path) == 1 and label.token.isascii() and label.token.isdecimal()
    )


def _nz_has_bare_structure_blocker(lines: list[str], text: str) -> bool:
    """Common fail-closed table, mixed-layout, and malformed-token blockers."""
    if _NZ_LINE_PARENTHETICAL.search(text) is not None:
        return True
    if any(
        "\t" in line or "|" in line or _TABLE.search(line) or _PARENTHETICAL.match(line)
        for line in lines
    ):
        return True
    for index, line in enumerate(lines):
        stripped = line.strip()
        if _NUMERIC_TOKEN.fullmatch(stripped):
            if not stripped.isascii():
                return True
            match = _NUMBER.fullmatch(stripped)
            if match is None or len(match[1]) > 9:
                return True
        if _is_token(stripped) and index:
            if _REFERENCE_INTRO.search(lines[index - 1].strip()):
                return True
            if not _NUMERIC_TOKEN.fullmatch(stripped):
                nearby_expression = any(
                    _VARIABLE_EXPRESSION.search(prev)
                    for prev in lines[max(0, index - 4) : index]
                )
                if (
                    index + 1 < len(lines)
                    and _VARIABLE_MEANING.match(lines[index + 1].strip())
                    and _VARIABLE_INTRO.search(lines[index - 1].strip())
                ) or nearby_expression:
                    return True
    return False


def _nz_demonstrative_subject(text: str) -> bool:
    """Match an independent demonstrative subject like ``That amount must ...``."""
    clause = text.split(",", 1)[0]
    if _NZ_DEMONSTRATIVE_TEMPORAL.match(clause):
        return False
    match = _NZ_DEMONSTRATIVE_SUBJECT.match(clause)
    if match is None:
        return False
    noun = match.group("noun")
    return not (
        _PREDICATE.search(noun.lower()) or _NUMERIC_RELATIVE_SUBJECT.search(noun)
    )


def _nz_flat_regulation_spans(
    lines: list[str], starts: list[int]
) -> tuple[tuple[int, int], ...]:
    """Authenticate a flat 2+-subclause NZ regulation opening with ``1\\nThis regulation``."""
    if len(lines) < 4 or len(lines) % 2 != 0:
        return ()
    spans: list[tuple[int, int]] = []
    for pair_index in range(len(lines) // 2):
        label_index = pair_index * 2
        body_index = label_index + 1
        token = lines[label_index].strip()
        if token != str(pair_index + 1):
            return ()
        body = lines[body_index].strip()
        if (
            not body.endswith(".")
            or len(re.findall(r"[A-Za-z]+", body)) < 3
            or not _PREDICATE.search(body)
            or _ROW_CAPTION.match(body)
            or _NUMERIC_CONTINUATION.match(body)
            or _VALUE_INTRO.search(body)
            or _VALUE_CONTEXT.search(body)
            or _NZ_FLAT_REG_CURRENCY.search(body)
            or _NZ_FLAT_REG_FORBIDDEN_WORDS.search(body)
            or any(
                not _NZ_QUANTITY_ASSIGNMENT.match(body, quantity.start())
                for quantity in _UNRESOLVED_QUANTITY.finditer(body)
            )
            or any(ch in _FOREIGN_REFERENCE_SYMBOLS for ch in body)
        ):
            return ()
        if pair_index == 0:
            if not body.startswith("This regulation "):
                return ()
        else:
            if not _numeric_follower_is_independent_prose(body):
                return ()
        lead_ws = len(lines[label_index]) - len(lines[label_index].lstrip())
        spans.append(
            (
                starts[label_index] + lead_ws,
                starts[label_index] + lead_ws + len(token),
            )
        )
    return tuple(spans)


def _nz_normalize_root_label(digits: str, letter: str) -> str | None:
    """Normalize ASCII or Unicode decimal digits (e.g. fullwidth ``２``) to a root label."""
    if len(digits) > 9:
        return None
    try:
        ascii_digits = "".join(str(unicodedata.digit(ch)) for ch in digits)
    except ValueError:
        return None
    if ascii_digits.startswith("0"):
        return None
    return ascii_digits + letter


def _nz_regulation_self_cited_roots(
    text: str,
    root_tokens: set[str],
    root_spans: list[tuple[int, int]],
) -> set[str] | None:
    """Return subclause labels cleanly cited as this regulation's own subclauses.

    The entire enclosing root unit (chapeau plus every child/subchild) must be
    free of foreign-reference context, cached once per root so repeated
    citations scale strictly in O(n).
    """
    cited: set[str] = set()
    root_starts = [start for start, _end in root_spans]
    root_clean_cache: dict[int, bool] = {}

    def _root_is_clean(pos: int) -> bool:
        clean = root_clean_cache.get(pos)
        if clean is None:
            clean = (
                _NZ_REGULATION_FOREIGN_REFERENCE_CONTEXT.search(text, *root_spans[pos])
                is None
            )
            root_clean_cache[pos] = clean
        return clean

    all_subclause_markers: set[int] = set()
    for reference in _NZ_SUBCLAUSE_REFERENCE.finditer(text):
        for label in _REFERENCE_LABEL.finditer(reference.group("labels")):
            all_subclause_markers.add(reference.start("labels") + label.start())
        after_child = _NZ_CHILD_REF_SUFFIX.match(text, reference.end())
        suffix_pos = after_child.end() if after_child else reference.end()
        if _QUALIFIED_REFERENCE_SUFFIX.match(text, suffix_pos):
            continue
        root_pos = bisect_right(root_starts, reference.start()) - 1
        if root_pos < 0:
            return None
        if not _root_is_clean(root_pos):
            continue
        for label in _REFERENCE_LABEL.finditer(reference.group("labels")):
            cited.add(label["label"])
    if not cited or not cited <= root_tokens:
        return None
    # Every parenthesized spelling of a root token in the regulation must belong
    # to a subclause reference, checked in O(n) with one constant pattern.
    for marker in _NZ_ANY_PARENTHESIZED_ROOT.finditer(text):
        normalized = _nz_normalize_root_label(
            marker.group("digits"), marker.group("letter")
        )
        if (
            normalized is not None
            and normalized in root_tokens
            and marker.start() not in all_subclause_markers
        ):
            return None
    return cited


def _nz_nested_regulation_spans(
    text: str, lines: list[str], starts: list[int]
) -> tuple[tuple[int, int], ...]:
    """Authenticate a nested, self-cited NZ regulation (e.g. ``1(a,b), 2, 2A(a,b), 3``)."""
    candidates = [index for index, line in enumerate(lines) if _is_token(line.strip())]
    if (
        not candidates
        or candidates[0] != 0
        or lines[0].strip() != "1"
        # Every line must be either a bare token line or its single body line;
        # unlabelled continuation lines fail closed so count prose cannot hide.
        or len(lines) != 2 * len(candidates)
        or any(
            _NZ_VALUE_REFERENTIAL_WORDS.search(line) or _VALUE_CONTEXT.search(line)
            for idx, line in enumerate(lines)
            if idx % 2 == 1
        )
    ):
        return ()
    kinds = ("number", "letter", "roman")
    stack: list[str] = []
    numbered_letters: list[bool] = []
    labels: list[BareLabel] = []
    quantity_relaxed_roots: set[str] = set()
    for candidate_number, index in enumerate(candidates):
        token = lines[index].strip()
        if index + 1 >= len(lines):
            return ()
        following = lines[index + 1].strip()
        if (
            not following
            or _is_token(following)
            or not re.search(r"[A-Za-z]", following)
        ):
            return ()
        before = lines[index - 1].strip() if index else ""
        options = [
            level
            for level in range(len(stack) - 1, -1, -1)
            if _successor(
                stack[level],
                token,
                kinds[level],
                numbered_letters=numbered_letters[level],
            )
        ]
        child_level = len(stack)
        if (
            child_level < len(kinds)
            and _ordinal(token, kinds[child_level]) == (1, 0)
            and (not stack or _LIST_INTRO.search(before))
        ):
            options.append(child_level)
        if len(options) != 1:
            return ()
        depth = options[0]
        if depth == 0:
            independent = _numeric_follower_is_independent_prose(
                following
            ) or _nz_demonstrative_subject(following)
            if (
                not _SENTENCE_END.search(following)
                or len(re.findall(r"[A-Za-z]+", following)) < 3
                or not _PREDICATE.search(following)
                or not independent
                or _ROW_CAPTION.match(following)
                or _NUMERIC_CONTINUATION.match(following)
                or (index and not _SENTENCE_END.search(before))
                or (index and _LIST_INTRO.search(before))
                or (
                    index
                    and (
                        _VALUE_INTRO.search(before)
                        or _VALUE_CONTEXT.search(before)
                        or _ROW_CAPTION.match(before)
                    )
                )
                or (
                    candidate_number
                    and index - 1 != candidates[candidate_number - 1] + 1
                )
            ):
                return ()
            if index and any(
                not _NZ_QUANTITY_ASSIGNMENT.match(before, quantity.start())
                for quantity in _UNRESOLVED_QUANTITY.finditer(before)
            ):
                # Alphanumeric insertions (e.g. `2A`) and directly self-cited
                # subclauses can follow a sentence mentioning "amount"/"rate".
                quantity_relaxed_roots.add(token)
        elif not stack and index and not _LIST_INTRO.search(before):
            return ()
        numbering = depth < len(stack) and (
            numbered_letters[depth] or (stack[depth] == "z" and token == "aa")
        )
        stack = stack[:depth] + [token]
        numbered_letters = numbered_letters[:depth] + [numbering]
        lead_ws = len(lines[index]) - len(lines[index].lstrip())
        labels.append(
            BareLabel(
                token,
                tuple(stack),
                starts[index] + lead_ws,
                starts[index] + lead_ws + len(token),
                len(text),
            )
        )
    if len(labels) < 2 or not any(len(label.path) > 1 for label in labels):
        return ()
    roots = [label for label in labels if len(label.path) == 1]
    root_tokens = {root.token for root in roots}
    root_spans = [
        (
            root.marker_end,
            roots[idx + 1].start if idx + 1 < len(roots) else len(text),
        )
        for idx, root in enumerate(roots)
    ]
    cited = _nz_regulation_self_cited_roots(text, root_tokens, root_spans)
    if cited is None:
        return ()
    for token in quantity_relaxed_roots:
        if token.isascii() and token.isdecimal() and token not in cited:
            return ()
    highest = max(_ordinal(token, "number") for token in cited)
    return tuple(
        (root.start, root.marker_end)
        for root in roots
        if root.token.isascii()
        and root.token.isdecimal()
        and _ordinal(root.token, "number") <= highest
    )


def _is_nz_subsection_heading(line: str) -> bool:
    """Whether ``line`` matches a short NZ statute subsection heading."""
    if not line or len(line) < 3 or len(line) > 120:
        return False
    if not ("A" <= line[0] <= "Z"):
        return False
    if _NZ_HEADING_FORBIDDEN_CHARS.search(line) or _NZ_HEADING_BAD_END.search(line):
        return False
    if (
        _NZ_HEADING_VALUE_TAIL.search(line)
        or _NZ_HEADING_CLAUSE_VERB.search(line)
        or _NZ_HEADING_COUNT_CAPTION.search(line)
        or _ROW_CAPTION.match(line)
    ):
        return False
    words = line.split()
    if not (1 <= len(words) <= 18):
        return False
    without_citations = _NZ_HEADING_ALLOWED_CITATIONS.sub("", line)
    return not any(ch.isdigit() for ch in without_citations)


def _nz_main_clause_has_named_subject(text: str) -> bool:
    """Require a head noun after ``this/these/those`` in headed subsection openers."""
    if not _numeric_main_clause_has_subject(text):
        return False
    clause = text.split(",", 1)[0]
    subject = _NUMERIC_SUBJECT_INTRO.match(clause)
    if subject is None:
        return False
    if subject.group().strip().casefold() in {"this", "these", "those"}:
        predicate = _NUMERIC_LOCAL_PREDICATE.search(clause, subject.end())
        if predicate is None or not re.search(
            r"[^\W\d_]", clause[subject.end() : predicate.start()]
        ):
            return False
    return True


def _nz_independent_subsection_prose(text: str) -> bool:
    """Independent prose opener that also rejects bare ``this/these/those`` predicates."""
    if not _numeric_follower_is_independent_prose(text):
        return False
    if _NUMERIC_SUBJECT_INTRO.match(text):
        return _nz_main_clause_has_named_subject(text)
    discourse = _NUMERIC_DISCOURSE_INTRO.match(text)
    if discourse is not None:
        return _nz_main_clause_has_named_subject(text[discourse.end() :])
    scope = _NUMERIC_SCOPE_INTRO.match(text)
    if scope is not None:
        remainder = text[scope.end() :]
        return bool(
            _nz_main_clause_has_named_subject(remainder) or _DEFINITION.match(remainder)
        )
    if _NUMERIC_CONDITIONAL_INTRO.match(text):
        _condition, comma, remainder = text.rpartition(",")
        if comma and remainder[:1].isspace():
            remainder = remainder.lstrip()
            return bool(
                _nz_main_clause_has_named_subject(remainder)
                or _NUMERIC_NAMED_MAIN_CLAUSE.match(remainder)
            )
    return True


def _is_nz_subsection_opener(following: str) -> bool:
    """Whether ``following`` opens a headed NZ statute subsection."""
    if (
        not following
        or not ("A" <= following[0] <= "Z")
        or _is_token(following)
        or _ROW_CAPTION.match(following)
        or _NUMERIC_CONTINUATION.match(following)
    ):
        return False
    if following in _NZ_SECTION_EXACT_CHAPEAU:
        return True
    if (
        not _SENTENCE_END.search(following)
        or len(re.findall(r"[A-Za-z]+", following)) < 3
        or not _PREDICATE.search(following)
    ):
        return False
    if _nz_independent_subsection_prose(following):
        return True
    for_purposes = _NZ_SECTION_FOR_PURPOSES_PREFIX.match(following)
    if for_purposes is not None:
        return _nz_main_clause_has_named_subject(following[for_purposes.end() :])
    comma_intro = _NZ_SECTION_COMMA_INTRO_PREFIX.match(following)
    if comma_intro is not None:
        return _nz_independent_subsection_prose(following[comma_intro.end() :])
    legal_subject = _NZ_SECTION_LEGAL_SUBJECT_OPENER.match(following)
    if legal_subject is not None:
        return (
            _NUMERIC_LOCAL_PREDICATE.match(following, legal_subject.end()) is not None
        )
    rel_subject = _NZ_SECTION_RELATIVE_SUBJECT_OPENER.match(following)
    if rel_subject is not None:
        # Require a main-clause predicate outside subordinate/coordinated clauses
        # with balanced finite verbs across any nested subordinate clauses.
        tail = _NZ_PARENTHETICAL_STRIP.sub(" ", following[rel_subject.end() :]).lstrip()
        if not tail:
            return False
        pronoun = rel_subject.group("pronoun").lower()
        first_word = tail.split(None, 1)[0].rstrip(",.;:").lower()
        has_initial_lexical_verb = (
            pronoun != "whose"
            and _PREDICATE.fullmatch(first_word) is None
            and _NZ_FINITE_LEXICAL_VERB.fullmatch(first_word) is not None
            and first_word not in _NZ_NON_VERB_S_ED
            and not (len(first_word) > 4 and first_word.endswith("ly"))
        )
        return _nz_has_balanced_main_predicate(
            tail, has_initial_lexical_verb=has_initial_lexical_verb
        )
    return False


def _nz_has_balanced_main_predicate(
    tail: str, *, has_initial_lexical_verb: bool
) -> bool:
    """Single-pass O(n) check for a balanced main-clause predicate in ``tail``."""
    pending_subordinators = 0 if has_initial_lexical_verb else 1
    last_non_adverb = ""
    raw_prev = ""
    for token_idx, match in enumerate(re.finditer(r"[A-Za-z]+", tail)):
        raw_word = match.group(0)
        word = raw_word.lower()
        if token_idx == 0 and has_initial_lexical_verb:
            last_non_adverb = word
            raw_prev = word
            continue
        is_adverb = word in _NZ_PREDICATE_ADVERBS or (
            len(word) > 4 and word.endswith("ly")
        )
        if (
            _PREDICATE.fullmatch(raw_word) is not None
            and last_non_adverb not in _NZ_NONFINITE_PRED_PREFIX
        ):
            if (
                pending_subordinators == 0
                and word not in _NZ_PLURAL_ONLY_PREDICATES
                and _nz_is_main_clause_predicate(tail, match.start())
            ):
                return True
            if pending_subordinators > 0 and last_non_adverb not in {
                "and",
                "or",
                "nor",
                "but",
            }:
                pending_subordinators -= 1
        elif (
            pending_subordinators > 0
            and raw_prev == "who"
            and _NZ_FINITE_LEXICAL_VERB.fullmatch(word) is not None
            and word not in _NZ_NON_VERB_S_ED
            and not is_adverb
        ):
            pending_subordinators -= 1
        if word in _NZ_EXTRA_SUBORDINATORS or (
            word == "that"
            and raw_prev not in _NZ_PREPOSITIONS_BEFORE_THAT
            and raw_prev not in _NZ_EXTRA_SUBORDINATORS
        ):
            pending_subordinators += 1
        if not is_adverb:
            last_non_adverb = word
        raw_prev = word
    return False


def _nz_is_main_clause_predicate(tail: str, pos: int) -> bool:
    """Whether a predicate at ``pos`` in ``tail`` is outside subordinate/coordinated clauses."""
    cursor = pos
    while cursor > 0:
        while cursor > 0 and tail[cursor - 1].isspace():
            cursor -= 1
        if cursor == 0:
            return False
        start = cursor
        while start > 0 and (tail[start - 1].isalnum() or tail[start - 1] in "'-’"):
            start -= 1
        if start == cursor:
            if tail[cursor - 1] == ",":
                cursor -= 1
                continue
            return False
        word = tail[start:cursor].lower()
        if word in _NZ_PREDICATE_ADVERBS or (len(word) > 4 and word.endswith("ly")):
            cursor = start
            continue
        return word not in _NZ_SUBORDINATE_OR_COORD_BEFORE_PRED
    return False


def _nz_normalized_heading_key(heading: str) -> str:
    """Normalize Unicode canonical form, whitespace runs, and case for heading keys."""
    return unicodedata.normalize("NFC", " ".join(heading.split())).casefold()


def _nz_headed_section_bare_label_spans(
    text: str, *, corpus_citation_path: str
) -> tuple[tuple[int, int], ...]:
    """Authenticate bare subsection numbers under NZ PCO subsection headings."""
    examples = nz_example_spans(text, corpus_citation_path=corpus_citation_path)
    if (
        examples
        and examples[-1][1] == len(text)
        and all(left[1] == right[0] for left, right in zip(examples, examples[1:]))
    ):
        text = text[: examples[0][0]]
    lines = text.splitlines(keepends=True)
    if (
        len(lines) < 5
        or _nz_has_bare_structure_blocker(lines, text)
        or _NZ_SECTION_VALUE_REFERENTIAL.search(text) is not None
    ):
        return ()
    starts: list[int] = []
    offset = 0
    for line in lines:
        starts.append(offset)
        offset += len(line)
    first_heading = lines[0].strip()
    if not _is_nz_subsection_heading(first_heading) or lines[1].strip() != "1":
        return ()
    if not _is_nz_subsection_opener(lines[2].strip()):
        return ()

    # Locate all headed root markers (standalone and glued formula headings).
    # Require distinct normalized subsection headings across roots.
    seen_headings: set[str] = {_nz_normalized_heading_key(first_heading)}
    lead_ws_1 = len(lines[1]) - len(lines[1].lstrip())
    root_entries: list[tuple[int, str, int, int]] = [
        (1, "1", starts[1] + lead_ws_1, starts[1] + lead_ws_1 + 1)
    ]
    root_line_indices: set[int] = {1}
    glued_heading_starts: dict[int, int] = {}
    prev_root = "1"
    for index in range(2, len(lines)):
        stripped = lines[index].strip()
        glued = _NZ_GLUED_FORMULA_HEADING.search(stripped)
        if glued is not None:
            token = glued.group("token")
            glued_key = "definition of items in formula"
            preceded_by_period = glued.start() > 0 or (
                index > 0 and lines[index - 1].strip().endswith(".")
            )
            if not (
                preceded_by_period
                and token.isascii()
                and _successor(prev_root, token, "number")
                and glued_key not in seen_headings
                and index + 2 < len(lines)
                and lines[index + 1].strip() == "In the formula,—"
                and lines[index + 2].strip() == "a"
            ):
                return ()
            raw_line = lines[index]
            lead_ws = len(raw_line) - len(raw_line.lstrip())
            token_start = starts[index] + lead_ws + glued.start("token")
            token_end = starts[index] + lead_ws + glued.end("token")
            glued_heading_starts[index] = (
                starts[index] + lead_ws + glued.start("heading")
            )
            root_entries.append((index, token, token_start, token_end))
            seen_headings.add(glued_key)
            prev_root = token
            continue
        if _NUMERIC_TOKEN.fullmatch(stripped):
            # Every standalone numeric token line must be the next headed root.
            if (
                not _successor(prev_root, stripped, "number")
                or index < 3
                or not _is_nz_subsection_heading(lines[index - 1].strip())
                or not _NZ_HEADED_PREV_END.search(lines[index - 2].strip())
                or _NZ_HEADED_PREV_VALUE_INTRO.search(lines[index - 2].strip())
                is not None
                or index + 1 >= len(lines)
                or not _is_nz_subsection_opener(lines[index + 1].strip())
            ):
                return ()
            heading_key = _nz_normalized_heading_key(lines[index - 1].strip())
            if heading_key in seen_headings:
                return ()
            seen_headings.add(heading_key)
            lead_ws = len(lines[index]) - len(lines[index].lstrip())
            root_entries.append(
                (
                    index,
                    stripped,
                    starts[index] + lead_ws,
                    starts[index] + lead_ws + len(stripped),
                )
            )
            root_line_indices.add(index)
            prev_root = stripped

    if len(root_entries) < 2:
        return ()

    # Every "Definition(s) of items in formula N" occurrence in the section must
    # correspond to a recognized root token (fails closed on wrapped, unpunctuated,
    # or case-variant formula headings across every Unicode line separator).
    recognized_root_spans = {(s, e) for (_line, _tok, s, e) in root_entries}
    for fmatch in _NZ_ANY_FORMULA_HEADING_NUMBER.finditer(text):
        if fmatch.span("token") not in recognized_root_spans:
            return ()

    # Validate that any alphabetic/roman bare markers between roots walk cleanly.
    nested_child_count = 0
    for entry_pos, (root_line, _tok, _s, _e) in enumerate(root_entries):
        section_end = (
            root_entries[entry_pos + 1][0]
            if entry_pos + 1 < len(root_entries)
            else len(lines)
        )
        child_stack: list[str] = []
        child_numbered: list[bool] = []
        child_kinds = ("letter", "roman")
        for line_idx in range(root_line + 1, section_end):
            if line_idx in root_line_indices:
                continue
            token = lines[line_idx].strip()
            if not _is_token(token):
                continue
            if line_idx + 1 >= section_end:
                return ()
            following = lines[line_idx + 1].strip()
            if (
                not following
                or _is_token(following)
                or not re.search(r"[A-Za-z]", following)
            ):
                return ()
            before = lines[line_idx - 1].strip()
            options = [
                level
                for level in range(len(child_stack) - 1, -1, -1)
                if _successor(
                    child_stack[level],
                    token,
                    child_kinds[level],
                    numbered_letters=child_numbered[level],
                )
            ]
            next_level = len(child_stack)
            if (
                next_level < len(child_kinds)
                and _ordinal(token, child_kinds[next_level]) == (1, 0)
                and _LIST_INTRO.search(before)
            ):
                options.append(next_level)
            if len(options) != 1:
                return ()
            depth = options[0]
            numbering = depth < len(child_stack) and (
                child_numbered[depth] or (child_stack[depth] == "z" and token == "aa")
            )
            child_stack = child_stack[:depth] + [token]
            child_numbered = child_numbered[:depth] + [numbering]
            nested_child_count += 1

    root_tokens = {token for _idx, token, _s, _e in root_entries}
    root_spans = [
        (
            root_end,
            (
                starts[root_entries[pos + 1][0] - 1]
                if root_entries[pos + 1][0] in root_line_indices
                else glued_heading_starts[root_entries[pos + 1][0]]
            )
            if pos + 1 < len(root_entries)
            else len(text),
        )
        for pos, (_line, _tok, _start, root_end) in enumerate(root_entries)
    ]
    root_starts = [start for start, _end in root_spans]
    sec_root_clean: dict[int, bool] = {}
    has_own_subsection_ref = False
    all_subsection_markers: set[int] = set()
    for ref in _SUBSECTION_REFERENCE.finditer(text):
        for lbl in _REFERENCE_LABEL.finditer(ref.group("labels")):
            all_subsection_markers.add(ref.start("labels") + lbl.start())
        if has_own_subsection_ref:
            continue
        after_child = _NZ_CHILD_REF_SUFFIX.match(text, ref.end())
        suffix_pos = after_child.end() if after_child else ref.end()
        if _QUALIFIED_REFERENCE_SUFFIX.match(text, suffix_pos):
            continue
        root_pos = bisect_right(root_starts, ref.start()) - 1
        if root_pos < 0 or not (
            root_spans[root_pos][0] <= ref.start() < root_spans[root_pos][1]
        ):
            # References inside subsection headings never authenticate body roots.
            continue
        clean = sec_root_clean.get(root_pos)
        if clean is None:
            root_line = root_entries[root_pos][0]
            heading_clean = (
                _NZ_SECTION_FOREIGN_REFERENCE_CONTEXT.search(
                    _NZ_SELF_SECTION_PHRASE.sub("", lines[root_line - 1])
                )
                is None
                if root_line in root_line_indices and root_line > 0
                else True
            )
            clean = (
                heading_clean
                and _NZ_SECTION_FOREIGN_REFERENCE_CONTEXT.search(
                    text, *root_spans[root_pos]
                )
                is None
            )
            sec_root_clean[root_pos] = clean
        if not clean:
            continue
        if any(
            lbl["label"] in root_tokens
            for lbl in _REFERENCE_LABEL.finditer(ref.group("labels"))
        ):
            has_own_subsection_ref = True
    if not (nested_child_count >= 2 or has_own_subsection_ref):
        return ()

    # Ensure no stray parenthesized root markers outside subsection references,
    # checked in O(n) with one constant pattern regardless of root count.
    for marker in _NZ_ANY_PARENTHESIZED_ROOT.finditer(text):
        normalized = _nz_normalize_root_label(
            marker.group("digits"), marker.group("letter")
        )
        prev_idx = marker.start() - 1
        if prev_idx >= 0 and text[prev_idx] == "\ufeff":
            prev_idx -= 1
        if (
            normalized is not None
            and normalized in root_tokens
            and marker.start() not in all_subsection_markers
            and not (prev_idx >= 0 and text[prev_idx].isalnum())
        ):
            return ()

    return tuple(
        (start, end)
        for _idx, token, start, end in root_entries
        if token.isascii() and token.isdecimal()
    )


def nz_bare_structural_label_spans(
    text: str, *, corpus_citation_path: str
) -> tuple[tuple[int, int], ...]:
    """Return digit spans of positively proven NZ bare subclause/subsection labels.

    Used strictly by positional numeric-recall discharge on complete NZ
    regulations and complete NZ statute sections, leaving ``bare_outline`` and
    round-1 recall tokenization unchanged.
    """
    if _NZ_COMPLETE_REGULATION.fullmatch(corpus_citation_path or ""):
        lines = text.splitlines(keepends=True)
        if len(lines) < 4 or _nz_has_bare_structure_blocker(lines, text):
            return ()
        starts: list[int] = []
        offset = 0
        for line in lines:
            starts.append(offset)
            offset += len(line)
        flat = _nz_flat_regulation_spans(lines, starts)
        if flat:
            return flat
        return _nz_nested_regulation_spans(text, lines, starts)
    if _NZ_COMPLETE_SECTION.fullmatch(corpus_citation_path or ""):
        return _nz_headed_section_bare_label_spans(
            text, corpus_citation_path=corpus_citation_path
        )
    return ()


def mask_bare_labels(
    text: str,
    outline: tuple[BareLabel, ...] | None = None,
    *,
    corpus_citation_path: str = "",
) -> str:
    """Hide only authenticated marker characters, preserving source offsets."""
    outline = (
        bare_outline(text, corpus_citation_path=corpus_citation_path)
        if outline is None
        else outline
    )
    if outline is None:
        return text
    pieces: list[str] = []
    offset = 0
    for label in outline:
        if not label.proven:
            continue
        pieces.extend(
            (text[offset : label.start], " " * (label.marker_end - label.start))
        )
        offset = label.marker_end
    pieces.append(text[offset:])
    return "".join(pieces)


def slice_bare_path(
    text: str,
    fragments: tuple[str, ...],
    *,
    outline: tuple[BareLabel, ...] | None = None,
    corpus_citation_path: str = "",
) -> str | None:
    outline = (
        bare_outline(text, corpus_citation_path=corpus_citation_path)
        if outline is None
        else outline
    )
    if outline is None:
        return None
    matches = [label for label in outline if label.path == fragments]
    if len(matches) != 1:
        return None
    label = matches[0]
    if not label.proven:
        # Nothing in the text proves this unit is the subsection it is asked
        # for, so it cannot be sliced out as one.
        return None
    # The selected marker names the source unit itself. Leaving it in a leaf
    # would let downstream unstructured excerpts glue it onto operative text;
    # a selected numeric marker would also look like an operative number.
    raw = text[label.marker_end : label.end]
    start = label.marker_end + len(raw) - len(raw.lstrip())
    sliced = raw.strip()
    descendants = tuple(
        child
        for child in outline
        if child.path[: len(fragments)] == fragments
        and len(child.path) > len(fragments)
    )
    if any(child.start >= label.end or child.end > label.end for child in descendants):
        return None
    if not descendants:
        return sliced
    projected = bare_outline(sliced)
    expected = tuple(
        (
            child.path[len(fragments) :],
            child.start - start,
            child.marker_end - start,
            min(child.end - start, len(sliced)),
        )
        for child in descendants
    )
    if (
        projected is not None
        and tuple(
            (child.path, child.start, child.marker_end, child.end)
            for child in projected
        )
        == expected
    ):
        return sliced
    # A singleton descendant cannot independently authenticate its sequence.
    # Render only already proven descendant markers in the explicit layout.
    # Detached definitions have boundaries that the parenthetical recognizer
    # does not preserve, so those projections must fail before generation.
    if any(
        start <= definition_start < label.end
        for definition_start, _term in bare_definition_headers(text, outline)
    ):
        return None
    pieces: list[str] = []
    offset = start
    for child in descendants:
        pieces.extend((text[offset : child.start], f"({child.token})"))
        offset = child.marker_end
    pieces.append(text[offset : label.end])
    return "".join(pieces).strip()
