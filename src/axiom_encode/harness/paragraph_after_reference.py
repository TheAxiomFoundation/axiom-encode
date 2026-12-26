"""Ask for paragraphs that stand on one line after a finished sentence.

`recognize_source_structure` leaves out a label inside a line when words of a
reference stand shortly before it: in "(a) Rent under this section. (b) Fees."
it reads (a) alone. So nothing asks for (b).

This step stands beside that outline and never changes it. It lists such
beginnings by one closed form, and one finding of its own names each of them
that no rule and no deferral answers for. What isn't clear isn't listed.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check

from . import source_completeness as sc

CHECK_PARAGRAPH_AFTER_REFERENCE = declare_check(
    "complete-source-unit:structure/paragraph-after-reference",
    title="A paragraph after a finished sentence is not answered",
    requires=(
        "Each paragraph that begins inside a line, after a full stop that ends "
        "a sentence, and that carries the next label of its series, is answered "
        "by a rule or by a deferral that names it or quotes its own words."
    ),
    why=(
        "The outline of the unit leaves such a paragraph out when a reference "
        "stands shortly before it. Then no other structure finding asks for it, "
        "and a deferral of the part around it covers a duty that it never names."
    ),
    fix=(
        "Encode each listed paragraph in a rule that quotes a passage from its "
        "own words, printed once in the unit, or that names its label in "
        "`source:`. Or add a "
        "`module.deferred_outputs` entry for a part that holds it, with a "
        "`reason` that names the paragraph or quotes such a passage. A deferral "
        "of a larger part alone doesn't answer for it."
    ),
    cause="encoder_output",
    gate="ci",
    site=(
        "axiom_encode/harness/paragraph_after_reference.py:"
        "paragraph_after_reference_issues"
    ),
)

# The finding prints so many open paragraphs and counts the rest.
MAX_LISTED_PARAGRAPHS = 20

_BEGINNING = re.compile(r"\. (?P<mark>\((?P<label>[A-Za-z0-9]{1,6})\)) (?=[A-Z])")
_BLANKS = re.compile(r"\s*")
_PRINTED_LABEL = re.compile(r"\((?P<label>[A-Za-z0-9]{1,6})\)")
# The word before a full stop. After a digit or a closing mark the stop ends the
# sentence. After a word it does unless the word may be shortened: "sec. (b)".
_LAST_WORD = re.compile(r"[A-Za-z]+\Z")
_SHORTENED_WORDS = frozenset(
    "sec secs sect sects subsec subsecs sub subs subd subds subdiv subdivs par pars "
    "para paras subpar subpars subpara subparas subcl subcls subch subchs subpt "
    "subpts subtit subtits art arts chap chaps div divs tit tits app apps appx reg "
    "regs rul ruls rev revs proc procs ord ords res amend amends const consts "
    "stat stats supp supps suppl comp comps gen ann anns admin adm dept pub treas "
    "fed col cols fig figs tab tabs eq eqs ex exs exh exhs att atts sched scheds sch "
    "schs vol vols ed eds no nos num nums ibid id cap cir al seq etc viz cf supra "
    "infra op cit inc co corp assn bros jr sr dr mr mrs ms st ave blvd hon rep sen "
    "gov in ft approx est max min avg mo mos yr yrs hr hrs wk wks qtr cont "
    "jan feb mar apr jun jul aug sep sept oct nov dec "
    "ala ariz ark cal calif colo conn del fla ga haw ida ill ind kan kans ky la mass "
    "me mich minn miss mont neb nebr nev okla ore oreg pa penn tenn tex va wash wis "
    "wisc wyo".split()
)
# A word in capitals may be a shortened one too ("PT.", "CL."), but not these.
_AGENCIES_AND_PROGRAMS = frozenset(
    "AFDC CHIP CMS CSFP DHS DOL DSS EBT EITC FDPIR FNS HHS HUD INS IRS LIHEAP OMB "
    "RSDI SNAP SSA SSDI SSI SSN TANF UI USCIS USDA VA WIC".split()
)
# A paragraph with no more words than this states no duty.
_NO_DUTY = re.compile(
    r"(?:Reserved|Repealed|Omitted|Deleted|Removed|Revoked|Rescinded|Vacant|Expired)"
    r"\s*\.?\s*",
    flags=re.IGNORECASE,
)
_QUOTED_WORDS = re.compile('["\u201c]([^"\u201c\u201d]+)["\u201d]')


@dataclass(frozen=True)
class ParagraphBeginning:
    """One paragraph that the outline doesn't have at this place."""

    # Printed labels from the top level down, and the same in small letters.
    labels: tuple[str, ...]
    start: int
    end: int
    # Where its label ends.
    words_start: int

    @property
    def path(self) -> tuple[str, ...]:
        return tuple(label.lower() for label in self.labels)


@dataclass(frozen=True)
class _Open:
    """A paragraph that may go on at the place that is read."""

    # The place in the outline. For a paragraph of this step it is the place of
    # the sibling before it, since the outline reads the text as that one's.
    outline_path: tuple[str, ...]
    labels: tuple[str, ...]
    # Its own label if the text prints one in brackets.
    mark: str
    end: int


def _ends_a_sentence(before: str) -> bool:
    """Whether the full stop after ``before`` ends a sentence."""

    word = _LAST_WORD.search(before)
    if word is None:
        return before[-1:].isalnum() or before[-1:] in tuple(")]%\"'\u201d\u2019")
    letters = word.group()
    if before[: word.start()][-1:].isdigit():
        # "section 1396a."
        return True
    if letters.isupper():
        return letters in _AGENCIES_AND_PROGRAMS
    # One letter is a shortened word or a name: "p.m.", "item a.".
    return (
        len(letters) > 1
        and letters.lower() not in _SHORTENED_WORDS
        and re.search(r"[aeiouy]", letters, flags=re.IGNORECASE) is not None
    )


def _follows(previous: str, label: str) -> bool:
    """Whether ``label`` is the next one after ``previous`` in some series."""

    if previous.isdigit() or label.isdigit():
        return (
            previous.isdigit()
            and label.isdigit()
            and not label.startswith("0")
            and int(label) == int(previous) + 1
        )
    if not (
        previous.isalpha()
        and label.isalpha()
        and previous.islower() == label.islower()
        and previous.isupper() == label.isupper()
    ):
        return False
    first, second = previous.lower(), label.lower()
    if len(set(first)) == len(set(second)) == 1:
        if len(first) == len(second) <= 2 and ord(second[0]) == ord(first[0]) + 1:
            return True
        if (first, second) == ("z", "aa"):
            return True
    before, after = sc._roman_outline_value(first), sc._roman_outline_value(second)
    return before is not None and after is not None and after == before + 1


def _opens_a_roman_series(
    label: str, marks: Sequence[tuple[int, str]], position: int
) -> bool:
    """Whether (i) after (h) may be a first roman numeral: (ii) comes before (j)."""

    if label not in {"i", "I"}:
        return False
    second, letter = ("ii", "j") if label == "i" else ("II", "J")
    for start, mark in marks:
        if start > position and mark in {second, letter}:
            return mark == second
    return False


def paragraph_beginnings(
    source_text: str, branches: Sequence[sc.SourceStructureBranch]
) -> tuple[ParagraphBeginning, ...]:
    """The beginnings of paragraphs that ``branches`` doesn't have at that place.

    The form is closed: a full stop that ends a sentence, one space, a label, one
    space, a capital letter. The label is the next one after exactly one open
    paragraph, of the outline or of this list, and no other paragraph has the
    same place in the law.
    """

    # A branch can start with the blanks before its label.
    outline = sorted(
        (
            (_BLANKS.match(source_text, branch.start).end(), branch)
            for branch in branches
            if branch.path
        ),
        key=lambda entry: (entry[0], len(entry[1].path)),
    )
    starts = {start for start, _branch in outline}
    found = [
        (match.start("mark"), match)
        for match in _BEGINNING.finditer(source_text)
        if match.start("mark") not in starts
        and _ends_a_sentence(source_text[max(0, match.start() - 60) : match.start()])
    ]
    if not found or not outline:
        return ()
    printed = [
        (start, mark.group("label") if mark is not None else "")
        for start, _branch in outline
        for mark in (_PRINTED_LABEL.match(source_text, start),)
    ]
    marks = sorted([*printed, *((start, match["label"]) for start, match in found)])
    taken = {branch.path for _start, branch in outline}
    events = sorted(
        [
            *((start, 0, index) for index, (start, _branch) in enumerate(outline)),
            *((start, 1, index) for index, (start, _match) in enumerate(found)),
        ]
    )
    open_paragraphs: list[_Open] = []
    listed: list[ParagraphBeginning] = []
    for start, kind, index in events:
        if kind == 0:
            branch = outline[index][1]
            open_paragraphs = [
                item
                for item in open_paragraphs
                if len(item.outline_path) < len(branch.path)
                and branch.path[: len(item.outline_path)] == item.outline_path
            ]
            label = printed[index][1]
            if label.lower() != branch.path[-1]:
                label = ""
            above = (
                open_paragraphs[-1]
                if open_paragraphs
                else _Open(outline_path=(), labels=(), mark="", end=0)
            )
            between = branch.path[len(above.outline_path) : -1]
            open_paragraphs.append(
                _Open(
                    outline_path=branch.path,
                    labels=(*above.labels, *between, label or branch.path[-1]),
                    mark=label,
                    end=branch.end,
                )
            )
            continue
        match = found[index][1]
        label = match["label"]
        siblings = [
            (depth, item)
            for depth, item in enumerate(open_paragraphs)
            if start < item.end and item.mark and _follows(item.mark, label)
        ]
        if len(siblings) != 1 or _opens_a_roman_series(label, marks, start):
            continue
        depth, sibling = siblings[0]
        labels = (*sibling.labels[:-1], label)
        path = tuple(part.lower() for part in labels)
        if path in taken:
            continue
        taken.add(path)
        open_paragraphs = [
            *open_paragraphs[:depth],
            replace(sibling, labels=labels, mark=label),
        ]
        listed.append(
            ParagraphBeginning(
                labels=labels,
                start=start,
                end=len(source_text),
                words_start=match.end(),
            )
        )
    bounds = sorted({*starts, *(item.start for item in listed), len(source_text)})
    return tuple(
        replace(item, end=bounds[bisect.bisect_right(bounds, item.start)])
        for item in listed
    )


@dataclass(frozen=True)
class _Row:
    """The unit's text with single spaces, to find quotes in it."""

    text: str
    offsets: tuple[int, ...]

    @classmethod
    def of(cls, source_text: str) -> _Row:
        characters, offsets = [], []
        for match in re.finditer(r"\s+|\S", source_text):
            blank = match.group().isspace()
            characters.append(" " if blank else match.group())
            offsets.append(match.start())
        return cls("".join(characters), tuple(offsets))

    def paragraph_quoted(
        self, quote: str, paragraphs: Sequence[ParagraphBeginning]
    ) -> ParagraphBeginning | None:
        """The paragraph that holds ``quote``, if the unit prints it once.

        The quote needs a whole word beside the paragraph's label.
        """

        quote = sc._collapse_text(quote)
        first = self.text.find(quote) if quote else -1
        if first < 0 or self.text.find(quote, first + 1) >= 0:
            return None
        last = first + len(quote)
        for item in paragraphs:
            if item.start <= self.offsets[first] and self.offsets[last - 1] < item.end:
                while first < last and self.offsets[first] < item.words_start:
                    first += 1
                return item if sc._holds_a_whole_word(self.text, first, last) else None
        return None


def _branch_of(paragraph: ParagraphBeginning, text: str) -> sc.SourceStructureBranch:
    return sc.SourceStructureBranch(
        path=paragraph.path,
        kind="paragraph",
        label=paragraph.labels[-1],
        text=text[paragraph.start : paragraph.end].strip(),
        start=paragraph.start,
        end=paragraph.end,
        display_path=paragraph.labels,
    )


def _has_the_levels_of(short: tuple[str, ...], long: tuple[str, ...]) -> bool:
    levels = iter(long)
    return all(label in levels for label in short)


def _paragraph_named(
    cited: tuple[str, ...],
    paragraphs: Sequence[ParagraphBeginning],
    outline: set[tuple[str, ...]],
) -> ParagraphBeginning | None:
    """The one paragraph of the list that ``cited`` names by its own label.

    The outline can have a level too many or too few above a paragraph: it reads
    subsection (k)(6) of a U.S. Code section as (k)(B)(6) when (6) follows a
    subparagraph on the same line. So the cited address may leave levels out or
    add some, unless it is another paragraph's address or fits two.
    """

    for item in paragraphs:
        if item.path == cited:
            return item
    if not cited or cited in outline:
        return None
    fitting = [
        item
        for item in paragraphs
        if item.path[-1] == cited[-1]
        and (
            _has_the_levels_of(cited, item.path) or _has_the_levels_of(item.path, cited)
        )
    ]
    return fitting[0] if len(fitting) == 1 else None


def _addresses_in(reason: str, corpus_citation_path: str) -> set[tuple[str, ...]]:
    """The addresses inside this unit that a deferral's reason spells out."""

    return {
        tuple(re.findall(r"[a-z0-9]+", match["address"].lower()))
        for alias in sc._authoritative_source_unit_aliases(corpus_citation_path)
        for match in re.finditer(
            rf"(?<![A-Za-z0-9_]){re.escape(alias)}"
            r"(?P<address>(?:\([A-Za-z0-9]+\))+)",
            reason,
            flags=re.IGNORECASE,
        )
    }


def _deferrals(
    payload: Mapping[str, Any], corpus_citation_path: str
) -> Iterator[tuple[tuple[str, ...], str, str]]:
    """The deferred place, output and reason of each entry of this unit."""

    module = payload.get("module")
    records = module.get("deferred_outputs") if isinstance(module, Mapping) else None
    for record in records if isinstance(records, list) else ():
        if not isinstance(record, dict):
            continue
        output = str(record.get("output") or "").strip()
        target = output.partition("#")[0]
        for anchor in sc._deferral_anchor_bases(corpus_citation_path):
            if target == anchor or target.startswith(f"{anchor}/"):
                place = tuple(
                    part.lower() for part in target[len(anchor) :].split("/") if part
                )
                yield place, output, str(record.get("reason") or "")
                break


def paragraph_after_reference_issues(
    payload: Mapping[str, Any],
    source_text: str,
    *,
    corpus_citation_path: str,
    branches: Sequence[sc.SourceStructureBranch],
) -> tuple[ValidationIssue, ...]:
    """One finding for the listed paragraphs of a U.S. unit that nothing answers for."""

    if sc._US_CORPUS_CITATION_PATH.match(corpus_citation_path) is None:
        return ()
    listed = paragraph_beginnings(source_text, branches)
    paragraphs = [
        item
        for item in listed
        if _NO_DUTY.fullmatch(source_text, item.words_start, item.end) is None
    ]
    if not paragraphs:
        return ()
    row = _Row.of(source_text)
    outline = {branch.path for branch in branches}
    cited: set[tuple[str, ...]] = set()
    quotes: set[str] = set()
    for rule in payload.get("rules") or ():
        if not isinstance(rule, dict) or sc.is_delegates_record(rule):
            continue
        cited |= sc._paths_from_source_reference(
            str(rule.get("source") or ""),
            corpus_citation_path=corpus_citation_path,
            branches=branches,
            list_continuations=str(rule.get("kind") or "").strip().lower()
            in {"derived", "derived_relation"},
        )
        quotes |= {
            excerpt
            for citation, excerpt in sc._rule_source_excerpts(rule)
            if citation.strip("/").lower() == corpus_citation_path.strip("/").lower()
        }
    answered = {_paragraph_named(path, listed, outline) for path in cited}
    answered |= {row.paragraph_quoted(quote, listed) for quote in quotes}
    deferrals = list(_deferrals(payload, corpus_citation_path))
    for place, _output, reason in deferrals:
        answered.add(_paragraph_named(place, listed, outline))
        named = {
            _paragraph_named(path, listed, outline)
            for path in _addresses_in(reason, corpus_citation_path)
        } | {
            row.paragraph_quoted(match[1], listed)
            for match in _QUOTED_WORDS.finditer(reason)
        }
        # A reason speaks for the paragraphs inside the part that is deferred.
        answered |= {
            item for item in named if item and item.path[: len(place)] == place
        }
    missing = [item for item in paragraphs if item not in answered]
    if not missing:
        return ()
    lines: list[str] = []
    for item in missing[:MAX_LISTED_PARAGRAPHS]:
        branch = _branch_of(item, source_text)
        larger = [
            output
            for place, output, _reason in deferrals
            if place and place == item.path[: len(place)]
        ]
        lines.append(
            f"- {sc._branch_citation(corpus_citation_path, branch)} (characters "
            f"{item.start}:{item.end}): "
            f"`{sc._bounded_source_feedback_excerpt(branch.text, limit=160)}`"
            + (
                f" The deferral `{larger[0]}` is of a larger part and doesn't "
                "answer for it by itself."
                if larger
                else ""
            )
        )
    count = len(missing)
    rest = count - len(lines)
    if rest:
        lines.append(f"- and {rest} more, not printed here.")
    form = sc._branch_reason_citation_form(
        corpus_citation_path, _branch_of(missing[0], source_text)
    )
    # A manual or form unit gets no credit for a deferral, so none is offered.
    deferral = (
        ", or by a deferral whose `reason` holds that passage in quotation marks or "
        "the address"
        if sc._manual_or_form_module_target(corpus_citation_path) is None
        else ""
    )
    return (
        ValidationIssue(
            "[complete-source-unit:structure] "
            f"{count} paragraph{'s' if count > 1 else ''} of {corpus_citation_path} "
            f"begin{'' if count > 1 else 's'} inside a line after a finished "
            "sentence, and no rule and no deferral names or quotes "
            f"{'them' if count > 1 else 'it'}. Answer for each by a proof excerpt of "
            "its own words that the unit prints once, or by a rule's `source:` with "
            f"its address, in the form `{form or corpus_citation_path}`{deferral}. "
            "The outline can be wrong above a paragraph's last label: where the law "
            "gives another address than the one here, use a passage.\n"
            + "\n".join(lines),
            check=CHECK_PARAGRAPH_AFTER_REFERENCE,
            subject=IssueSubject(citation=corpus_citation_path),
            expected="a rule or a deferral that names or quotes each paragraph",
            found=f"{count} unanswered",
        ),
    )
