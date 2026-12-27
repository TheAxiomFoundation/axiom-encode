"""List places where a paragraph may begin inside a line after a finished sentence.

`recognize_source_structure` leaves out a label inside a line when words of a
reference stand shortly before it: in "(a) Rent under this section. (b) Fees."
it reads (a) alone. So no check asks for (b).

This step stands beside that outline and never changes it. It finds such places by
one closed form and can be wrong: a quoted sample can have the same form. It reads
few forms of citation. So its finding is advisory and only asks a person to look. No
model reviewer gets it (``checks.PEOPLE_ONLY_CHECKS``): a wrong place would cost a
review.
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
    title="The check couldn't tell whether a rule covers a place in the source",
    requires=(
        "The module covers each place where a paragraph may begin inside a line "
        "after a finished sentence and that the unit's outline doesn't have."
    ),
    why=(
        "The outline leaves a paragraph out when a reference stands shortly before "
        "it, so no other finding asks for it. This check reads few forms of citation, "
        "and the place can be no paragraph at all."
    ),
    fix=(
        "Look at each place. If a paragraph begins there that states a rule, and the "
        "module doesn't have the rule, encode it."
    ),
    cause="encoder_output",
    gate="ci",
    site=(
        "axiom_encode/harness/paragraph_after_reference.py:"
        "paragraph_after_reference_issues"
    ),
    enforcement="advisory",
)

# The finding prints so many places and counts the rest.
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
_RESERVED = re.compile(r"reserved\s*[.;]?", flags=re.IGNORECASE)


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
    quoted = sc._outline_quote_spans(source_text)
    if quoted is None:
        # A quotation that never ends doesn't show what it holds.
        return ()
    found = [
        (match.start("mark"), match)
        for match in _BEGINNING.finditer(source_text)
        if match.start("mark") not in starts
        and not any(start < match.start("mark") < end for start, end in quoted)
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


def _states_nothing(paragraph: str) -> bool:
    """Whether a paragraph, with its label, is omitted or reserved."""

    return (
        sc._is_editorial_omission(paragraph)
        or _RESERVED.fullmatch(sc._strip_source_clause_marker(paragraph)) is not None
    )


def _rule_sources(payload: Mapping[str, Any]) -> Iterator[tuple[dict[str, Any], str]]:
    for rule in payload.get("rules") or ():
        if isinstance(rule, dict) and not sc.is_delegates_record(rule):
            yield rule, str(rule.get("source") or "")


def _sign_names_this_unit(prefix: str, corpus_citation_path: str) -> bool:
    """Whether a section sign after ``prefix`` can cite this unit.

    A federal unit needs its own title there. A State's code has many names, so
    there only a title of the U.S. Code shows another unit.
    """

    if corpus_citation_path.lower().startswith("us/"):
        return sc._section_sign_names_this_unit(prefix, corpus_citation_path)
    return sc._US_CODE_TITLE_BEFORE_SECTION_SIGN.search(prefix) is None


def _cited_paths(
    payload: Mapping[str, Any],
    *,
    corpus_citation_path: str,
    branches: Sequence[sc.SourceStructureBranch],
) -> set[tuple[str, ...]]:
    """The addresses in this unit that the rules' `source:` strings name."""

    section = corpus_citation_path.rstrip("/").rsplit("/", 1)[-1]
    paths: set[tuple[str, ...]] = set()
    for rule, source in _rule_sources(payload):
        # "(b) (1)" would be read as (b). "§ 2020" can also stand in a citation of
        # another title.
        if re.search(r"\)\s+\(", source) is None and all(
            _sign_names_this_unit(source[: sign.start()], corpus_citation_path)
            for sign in re.finditer(rf"§+\s*{re.escape(section)}", source)
        ):
            paths |= sc._paths_from_source_reference(
                source,
                corpus_citation_path=corpus_citation_path,
                branches=branches,
                list_continuations=str(rule.get("kind") or "").strip().lower()
                in {"derived", "derived_relation"},
            )
    return paths


def _quoted_passages(
    payload: Mapping[str, Any], source_text: str, *, corpus_citation_path: str
) -> list[tuple[int, int]]:
    """Where the unit prints each proof excerpt that it prints once."""

    excerpts = {
        excerpt
        for rule, _source in _rule_sources(payload)
        for citation, excerpt in sc._rule_source_excerpts(rule)
        if citation.strip("/").lower() == corpus_citation_path.strip("/").lower()
    }
    passages = []
    for excerpt in excerpts:
        pattern = r"\s+".join(re.escape(word) for word in excerpt.split())
        places = [match.span() for match in re.finditer(pattern, source_text)]
        if len(places) == 1:
            passages += places
    return passages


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
    """One advisory finding for the places of a U.S. unit that a reader has to see."""

    if sc._US_CORPUS_CITATION_PATH.match(corpus_citation_path) is None:
        return ()
    listed = paragraph_beginnings(source_text, branches)
    if not listed:
        return ()
    sources = [source for _rule, source in _rule_sources(payload)]
    cited = _cited_paths(
        payload, corpus_citation_path=corpus_citation_path, branches=branches
    )
    passages = _quoted_passages(
        payload, source_text, corpus_citation_path=corpus_citation_path
    )
    # The deferral nearest to a paragraph comes first.
    deferrals = sorted(
        _deferrals(payload, corpus_citation_path),
        key=lambda entry: len(entry[0]),
        reverse=True,
    )
    lines: list[str] = []
    for item in listed:
        text = source_text[item.start : item.end].strip()
        around = [
            (output, reason)
            for place, output, reason in deferrals
            if place == item.path[: len(place)]
        ]
        # A `source:` or a reason names a paragraph as the deferral check reads one
        # of a branch: this unit, the whole address and no label after it.
        patterns = sc._current_statute_branch_patterns(
            corpus_citation_path, item.path, strict_terminal=True
        )
        if (
            _states_nothing(text)
            or item.path in cited
            or any(
                pattern.search(words)
                for pattern in patterns
                for words in (*sources, *(reason for _output, reason in around))
            )
            or any(
                item.start <= start
                and end <= item.end
                and sc._holds_a_whole_word(
                    source_text, max(start, item.words_start), end
                )
                for start, end in passages
            )
        ):
            continue
        address = sc._branch_citation(
            corpus_citation_path,
            sc.SourceStructureBranch(
                path=item.path,
                kind="paragraph",
                label=item.labels[-1],
                text=text,
                start=item.start,
                end=item.end,
                display_path=item.labels,
            ),
        )
        lines.append(
            f"- characters {item.start}:{item.end}, perhaps {address}: "
            f"`{sc._bounded_source_feedback_excerpt(text, limit=120)}`"
        )
        # A `source:` that prints the label, else the deferral around the place.
        near = [source for source in sources if f"({item.labels[-1]})" in source]
        near = near or [output for output, _reason in around]
        if near:
            citation = sc._bounded_source_feedback_excerpt(near[0], limit=120)
            lines[-1] += f" Nearest citation: `{citation}`."
    if not lines:
        return ()
    count, rest = len(lines), len(lines) - MAX_LISTED_PARAGRAPHS
    if rest > 0:
        lines = [*lines[:MAX_LISTED_PARAGRAPHS], f"- and {rest} more."]
    return (
        ValidationIssue(
            "[complete-source-unit:structure] The check couldn't tell whether a rule "
            f"covers these places in {corpus_citation_path}. Please look:\n"
            + "\n".join(lines),
            check=CHECK_PARAGRAPH_AFTER_REFERENCE,
            subject=IssueSubject(citation=corpus_citation_path),
            expected="a reader's look at each place",
            found=f"{count} not settled",
        ),
    )
