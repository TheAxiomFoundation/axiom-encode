"""Read "80KW" in New Zealand law as a label, not as German sentence 80 (#2879).

The reader of German sentence numbers ("1Die Regel gilt. 2Die Ausnahme ...") takes the 80
of "section 80KW" for a sentence that starts there. New Zealand numbers inserted sections
this way. But the text from there on can hold a subsection that nothing else asks for. So
the structure check goes on asking for that text, under a name that says what it is.

What changes is the quote that meets the demand. It had to start in the middle of the
label ("80KW of the Tax Administration Act 1994"), as nobody quotes a law. Now a quote
that runs over the label counts too, if it holds a word of what follows the sentence with
the label, or, where nothing follows, the label itself.
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import replace
from itertools import islice
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .source_completeness import SourceStructureBranch

LABEL_PREFIX = "label-"
_LABEL = re.compile(r"[1-9]\d?[A-Z]{2,}(?!\w)")
_LABEL_LINE = re.compile(
    r"^[^\S\n]*(?:\d+[A-Z]*|[a-z]{1,4}|[A-Z]{1,2})[^\S\n]*$", re.MULTILINE
)
_SENTENCE_END = re.compile(r"[.;:](?!\w)|\n|\Z")
_WORD = re.compile(r"[^\W\d_]{2,}")


def name_label_texts(
    branches: Iterable["SourceStructureBranch"], source_text: str
) -> list["SourceStructureBranch"]:
    """The branches, without a German sentence that starts at such a label."""

    named = []
    for branch in branches:
        label = _LABEL.match(source_text, branch.start)
        if branch.kind == "sentence" and label is not None:
            *parents, sentence = branch.path
            number = sentence.removeprefix("satz-")
            branch = replace(
                branch,
                path=(*parents, LABEL_PREFIX + number),
                label=f"text from `{label.group()}` on",
            )
        named.append(branch)
    return named


def label_texts_met(
    source_text: str, branches: Iterable["SourceStructureBranch"], quotes: Sequence[str]
) -> dict[tuple[str, ...], set[int]]:
    """The paths of the label texts that the quotes meet, and the quotes that do it.

    Texts with the same number share a path, so each of them has to be met. A quote that
    the source prints twice has no place and meets none.
    """

    texts: dict[tuple[str, ...], list[SourceStructureBranch]] = {}
    for branch in branches:
        if branch.path and branch.path[-1].startswith(LABEL_PREFIX):
            texts.setdefault(branch.path, []).append(branch)
    if not texts:
        return {}
    # The label of a subsection, alone on its line, is no word of the law.
    law = _LABEL_LINE.sub(lambda line: " " * len(line.group()), source_text)
    places = [_only_place(source_text, quote) for quote in quotes]

    def meets(text: "SourceStructureBranch", place: tuple[int, int] | None) -> bool:
        if place is None:
            return False
        following = _SENTENCE_END.search(law, text.start).end()
        words = [word.span() for word in _WORD.finditer(law, following, text.end)]
        # Without a word behind the sentence, the label stands for the sentence.
        words = words or [_LABEL.match(source_text, text.start).span()]
        return any(place[0] <= start and end <= place[1] for start, end in words)

    met = {}
    for path, parts in texts.items():
        by = [{n for n, place in enumerate(places) if meets(p, place)} for p in parts]
        if all(by):
            met[path] = set().union(*by)
    return met


def _only_place(source_text: str, quote: str) -> tuple[int, int] | None:
    pattern = r"\s+".join(map(re.escape, quote.split()))
    found = list(islice(re.finditer(pattern, source_text), 2)) if pattern else []
    return found[0].span() if len(found) == 1 else None
