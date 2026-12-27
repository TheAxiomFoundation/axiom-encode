"""One clause with two amounts: for a joint return, and for every other return.

"... as exceeds $75,000 ($150,000 in the case of a joint return)" prints two amounts for
one place of a formula. A return is one or the other, so no run of a formula uses both.
For a unit of title 26 the formula check therefore also takes such a clause as shown by
two results, one for each kind of return:

- their names differ in one word, ``joint`` in one and ``other`` in the other;
- each belongs to the clause, as any rule for a clause, and is asserted in a case;
- the one with ``joint`` uses the amount in the brackets, the other one the amount before
  them, and each uses every other number of the clause. With two such pairs in a clause,
  each result uses its own amount of both;
- no rule mixes the two: a rule that reads a name of one kind has that word, and not
  the other, in its own name.

Only these printed words count. A clause in other words, and a module in another form,
is judged as before.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

_AMOUNT = r"[0-9]{1,3}(?:,[0-9]{3})*"
_PAIR = re.compile(
    rf"(?<![\w$.,-])\$(?P<other>{_AMOUNT})\s"
    rf"\(\$(?P<joint>{_AMOUNT})\sin\sthe\scase\sof\sa\sjoint\sreturn\)"
)
_NAME = re.compile(r"[A-Za-z_]\w*")


@dataclass(frozen=True)
class PrintedPairs:
    """The places of the amounts for each kind of return, and the words of one pair."""

    joint: tuple[tuple[int, int], ...]
    other: tuple[tuple[int, int], ...]
    joint_amounts: tuple[str, ...]
    other_amounts: tuple[str, ...]

    @property
    def advice(self) -> str:
        joint, other = (
            " and ".join(f"${amount}" for amount in amounts)
            for amounts in (self.joint_amounts, self.other_amounts)
        )
        return (
            " No run can use the amount for a joint return and the one for every other "
            "return. Write two results whose names differ only in `joint` and `other`, "
            "with this clause quoted in both and each asserted in a case: `joint` uses "
            f"{joint}, `other` uses {other}. A rule that reads a name with one of these "
            "words needs the same word in its own name."
        )


def printed_pairs(text: str, *, corpus_citation_path: str) -> PrintedPairs | None:
    """The pairs of a clause of title 26, if it prints any."""

    if not corpus_citation_path.startswith("us/statute/26/"):
        return None
    found = [m for m in _PAIR.finditer(text) if m["joint"] != m["other"]]
    if not found:
        return None
    return PrintedPairs(
        tuple(m.span("joint") for m in found),
        tuple(m.span("other") for m in found),
        tuple(m["joint"] for m in found),
        tuple(m["other"] for m in found),
    )


def paired_names(formulas: Mapping[str, str]) -> dict[str, str]:
    """Each ``joint`` name of a module with its ``other`` name, if no rule mixes them.

    ``formulas`` holds the text of every formula of each rule, without comments.
    """

    pairs = {}
    for name in formulas:
        words = name.split("_")
        if words.count("joint") == 1:
            words[words.index("joint")] = "other"
            if "_".join(words) in formulas:
                pairs[name] = "_".join(words)
    kind = {**dict.fromkeys(pairs, "joint"), **dict.fromkeys(pairs.values(), "other")}
    for name, formula in formulas.items():
        own = {kind[name]} if name in kind else {"joint", "other"} & {*name.split("_")}
        read = {kind[word] for word in _NAME.findall(formula) if word in kind}
        if read and read != own:
            return {}
    return pairs
