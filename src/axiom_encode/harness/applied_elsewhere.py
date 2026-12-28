"""Take a reviewed entry for a number that a text prints and another module applies.

"Expenses in excess of 40 percent of the income after all deductions" sounds like a limit.
The check therefore wants a case at exactly 40 percent. Where a second module computes that
income and takes the share of it, no case of this file can stand there. The entry names the
output that applies the number. This file then holds the number in one parameter that none
of its rules reads, and only the demand for the case falls away.

In doubt the entry changes nothing. Whether the output applies this number, to what and in
which direction is for a reviewer to say.
"""

import re
from decimal import Decimal

from . import entry_evidence as evidence
from .decided_elsewhere import _ADDRESS, _module

# A printed number that is no label such as "(1)" and no part of a word or a citation.
_NUMBER = re.compile(r"(?<![\w(.$-])\$?\d[\d,]*(?:\.\d+)?(?![\w)(]|\.\d)")


_SHARE = re.compile(r"\s*(?:%|per ?cent(?:um)?\b)")


def _section(module):
    """Where a module's section stands, and its number as a text prints it.

    ``us:regulations/7-cfr/273/9/d`` gives ``273.9`` and ``us:statutes/7/2014/e`` gives
    ``2014``. A manual or a policy has no such number.
    """
    parts = module.partition(":")[2].split("/")
    length = {"regulations": 4, "statutes": 3}.get(parts[0], 0)
    if not length or len(parts) < 3:
        raise ValueError("no section")
    return (module.partition(":")[0], *parts[:length]), ".".join(parts[2:length])


def questions(row):
    """What the reviewer has to answer, in these words."""
    to = row["applied_by"]["address"]
    return [
        f"Does the file at {to} apply exactly this number, to exactly this quantity, in the"
        " direction the page says?",
        "Does that file take the number from this one, and not write it a second time?",
        "Do the words in `named_in` stand in that text, and is the step of these words the"
        " one that the named provision prescribes?",
        "Does the parameter's description say what that file does with the number, and as long"
        " as that file isn't there, that nothing applies the number yet?",
    ]


def valid(row):
    """One number, one address in another module, and words that name the other section."""
    by, cite = row["applied_by"], row["citation_path"]
    if (
        not isinstance(by, dict)
        or by.keys() != {"address", "named_in"}
        or not isinstance(by["named_in"], dict)
        or by["named_in"].keys() != {"citation_path", "text"}
        or not all(
            isinstance(value, str) and value.strip()
            for value in (cite, by["address"], *by["named_in"].values())
        )
        or not _ADDRESS.fullmatch(by["address"])
        or len(_NUMBER.findall(row["text"])) != 1
    ):
        return False
    here, there = _module(cite), by["address"].split("#")[0]
    if here.casefold() == there.casefold():
        return False
    stands, _number = _section(_module(by["named_in"]["citation_path"]))
    # The words stand in one of the two sections and print the number of the other.
    return any(
        stands == _section(one)[0]
        and re.search(
            rf"(?<![\w.]){re.escape(_section(other)[1])}(?!\w|\.\d)",
            by["named_in"]["text"],
        )
        is not None
        for one, other in ((here, there), (there, here))
    )


def place(row):
    """Where the one number of these words stands in the stored text, with its percent."""
    (found,) = _NUMBER.finditer(row["text"])
    share = _SHARE.match(row["text"], found.end())
    start = row["physical_start"]
    return start + found.start(), start + (share or found).end()


def _value(words):
    """The number that the words print, a share as a part of one."""
    (found,) = _NUMBER.finditer(words)
    value = Decimal(found.group().strip("$").replace(",", ""))
    return value / 100 if _SHARE.match(words, found.end()) else value


def shown(row, text, payload):
    """Whether one parameter holds the number for these words, and nothing here reads it."""
    from . import reviewed_readings as readings

    start, end = readings.span(row)
    rules = payload["rules"]
    holders = [
        rule
        for rule in rules
        if any(
            readings.related(source or row["citation_path"], row["citation_path"])
            and evidence.holds(quote, row["text"])
            for _path, source, quote in evidence.quotes(rule)
        )
    ]
    if len(holders) != 1 or holders[0].get("kind") != "parameter":
        return False
    (holder,) = holders
    name = holder["name"]
    # What a person reads may name the parameter. Nothing that the engine reads may.
    read = [
        {k: v for k, v in rule.items() if k not in ("description", "label", "metadata")}
        for rule in rules
        if rule is not holder
    ]
    value = _value(row["text"])
    return (
        len(holder["versions"]) == 1
        and holder["versions"][0].keys()
        <= {"effective_from", "effective_to", "formula"}
        and re.fullmatch(r"\d+(?:\.\d+)?", str(holder["versions"][0]["formula"]))
        is not None
        and Decimal(str(holder["versions"][0]["formula"])) == value
        and row["applied_by"]["address"] in str(holder.get("description")).split()
        and [rule["name"] for rule in rules].count(name) == 1
        and re.search(rf"\b{re.escape(name)}\b", str(read)) is None
        # Nor does another rule write the number itself.
        and not any(
            Decimal(written) == value
            for rule in read
            for written in re.findall(
                r"(?<![\w.])(?:\d+\.?\d*|\.\d+)(?![\w.])", str(rule.get("versions"))
            )
        )
        and any(
            evidence.covers(text, quote, start, end, once=True)
            for _path, _source, quote in evidence.quotes(holder)
        )
    )


def steps(row):
    """What would meet the entry, for the finding on its number."""
    return (
        f" For `{row['text']}`, {row['applied_by']['address']} applies the number. One"
        " parameter with one version holds it here and quotes all of these words, in a"
        " passage that stands only once in the text. Its formula is the number alone, a"
        " percentage as a part of one, and its description names that address, between"
        " blanks. No other rule quotes all of these words, and no rule of this file reads"
        " the parameter or writes the number itself."
    )
