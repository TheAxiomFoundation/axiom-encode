"""A printed "100 percent of" one amount, shown by a named share of 1.

The check for a witnessed computation simplifies a formula before it compares it with
the sentence. ``level * share`` with a share of 1 became ``level``, so a rule for "The
net income limit is 100% of the FPL" was refused in every form, while 99 and 130
percent passed.

This module reads one closed form of sentence and one closed form of formula. The
sentence says that something is 100 percent of one amount, and nothing else: no other
number, no bound, no second step or amount except a printed "divided by 12". The
formula multiplies one amount by one parameter worth 1 that quotes this percentage,
and does nothing else. If both fit, the check keeps the share in the formula and goes
on as it does for 130 percent. It decides about every other sentence and every other
formula as if this module didn't exist.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from .dated_poverty_share import _factors

if TYPE_CHECKING:
    from .source_completeness import SourceStructureBranch

_PERCENT_MARK = re.compile(r"[%‰]|\bper\s*cent|\bpct\b", re.IGNORECASE)
_HUNDRED = (
    r"(?:(?<![\w.,/$+−–-])100(?:\.0+)?\s*(?:%|per\s?cent\b)"
    r"|(?<![\w-])one[\s-]hundred\s+per\s?cent\b)"
)
_HUNDRED_PERCENT = re.compile(_HUNDRED, re.IGNORECASE)
_SHARE_OF = re.compile(rf"{_HUNDRED}\s+of\s+(?=[a-z])", re.IGNORECASE)
# The words that make the share the amount itself, directly before it. "Equal to"
# follows no "than or", and "of" only a word for the amount.
_IS = re.compile(
    r"(?:\b(?:is|are|be|equals?|receives?|set\s+at|based\s+on|(?:limit|standard|test)\s+of)"
    r"|(?<!\bor)\s(?:is\s+)?equal\s+to)\s+\Z",
    re.IGNORECASE,
)
# What the sentence compares with the share is no amount that a rule computes.
_CONDITION = re.compile(
    r"\b(?:if|when|where|whose|whether|unless|until|while)\b[^,;:]*\Z", re.IGNORECASE
)
# The rest of the sentence after "of": the name of one amount and no list, further
# clause or sentence.
_ONE_AMOUNT = re.compile(r"[^\W\d_](?:[^\W\d_]|[\s()'’-](?!-))*\.?\s*\Z")
# A pointer to another page is no part of the amount.
_POINTER = re.compile(r"\s*\(see\s[^()$%]*\)", re.IGNORECASE)
_BY_TWELVE = re.compile(r"\s+divided\s+by\s+(?:12|twelve)(?=\.?\s*\Z)", re.IGNORECASE)
_SECOND_AMOUNT = re.compile(
    r"\n\s*\n|\b(?:and|or|nor|but|with|without|each|every|as\s+well|together"
    r"|in\s+addition|except|excluding|including|then|after|before|unless|if|when)\b",
    re.IGNORECASE,
)
# Bounds, permissions and approximations, and words for a number.
_IN_DOUBT = re.compile(
    r"\b(?:no|not|never|nor|neither|cannot|least|most|min(?:imum)?|up\s+to|exceed\w*"
    r"|excess|above|below|under|over|beyond|within|between|more|less|fewer|greater"
    r"|lesser|higher|lower|smaller|larger|whichever|either"
    r"|may|might|can|could|should|would|optional\w*|options?"
    r"|approximately|about|around|nearly|almost|roughly|estimated"
    r"|first|single)\b",
    re.IGNORECASE,
)
# Multiples that the check's own list of operations leaves out.
_MULTIPLE = re.compile(
    r"\b(?:half|halves|quarters?|twice|double|triple|dozen|times)\b", re.IGNORECASE
)

_BULLETS = "•●○▪■◦*"
_LABEL_ABOVE = re.compile(rf"(?:\A|\n)\s*(?:\(?\w{{1,5}}[.)]|[{_BULLETS}–-])\s*\Z")
_ANY_SHARE_OF = re.compile(r"\d\s*(?:%|per\s?cent)\s+of\b", re.IGNORECASE)


def whole_share_divisor(text: str) -> int | None:
    """What the sentence divides 100 percent of its one amount by: 1 or 12.

    ``None`` leaves the sentence unread.
    """

    from . import source_completeness as sc

    text = sc._strip_source_clause_marker(text.strip().lstrip(f"{_BULLETS} "))
    share = _SHARE_OF.search(text)
    if share is None or not _prints_only_100_percent(text):
        return None
    before = text[: share.start()]
    for start, end in sc._formula_applicability_preface_spans(text):
        # "Effective October 1, 2025," says when, not how much.
        if end <= len(before):
            before = before[:start] + " " * (end - start) + before[end:]
    after = _POINTER.sub("", text[share.end() :])
    amount = _BY_TWELVE.sub("", after)
    if (
        not _IS.search(before)
        or _CONDITION.search(before)
        or not _ONE_AMOUNT.match(amount)
        or _SECOND_AMOUNT.search(amount)
    ):
        return None
    rest = f"{before} # {amount}"
    if (
        re.search(r"[\d½¼¾⅓⅔]", rest)
        or _IN_DOUBT.search(rest)
        or re.search(
            rf"\b(?:{sc._ENGLISH_NUMBER_WORD}|{sc._ENGLISH_ORDINAL_WORD})\b",
            rest,
            re.IGNORECASE,
        )
        or _states_a_step(rest)
    ):
        return None
    return 1 if amount == after else 12


def whole_share_formula(
    leaf: str,
    branch: SourceStructureBranch,
    *,
    environment: Mapping[str, Any],
    declarations: Mapping[str, dict[str, Any]],
    case: Mapping[str, Any],
    citation: str,
    source_text: str,
) -> str | None:
    """The formula with its share, if it computes what the sentence says.

    ``None`` leaves the formula to the check's own reading.
    """

    from . import source_completeness as sc

    if (
        branch.computation_chapeaux
        or sc._captioned_poverty_income_tables(branch.text)
        or _is_introduced_by_a_step(branch, source_text)
    ):
        return None
    expression = sc._parse_formula_expression(leaf)
    if not isinstance(expression, ast.BinOp):
        return None
    amounts, shares, divisors = [], [], []
    for factor, divides in _factors(expression):
        name = factor.id if isinstance(factor, ast.Name) else ""
        value = sc._known_numeric_formula_value(factor, dict(environment))
        if divides:
            divisors.append(value)
        elif value == 1 and _quotes_whole_share(
            declarations.get(name), branch, case=dict(case), citation=citation
        ):
            shares.append(name)
        elif value is None and (
            name
            or isinstance(factor, ast.Subscript)
            and isinstance(factor.value, ast.Name)
        ):
            amounts.append(factor)
        else:
            return None
    if len(amounts) != 1 or len(shares) != 1:
        return None
    if divisors != {1: [], 12: [12]}.get(whole_share_divisor(branch.text)):
        return None
    return ast.unparse(expression)


def _is_introduced_by_a_step(branch: SourceStructureBranch, source_text: str) -> bool:
    """Whether "Each of these is multiplied by ...:" stands over the sentence.

    That can be the line above, or the line over the list that the sentence is in.
    """

    from . import source_completeness as sc

    above = source_text[: branch.start]
    own = branch.text.lstrip()
    in_list = (
        bool(branch.path)
        or own.startswith(tuple(_BULLETS))
        or sc._strip_source_clause_marker(own) != own
        or _LABEL_ABOVE.search(above) is not None
    )
    colon = max(above.rfind(":"), above.rfind("—"))
    if colon < 0 or not (in_list or not above[colon + 1 :].strip()):
        return False
    words = re.split(r";|\n\s*\n|\.(?!\d)", above[:colon])[-1]
    return _states_a_step(_ANY_SHARE_OF.sub(" # ", words))


def _states_a_step(words: str) -> bool:
    from . import source_completeness as sc

    return bool(
        _MULTIPLE.search(words)
        or sc._UNREAD_OPERATION.search(words)
        or any(sign.search(words) for sign in sc._MARKED_CLAUSE_OPERATIONS.values())
        or sc._formula_operation_kinds(words)
        or sc._ROUNDING_LANGUAGE.search(words)
    )


def _quotes_whole_share(
    declaration: Mapping[str, Any] | None,
    branch: SourceStructureBranch,
    *,
    case: dict[str, Any],
    citation: str,
) -> bool:
    """Whether a parameter is a rate that quotes the percentage of this sentence."""

    from . import source_completeness as sc

    if (
        declaration is None
        or declaration.get("kind") != "parameter"
        or str(declaration.get("dtype")).lower() != "rate"
    ):
        return False
    selected = sc._selected_rule_formula_version_index(dict(declaration), case)
    return selected is not None and any(
        sc._formula_proof_version_index(path) == selected
        and source.strip("/").casefold() == citation.strip("/").casefold()
        and sc._formula_source_excerpt_matches(branch, excerpt)
        and _prints_only_100_percent(excerpt)
        for path, source, excerpt in sc._rule_source_excerpt_atoms(dict(declaration))
    )


def _prints_only_100_percent(text: str) -> bool:
    return bool(_HUNDRED_PERCENT.search(text)) and len(_PERCENT_MARK.findall(text)) == 1
