"""Whether a module of pointers alone covers its whole page (#3182).

A module whose ``rules`` only point to other rules states no rule of its own, so
it does not land (:mod:`axiom_encode.harness.non_computational`). There is one
exception: a page or letter that only repeats amounts of signed rules. Its module
lands when it is the module of the whole page or letter, every amount that the page
prints is quoted in a ``restates`` record and confirmed
(:mod:`axiom_encode.harness.restated_amounts`) or is the former one of a confirmed
change (:mod:`axiom_encode.harness.amount_changes`), and the page has no rule in words.

:func:`restated_page_gap` reads the page in the corpus release and the rules in the
checkout, and says what is missing. It counts every dollar sign of the page and every
number that numeric recall asks a module for. A page with a word of duty, permission,
condition, exclusion or multiple is refused, also where the word is harmless: its
module needs a rule or none.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Mapping
from itertools import islice
from pathlib import Path

import yaml

from axiom_encode.corpus_resolver import (
    LocalCorpusRelease,
    ResolvedCorpusSource,
    _repository_root_for_provisions,
    iter_active_local_corpus_rows,
    resolve_local_corpus_source,
)

from .amount_changes import former_amount_spans
from .restated_amounts import (
    _AMOUNT,
    DOLLAR_SIGN,
    NEEDS_A_RULE,
    quoted_amounts_gap,
    read_restated_amounts,
)
from .restated_rules import as_day
from .source_completeness import complete_source_numeric_recall_occurrences
from .validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_typed_numeric_inventory_occurrences_from_text,
    signed_rule_in_checkout,
)

_SHOWN = 5
# Words that state a duty, a permission, a condition, an exclusion or a multiple.
# "May 1" is a month and "No. 3" a number.
_RULE_WORD = re.compile(
    r"\b(?:must|shall|should|may(?!\s+\d)|can(?:not)?|requir\w+|entitle\w*"
    r"|(?:in)?eligible|qualif\w+|if|unless|except|exclud\w+|exempt\w*|without|until"
    r"|only|not?(?!\.\s*\d)|never|nor|neither|twice|doubl\w+|tripl\w+|half|halves"
    r"|quarter|prorat\w+|reduc\w+|multipl\w+|round\w*)\b|n['\u2019]t\b",
    re.IGNORECASE,
)


def _stored_kind(source: ResolvedCorpusSource, release: LocalCorpusRelease) -> object:
    """The ``kind`` of the row that ``source`` was read from: section, page, block."""

    root = _repository_root_for_provisions(release.provisions_root)
    with open(root / source.row.provision_file, encoding="utf-8") as rows:
        line = next(islice(rows, source.row.line_number - 1, None), "{}")
    return json.loads(line).get("kind")


def _larger_unit(
    source: ResolvedCorpusSource, release: LocalCorpusRelease
) -> str | None:
    """The stored page, section or letter that ``source`` is only a part of.

    Of a law only the row of a section is a whole unit. Any other text is a part
    when a row above it has a text of its own, or was read from the same document.
    """

    citation = source.requested
    if source.citation_path != citation:
        return source.citation_path
    parts = citation.split("/")
    if parts[1] in {"statute", "regulation"}:
        whole = _stored_kind(source, release) == "section"
        return None if whole else "/".join(parts[:-1])
    rows = {
        record.row.citation_path: record
        for record in iter_active_local_corpus_rows(
            release,
            jurisdiction=parts[0],
            document_class=parts[1],
            include_bodyless=True,
        )
    }
    for length in range(len(parts) - 1, 2, -1):
        above = rows.get("/".join(parts[:length]))
        if above is not None and (
            above.body.strip() or above.row.source_path == source.row.source_path
        ):
            return above.row.citation_path
    return None


def restated_page_gap(
    rulespec: str | bytes,
    *,
    citation: str,
    policy_repo_path: Path,
    release: LocalCorpusRelease,
) -> str | None:
    """What a module of pointers lacks of its page, or ``None`` if it has it all."""

    content = rulespec.decode("utf-8") if isinstance(rulespec, bytes) else rulespec
    payload = yaml.safe_load(content)
    module = payload.get("module")
    module = module if isinstance(module, Mapping) else {}
    verification = module.get("source_verification")
    if not (
        isinstance(verification, Mapping)
        and verification.get("corpus_citation_path") == citation
    ):
        return f"its module does not name the text `{citation}`"
    if module.get("deferred_outputs"):
        return "it defers a part of the page"
    if (gap := quoted_amounts_gap(content)) is not None:
        return gap
    source = resolve_local_corpus_source(citation, release)
    if (larger := _larger_unit(source, release)) is not None:
        return f"its text is only a part of `{larger}`"
    text = source.body.strip()
    restated = read_restated_amounts(
        payload,
        text,
        corpus_citation_path=citation,
        read_rule=functools.partial(
            signed_rule_in_checkout, policy_repo_path=policy_repo_path
        ),
        corpus_date=as_day(source.row.expression_date),
    )
    if restated.issues:
        return restated.issues[0].partition("] ")[2].removesuffix(f". {NEEDS_A_RULE}")
    owned = (*restated.spans, *former_amount_spans(text, restated.spans))
    left: dict[str, float | None] = {}
    for match in DOLLAR_SIGN.finditer(text):
        if not any(start <= match.start() < end for start, end in owned):
            amount = _AMOUNT.match(text, match.start())
            left[amount[0] if amount else match[0]] = (
                float(amount[1].replace(",", "")) if amount else None
            )
    numbers = functools.partial(
        extract_typed_numeric_inventory_occurrences_from_text,
        profile=_numeric_profile_for_citation_path(citation),
    )
    for occurrence in complete_source_numeric_recall_occurrences(
        text,
        corpus_citation_path=citation,
        extract_numeric_occurrences=numbers,
        exempt_source_spans=owned,
        rulespec_content=content,
    ):
        value = float(occurrence.value)
        if value not in left.values():
            printed = text[occurrence.start : occurrence.end]
            read = [float(item.value) for item in numbers(printed)]
            left[printed if read == [value] else f"{value:g}"] = value
    if left:
        shown = list(left)
        more = f" and {len(shown) - _SHOWN} more" if len(shown) > _SHOWN else ""
        return f"the page also prints {', '.join(shown[:_SHOWN])}{more}"
    if (word := _RULE_WORD.search(text)) is not None:
        return (
            f'the page has a rule of its own, or a word that can state one: "{word[0]}"'
        )
    return None
