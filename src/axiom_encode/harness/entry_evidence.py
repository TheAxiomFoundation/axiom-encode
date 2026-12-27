"""How the checks of reviewed entries read a rule's quotes and its formula.

A check that takes a demand away reads both in the strictest way: every quote that proof
validation reads, a quote at one place only, and a formula that nothing can read otherwise.
"""

import re

# Words that the formula language reads as something else than a name.
_RESERVED = {"amend", "elif", "entity", "false", "from", "match", "to", "true"}


def quotes(rule):
    """``(atom path, citation path, text)`` for each quote in a rule's proof."""
    from .proof_validator import proof_source_evidence_texts, rule_proof_atoms

    return [
        (
            str(atom.get("path") or ""),
            str(source.get("corpus_citation_path") or ""),
            text,
        )
        for atom in rule_proof_atoms(rule)
        for source in [atom.get("source")]
        for _field, text in proof_source_evidence_texts(source)
    ]


def occurrences(text, quote):
    """Each ``(start, end)`` where a quote stands in a text, whatever its spaces."""
    from .reviewed_readings import spaced

    flat, offsets = spaced(text)
    words = " ".join(quote.split())
    return [
        (offsets[found.start()], offsets[found.start() + len(words) - 1] + 1)
        for found in re.finditer(f"(?={re.escape(words)})", flat)
        if words
    ]


def covers(text, quote, start, end, *, once=False):
    """Whether a quote covers a span; with ``once`` only if it stands in the text once."""
    found = occurrences(text, quote)
    return (len(found) == 1 or not once) and any(
        a <= start and end <= b for a, b in found
    )


def holds(quote, words):
    """Whether all these words stand in a quote, also in one of a longer text above."""
    return " ".join(words.split()) in " ".join(quote.split())


def is_plain(formula, more=""):
    """Whether a formula is one line of plain words, brackets and single blanks.

    A word is a whole number or stands in lower-case letters. It can also be a word of the
    formula language, such as `if` or `floor`. ``more`` adds characters.
    """
    return (
        isinstance(formula, str)
        and re.fullmatch(rf"[a-z0-9_() {re.escape(more)}]+", formula) is not None
        and formula == " ".join(formula.split())
        and all(
            re.fullmatch(r"[a-z_][a-z0-9_]*|[0-9]+", word) and word not in _RESERVED
            for word in re.findall(r"\w+", formula)
        )
    )


def sets_something(payload):
    """Whether a rule of the file sets a value elsewhere (a relation of the type `sets`)."""
    relations = [rule.get("source_relation") for rule in payload["rules"]]
    types = [r.get("type") if isinstance(r, dict) else r for r in relations]
    return any(str(kind).split()[:1] == ["sets"] for kind in types)
