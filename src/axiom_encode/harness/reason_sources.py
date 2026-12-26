"""A reason in a rule file rests on the law, not on what a run was given.

The `basis` and `reading` of an interpretation, the `reason` of a deferral,
`module.summary` and a rule's `description` are public parts of a rule file.
A reader has the law and can check them against it. Nobody who reads the file
has the review finding, the note or the context files of the run that wrote it.

The check looks for the phrases of one fixed list and for nothing else. It
doesn't read sentences. A phrase counts only if the source text doesn't print
its words: many manuals speak of "Quality Control review findings".

It reads what a run writes. A text that the replaced file already has word for
word isn't reported, because some repairs may not change it. `validate` doesn't
run this check, so a signed file keeps its result.
"""

import re
from typing import Any, Iterator

import yaml

from ..checks import IssueSubject, ValidationIssue, declare_check

# Each phrase, and the words of it that free it when the source prints them.
_PHRASES: dict[str, str] = {
    "review finding": "review finding",
    "automatic review": "automatic review",
    "the reviewer": "reviewer",
    "per the note": "note",
    "encoder note": "encoder note",
    "encoding note": "encoding note",
    "operator note": "operator note",
    "as instructed": "instructed",
    "encoder instruction": "encoder instruction",
    "encoding instruction": "encoding instruction",
    "the prompt": "prompt",
    "available context": "available context",
    "copied context": "copied context",
    "provided context": "provided context",
    "supplied context": "supplied context",
    "supplied corpus": "supplied corpus",
    "supplied source": "supplied source",
    "supplied text": "supplied text",
    "earlier attempt": "earlier attempt",
    "previous attempt": "previous attempt",
    "prior attempt": "prior attempt",
    "rejected attempt": "rejected attempt",
    "earlier draft": "earlier draft",
    "previous draft": "previous draft",
    "rejected draft": "rejected draft",
    "the validator": "validator",
    "validation feedback": "validation feedback",
    "validation finding": "validation finding",
}
_MAX_NAMED_PLACES = 10

REASON_NOT_FROM_LAW = declare_check(
    "rulespec:reason-not-from-law",
    title="Reason names a source that isn't law",
    requires=(
        "The reading, basis, deferral reason, summary and description that a "
        "run writes name no review finding, note, instruction, earlier attempt, "
        "validator or supplied context, unless the source text prints the words."
    ),
    why="Nobody who reads the rule file can see that source, and it isn't law.",
    fix=(
        "Say what the law's own words say, or name the provision that is "
        "missing, and leave out what this run was given or told."
    ),
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/reason_sources.py:reason_source_issues",
)


def _pattern(words: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(words)}s?(?!\w)", re.IGNORECASE)


_COMPILED = {
    phrase: (_pattern(phrase), _pattern(words)) for phrase, words in _PHRASES.items()
}


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _entries(value: Any) -> Iterator[tuple[int, dict[Any, Any]]]:
    for index, entry in enumerate(value if isinstance(value, list) else []):
        if isinstance(entry, dict):
            yield index, entry


def _reasons(content: str | None) -> dict[str, str]:
    """The text of each field that gives a reason, on one line, by its place."""

    try:
        payload = yaml.safe_load(content or "")
    except (yaml.YAMLError, ValueError, TypeError, RecursionError):
        # The parser check reports a file that doesn't load.
        return {}
    if not isinstance(payload, dict):
        return {}
    module = payload.get("module")
    module = module if isinstance(module, dict) else {}
    found: dict[str, Any] = {"module.summary": module.get("summary")}
    for index, entry in _entries(module.get("interpretations")):
        place = f"module.interpretations[{index}]"
        found[f"{place}.reading"] = entry.get("reading")
        found[f"{place}.basis"] = entry.get("basis")
        for number, alternative in _entries(entry.get("alternatives")):
            found[f"{place}.alternatives[{number}].reading"] = alternative.get(
                "reading"
            )
    for index, entry in _entries(module.get("deferred_outputs")):
        found[f"module.deferred_outputs[{index}].reason"] = entry.get("reason")
    for index, rule in _entries(payload.get("rules")):
        found[f"rules[{index}].description"] = rule.get("description")
    return {
        place: _one_line(text) for place, text in found.items() if isinstance(text, str)
    }


def reason_source_issues(
    content: str, *, source_text: str, replaced: str | None = None
) -> list[ValidationIssue]:
    """One finding that names each place where a listed phrase gives a source."""

    source = _one_line(source_text)
    kept = set(_reasons(replaced).values())
    named: list[tuple[str, str]] = []
    for place, text in _reasons(content).items():
        if text in kept:
            continue
        for phrase, printed in _COMPILED.values():
            match = phrase.search(text)
            if match is not None and printed.search(source) is None:
                named.append((place, match.group()))
    if not named:
        return []
    shown = "; ".join(
        f"`{place}` says `{words}`" for place, words in named[:_MAX_NAMED_PLACES]
    )
    if len(named) > _MAX_NAMED_PLACES:
        shown += f"; and {len(named) - _MAX_NAMED_PLACES} more"
    return [
        ValidationIssue(
            f"[reason-not-from-law] {shown}. A reason rests on the law: say what "
            "the law's own words say, or name the provision that is missing. "
            "Leave out every review finding, note, instruction, earlier attempt, "
            "validator and context file, because a reader of this file has none "
            "of them.",
            check=REASON_NOT_FROM_LAW,
            subject=IssueSubject(field=named[0][0]),
            expected="a reason that rests on the law's own words",
            found="; ".join(words for _, words in named),
        )
    ]
