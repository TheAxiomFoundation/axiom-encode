"""A second read of a refusal of the generalist reviewer (off; report first).

The generalist reviewer refuses many modules for reasons that the source does
not support. After a readable refusal this module can put its blocking reasons
to three further reads. Two of them judge every reason, each with its own
prompt. The third one tries to prove the reviewer right with a concrete case.
Each read is one call with its own prompt; no read sees what another one said.

The report then says whether the refusal *would* be released. The rule is
strict in one direction only. A refusal would be released when all of these
hold, and in every other case it stays:

- the calls of the review had shown the whole candidate and its source, and the
  reviewer had no evidence beside them that the reads do not see (an oracle
  result, an advisory finding);
- both reads call every reason ``wrong``, or a ``staff_duty``: an act of the
  agency or a worker that the module does not compute, and that changes no
  result of a household whether it is done or not;
- each verdict carries a quote, and code finds every quote word for word in
  the source;
- for a ``staff_duty``, code also finds the sentence of the duty in the module,
  in its summary or in one proof excerpt, so that the duty is kept. The quote
  must be a whole sentence of one paragraph, so that it cannot leave out a
  consequence that the same sentence states;
- the third read finds no case, neither for a reason nor for anything else in
  the module, in which the module gives a wrong value.

Two readings of the source, a doubt, a missing entry, an unreadable reply and a
failed call all leave the refusal as it is.

:data:`REVIEW_SECOND_READ` is the one switch. ``off`` makes no call. ``report``
makes the calls and records the outcome beside the verdict; no verdict, gate or
persisted row reads it. ``release`` also lets the outcome turn the refusal into
a pass of the eval. That step is a decision of the owner, and it is not made.
Even then the review record of an apply keeps the refusal of the reviewer. But
the eval row then says ``pass`` beside the score and the reasons of a refusal,
and every count that reads the row counts a pass; only the run log says that
the pass was released. A mark in the row must come before ``release`` is used.

The reads go to Claude only. A machine on which Claude cannot start collects
nothing: there is no fallback to the CLI that may have written the refusal.
The texts of the replies are in memory only, so nobody can audit an outcome from
the run log alone.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import yaml

from .generalist_review_chunks import MAX_PROMPT_BYTES
from .generalist_review_record import review_saw_every_text
from .review_value_evidence import SCORE_ISSUE_PREFIX, blocking_issue_texts

if TYPE_CHECKING:
    from .harness.validator_pipeline import ValidationResult, ValidatorPipeline

MODE_OFF: Final = "off"
MODE_REPORT: Final = "report"
MODE_RELEASE: Final = "release"

# The one switch. ``release`` lets a report change a verdict: only the owner
# decides that.
REVIEW_SECOND_READ: Final = MODE_OFF

SCHEMA: Final = "axiom-encode/review-second-read/v1"
# The report on an in-process metrics object. It is not a metrics field.
METRICS_ATTR: Final = "_axiom_review_second_read"
MODEL: Final = "opus"
EFFORT: Final = "high"

STATUS_COLLECTED: Final = "collected"
STATUS_NOT_COLLECTED: Final = "not_collected"

READ_REASONS: Final = "read_reasons"
READ_SOURCE: Final = "read_source"
READ_ADVERSARY: Final = "adversary"

WRONG: Final = "wrong"
STAFF_DUTY: Final = "staff_duty"
RIGHT: Final = "right"
TWO_READINGS: Final = "two_readings"
UNCLEAR: Final = "unclear"
CASE: Final = "case"
NONE: Final = "none"

_VERDICTS: Final = frozenset({WRONG, STAFF_DUTY, RIGHT, TWO_READINGS, UNCLEAR})
_RESULTS: Final = frozenset({CASE, TWO_READINGS, NONE})
_MIN_QUOTE_WORDS: Final = 4
_PARAGRAPH_BREAK: Final = re.compile(r"\n[^\S\n]*\n\s*")
# What can stand before a sentence: the start of its paragraph with or without
# a list mark, a bullet, or the end of another sentence. The mark after a
# single letter is an abbreviation, not an end.
_BEFORE_SENTENCE: Final = re.compile(
    r"(?:(?:^|\n)(?:\(?\w{1,4}[.)])?|\u2022|(?<!\b[A-Za-z])[.!?][\"\u201d\u2019')]*) ?\Z"
)
_SENTENCE_END: Final = re.compile(r"(?<!\b[A-Za-z])[.!?][\"\u201d\u2019')]*\Z")
_REASON_KEYS: Final = frozenset(
    {"issue", "verdict", "source_quotes", "duty_quote", "why"}
)

_REPLY_SHAPE: Final = """Your whole reply must be exactly one JSON object of this form, with one entry for each numbered reason, no text before or after it and no other key. One ```json code fence around the object is allowed.

{"reasons": [{"issue": 1, "verdict": "<one of the five>", "source_quotes": ["<exact words of the source>"], "duty_quote": "<exact sentence, or null>", "why": "<one or two sentences>"}]}
"""

READ_REASONS_PROMPT: Final = """A reviewer refused the encoded policy module below for the numbered reasons. Judge each reason on its own merit. The source text is the authority. The module is RuleSpec YAML: inputs, rules with formulas, a summary, proof excerpts and companion tests.

Give each reason one `verdict`:

- "right": the module or its tests are wrong, incomplete or unsupported against the source in the way the reason says, also when the reason is only partly right.
- "staff_duty": the reason says only that an act of the agency or of a worker is not computed, such as to verify, document, notify, refer or send a form, and no amount, eligibility, status or other result of a person or household changes when the act is done or left out. If the source gives the act, or its absence, a consequence for a person or household, the verdict is "right".
- "wrong": the reviewer misread the source or the module, or asks for something that the source does not state.
- "two_readings": the source can fairly be read as the reviewer reads it and also as the module reads it.
- "unclear": you cannot tell, or it depends on a module or a text that is not shown.

When you doubt between "wrong" and another verdict, do not say "wrong". Trace the formula before you judge a reason about it.

- `source_quotes`: one or more passages of the source that decide the verdict, each copied exactly and without an ellipsis, at least four words long. When the reason asks for something that the source does not state, quote the passage it is about.
- `duty_quote`: for "staff_duty" the sentence of the source that states the act, copied exactly; else null.
- `why`: one or two sentences.

"""

READ_SOURCE_PROMPT: Final = """Compare an encoded policy module with its source text, and then answer a list of statements about it.

Work in this order. First read the source and note, for yourself, each condition, exception, amount, date and consequence that it states, and who must act. Next read the formulas of the module and note what each output does with its inputs. Only then read the numbered statements. Each one was given as a ground to reject the module. Decide from your own notes whether it is a sound ground; do not assume that it is, and do not assume that it is not.

`verdict` is one of:

- "right" if any part of the statement describes a real fault: a rule that gives a result which the source does not give, a condition, exception or consequence of the source that is missing, a condition that the source does not have, or a test that expects a wrong result.
- "two_readings" if the wording of the source leaves open whether the statement or the module is correct.
- "staff_duty" if the only thing that is missing is work of the office or its staff, and the source ties no change of a benefit, an eligibility, a status, a deadline for the household or any other result to that work being done, late or left out.
- "wrong" if the source and the module, read exactly, do not support the statement.
- "unclear" if what is shown does not settle it.

"wrong" needs the most certainty of the five. An input is enough for a fact that this source takes as given. When this source itself states how the fact is worked out, and the module only takes the result as an input, a rule of the source is missing and the statement that says so is "right". A fact that no input and no rule carries is missing.

`source_quotes` lists the passages of the source on which you rest the verdict: exact copies of at least four words each, never shortened with an ellipsis, and never empty. `duty_quote` is the exact source sentence with the work of the staff when the verdict is "staff_duty", and null otherwise. `why` is one or two sentences.

"""

ADVERSARY_PROMPT: Final = """A reviewer refused the encoded policy module below for the numbered reasons. Your task is to prove the reviewer right. The source text is the authority. The module is RuleSpec YAML.

For each reason look for the strongest concrete case: a realistic person, household or office, the inputs, the value that an output of the module gives, and the different value that the source requires. Trace the formula yourself. A result that the source states and that no output of the module gives is also such a case, when the module gives a result for that person without it.

- "case": you found such a case, and you can defend it against an expert who knows the source.
- "two_readings": the source allows two readings, and under one of them there is such a case.
- "none": there is no such case.

When this source states how a fact is worked out and the module only takes the result as an input, that is a case: say which rule of the source nobody applies. Otherwise a case that needs an input set falsely, or a combination of inputs that the source makes impossible, is no case. An act of the agency or its staff that the module does not compute is no case, unless the source ties a result of a person or household to it.

Then read every formula of the module against the source once more, and answer the same question in `other` for a fault that no reason names. For `other` only, a period in which the module gives no value because all its rules start later is no case, unless the source text itself states an earlier start.

`case` describes the case in one to four sentences, with the value of the module, the value of the source and the source words that require it. It is null when, and only when, the result is "none".

Your whole reply must be exactly one JSON object of this form, with one entry for each numbered reason, no text before or after it and no other key. One ```json code fence around the object is allowed.

{"reasons": [{"issue": 1, "result": "<one of the three>", "case": "<the case, or null>"}], "other": {"result": "<one of the three>", "case": "<the case, or null>"}}

"""


def _sections(
    *, module: str, test: str | None, source: str, reasons: Sequence[str]
) -> dict[str, str]:
    # One line for each reason: a list inside a reason must not add a number.
    numbered = "\n".join(
        f"{number}. {' '.join(reason.split())}"
        for number, reason in enumerate(reasons, 1)
    )
    return {
        "reasons": f"## Numbered reasons\n\n{numbered}\n",
        "source": f"## Source\n\n{source.strip()}\n",
        "module": f"## Module\n\n{module.rstrip()}\n",
        "test": "" if test is None else f"## Companion tests\n\n{test.rstrip()}\n",
    }


def build_prompts(
    *, module: str, test: str | None, source: str, reasons: Sequence[str]
) -> dict[str, str]:
    """The prompt of each read. Every prompt shows every text whole."""

    part = _sections(module=module, test=test, source=source, reasons=reasons)

    def joined(*names: str) -> str:
        return "\n".join(part[name] for name in names if part[name])

    return {
        READ_REASONS: (
            f"{READ_REASONS_PROMPT}{_REPLY_SHAPE}\n---\n\n"
            f"{joined('reasons', 'source', 'module', 'test')}"
        ),
        READ_SOURCE: (
            f"{READ_SOURCE_PROMPT}{_REPLY_SHAPE}\n---\n\n"
            f"{joined('source', 'module', 'test', 'reasons')}"
        ),
        READ_ADVERSARY: (
            f"{ADVERSARY_PROMPT}---\n\n{joined('source', 'module', 'test', 'reasons')}"
        ),
    }


def _entries(value: object, keys: frozenset[str], count: int) -> list[dict[str, Any]]:
    """The entries in the order of the reasons: one for each, or ``ValueError``."""

    if type(value) is not list:
        raise ValueError("reasons is not a list")
    found: dict[int, dict[str, Any]] = {}
    for entry in value:
        if type(entry) is not dict or set(entry) != keys:
            raise ValueError("an entry does not have the fields of the form")
        number = entry["issue"]
        if type(number) is not int or not 1 <= number <= count or number in found:
            raise ValueError("an entry does not name one reason of the list")
        found[number] = entry
    if len(found) != count:
        raise ValueError("a reason has no entry")
    return [found[number] for number in range(1, count + 1)]


def _reply_object(output: str, keys: set[str]) -> dict[str, Any]:
    from .harness.validator_pipeline import _decode_whole_reviewer_output

    data = _decode_whole_reviewer_output(output)
    if type(data) is not dict or set(data) != keys:
        raise ValueError("the reply is not one object with the keys of the form")
    return data


def read_verdicts(output: str, count: int) -> list[dict[str, Any]]:
    """The verdicts of one read in the order of the reasons, or ``ValueError``."""

    entries = _entries(
        _reply_object(output, {"reasons"})["reasons"], _REASON_KEYS, count
    )
    for entry in entries:
        quotes, duty = entry["source_quotes"], entry["duty_quote"]
        if type(entry["verdict"]) is not str or entry["verdict"] not in _VERDICTS:
            raise ValueError("an entry has no verdict of the list")
        if type(quotes) is not list or any(type(quote) is not str for quote in quotes):
            raise ValueError("source_quotes is not a list of texts")
        if duty is not None and type(duty) is not str:
            raise ValueError("duty_quote is not a text")
    return entries


def _check_result(entry: Mapping[str, Any]) -> None:
    result, case = entry["result"], entry["case"]
    if type(result) is not str or result not in _RESULTS:
        raise ValueError("an entry has no result of the list")
    if (case is None) != (result == NONE) or not isinstance(case, str | None):
        raise ValueError("a case does not fit its result")


def read_adversary(
    output: str, count: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The cases by reason and the one beside them, or ``ValueError``."""

    data = _reply_object(output, {"reasons", "other"})
    entries = _entries(data["reasons"], frozenset({"issue", "result", "case"}), count)
    other = data["other"]
    if type(other) is not dict or set(other) != {"result", "case"}:
        raise ValueError("other does not have the fields of the form")
    for entry in (*entries, other):
        _check_result(entry)
    return entries, other


def _plain(text: str) -> str:
    return " ".join(text.split())


def _spans(text: str, quote: str) -> list[tuple[int, int]]:
    """Where the text has these words, in one piece and as whole words.

    Runs of white space count as one space; nothing else is made equal.
    """

    words = _plain(quote)
    # A dotted leader is not a passage: each word has a letter or a digit.
    if len(re.findall(r"\S*\w\S*", words)) < _MIN_QUOTE_WORDS:
        return []
    return [
        match.span() for match in re.finditer(rf"(?<!\w){re.escape(words)}(?!\w)", text)
    ]


def _states_a_sentence(source: str, quote: str) -> bool:
    """Whether the quote is a whole sentence, or paragraph, of the source.

    Four words of a duty prove nothing about the rest of its sentence, which
    can state a consequence. ``source`` keeps its line breaks here.
    """

    text = "\n".join(_plain(part) for part in _PARAGRAPH_BREAK.split(source))
    for start, end in _spans(text, quote):
        if not _BEFORE_SENTENCE.search(text[:start]):
            continue
        # The quote may leave out the mark that ends its sentence.
        mark = re.match(r"[.!?][\"\u201d\u2019')]*", text[end:])
        end += mark.end() if mark else 0
        rest = text[end:]
        if re.match(r"\s*[a-z]", rest) or text[end - 1] == ":":
            continue
        if rest[:1] in ("", "\n") or _SENTENCE_END.search(text[:end]):
            return True
    return False


def duty_texts(module: str) -> list[str]:
    """The texts in which a module can keep a duty: summary, proof excerpts."""

    data = yaml.safe_load(module)
    if not isinstance(data, Mapping):
        return []
    header = data.get("module")
    texts = [header.get("summary") if isinstance(header, Mapping) else None]
    rules = data.get("rules")
    for rule in rules if isinstance(rules, list) else ():
        node: object = rule
        for key in ("metadata", "proof", "atoms"):
            node = node.get(key) if isinstance(node, Mapping) else None
        for atom in node if isinstance(node, list) else ():
            source = atom.get("source") if isinstance(atom, Mapping) else None
            texts.append(source.get("excerpt") if isinstance(source, Mapping) else None)
    return [_plain(text) for text in texts if isinstance(text, str)]


def _read_stays(
    entry: Mapping[str, Any], *, raw_source: str, kept: Sequence[str]
) -> list[str]:
    """Why this verdict of one read leaves the refusal as it is."""

    verdict = entry["verdict"]
    if verdict not in (WRONG, STAFF_DUTY):
        return [f"read_says_{verdict}"]
    stays: list[str] = []
    source, quotes = _plain(raw_source), entry["source_quotes"]
    if not quotes:
        stays.append("no_quote")
    elif not all(_spans(source, quote) for quote in quotes):
        stays.append("quote_not_in_source")
    if verdict == STAFF_DUTY:
        duty = entry["duty_quote"] or ""
        if not _states_a_sentence(raw_source, duty):
            stays.append("duty_not_in_source")
        elif not any(_spans(text, duty) for text in kept):
            stays.append("duty_not_in_module")
    return stays


def judge(
    reads: Mapping[str, Sequence[Mapping[str, Any]]],
    adversary: tuple[Sequence[Mapping[str, Any]], Mapping[str, Any]],
    *,
    reasons: Sequence[str],
    source: str,
    module: str,
    review_stays: Sequence[str] = (),
) -> dict[str, Any]:
    """Apply the rule of this module to three readable replies.

    ``review_stays`` says why the review itself lets no reading release it.
    """

    kept = duty_texts(module)
    cases, other = adversary
    stays = list(review_stays)
    if other["result"] != NONE:
        stays.append(f"adversary_other_{other['result']}")
    records: list[dict[str, Any]] = []
    for index, reason in enumerate(reasons):
        found: list[str] = []
        for name in (READ_REASONS, READ_SOURCE):
            found += _read_stays(reads[name][index], raw_source=source, kept=kept)
        if cases[index]["result"] != NONE:
            found.append(f"adversary_{cases[index]['result']}")
        records.append(
            {
                "issue": index + 1,
                "issue_sha256": hashlib.sha256(reason.encode("utf-8")).hexdigest(),
                **{
                    name: reads[name][index]["verdict"]
                    for name in (READ_REASONS, READ_SOURCE)
                },
                READ_ADVERSARY: cases[index]["result"],
                "stays": sorted(set(found)),
            }
        )
    return {
        "would_release": bool(records)
        and not stays
        and all(not record["stays"] for record in records),
        "stays": stays,
        "adversary_other": other["result"],
        "reasons": records,
    }


def _review_stays(review: ValidationResult, *, other_evidence: bool) -> list[str]:
    """What about the review itself keeps its refusal, whatever the reads say.

    A chunked review stops at the first call that refuses. What the later calls
    would have shown was never reviewed, so its reasons are not all there are.
    The pipeline writes its score mark only for a call with no blocking reason;
    beside a reason it is text of the reviewer that no read is asked about.
    """

    stays = []
    if not review_saw_every_text(review.details.get("review_evidence")):
        stays.append("review_not_complete")
    if other_evidence:
        stays.append("reviewer_had_other_evidence")
    if any(SCORE_ISSUE_PREFIX in issue for issue in review.issues):
        stays.append("reason_not_read")
    return stays


def _not_collected(reason: str, **fields: object) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "status": STATUS_NOT_COLLECTED,
        "reason": reason,
        "would_release": False,
        **fields,
    }


def _call(prompt: str, *, cwd: Path) -> tuple[str, int]:
    from .harness import validator_pipeline

    return validator_pipeline.run_claude_code(
        prompt,
        model=MODEL,
        timeout=int(os.getenv("AXIOM_ENCODE_REVIEWER_TIMEOUT_SECONDS", "300")),
        cwd=cwd,
        claude_only=True,
        effort=EFFORT,
    )


def _collect(
    reasons: list[str],
    *,
    module: str,
    test: str | None,
    source: str,
    review_stays: Sequence[str],
    cwd: Path,
) -> dict[str, Any]:
    prompts = build_prompts(module=module, test=test, source=source, reasons=reasons)
    call: dict[str, Any] = {
        "blocking_issue_count": len(reasons),
        "prompt_sha256": {
            name: hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            for name, prompt in prompts.items()
        },
    }
    if any(
        len(prompt.encode("utf-8")) > MAX_PROMPT_BYTES for prompt in prompts.values()
    ):
        return _not_collected("prompt_too_large", **call)
    replies: dict[str, Any] = {}

    def stopped(reason: str, read: str, **fields: object) -> dict[str, Any]:
        # The reads before this one are data too.
        verdicts = {
            name: [entry["verdict"] for entry in entries]
            for name, entries in replies.items()
        }
        return _not_collected(reason, read=read, verdicts=verdicts, **fields, **call)

    for name, prompt in prompts.items():
        output, returncode = _call(prompt, cwd=cwd)
        if returncode != 0:
            return stopped("read_failed", name, returncode=returncode)
        try:
            replies[name] = (
                read_adversary(output, len(reasons))
                if name == READ_ADVERSARY
                else read_verdicts(output, len(reasons))
            )
        except ValueError as exc:
            return stopped("reply_not_readable", name, detail=str(exc)[:300])
    adversary = replies.pop(READ_ADVERSARY)
    return {
        "schema": SCHEMA,
        "status": STATUS_COLLECTED,
        **call,
        **judge(
            replies,
            adversary,
            reasons=reasons,
            source=source,
            module=module,
            review_stays=review_stays,
        ),
        "replies": {
            **replies,
            READ_ADVERSARY: {"reasons": adversary[0], "other": adversary[1]},
        },
    }


def collect_review_second_read(
    pipeline: ValidatorPipeline,
    rules_file: Path,
    review: ValidationResult,
    *,
    source_text: str,
    other_evidence: bool,
) -> dict[str, Any] | None:
    """Read a refusal again. ``None`` when there is no readable refusal.

    ``review`` is read only: this function never changes a verdict.
    ``other_evidence`` says that the reviewer also had an oracle result or an
    advisory finding, which the reads do not get.
    """

    try:
        if review.passed or review.score is None:
            return None
        reasons = blocking_issue_texts(review.issues)
        if not reasons:
            return None
        test_file = pipeline._rulespec_test_path(rules_file)
        report = _collect(
            reasons,
            module=rules_file.read_text(encoding="utf-8"),
            test=test_file.read_text(encoding="utf-8") if test_file.exists() else None,
            source=source_text,
            review_stays=_review_stays(review, other_evidence=other_evidence),
            cwd=pipeline.policy_repo_path,
        )
        # A reply can hold what no JSON file can: infinity, or half a character.
        json.dumps(report, allow_nan=False, ensure_ascii=False).encode("utf-8")
        return report
    except Exception as exc:  # noqa: BLE001 - a report never stops a review
        return _not_collected("collector_error", detail=type(exc).__name__)


def releases_refusal(report: object) -> bool:
    """Whether this report turns its refusal into a pass: only in ``release``."""

    return (
        REVIEW_SECOND_READ == MODE_RELEASE
        and isinstance(report, Mapping)
        and report.get("status") == STATUS_COLLECTED
        and report.get("would_release") is True
    )


def run_log_attrs(report: object) -> dict[str, Any]:
    """The outcome for the run log: no text of a reason, a reply or the source."""

    if not isinstance(report, Mapping):
        return {}
    names = (
        "status",
        "reason",
        "read",
        "verdicts",
        "would_release",
        "stays",
        "adversary_other",
        "prompt_sha256",
        "reasons",
    )
    return {
        "second_read": {
            "mode": REVIEW_SECOND_READ,
            "released": releases_refusal(report),
            **{name: report[name] for name in names if name in report},
        }
    }
