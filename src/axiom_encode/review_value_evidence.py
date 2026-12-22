"""Checkable evidence for a refusal of the generalist reviewer (report only).

The generalist reviewer states its blocking issues as free text. An issue
that says "the module gives a wrong value here" can be checked: the module
runs. This module asks the reviewer, after a readable refusal, to restate each
blocking issue as a claim about one output, and runs the claim through the
companion-test executor.

**Nothing here changes a verdict.** The review call, its prompt and its reader
are untouched: the evidence comes from a second call, made only after the
verdict exists, and it goes into a separate report. A failure of any kind ends
in that report. The report is in memory only; the run log keeps the result and
the reason of each claim, without any text of the claim or the source. No
persisted or signed eval row holds it. :data:`COLLECT_REVIEW_VALUE_EVIDENCE` is ``False``: with it, no
second call is made at all.

A claim is a contrastive pair. Both cases share one set of assignments and
differ only in one input, the one that carries the condition the issue is
about. For each case the reviewer says what the module gives (X) and what the
source requires (Y). The executor says what the module does give:

``confirmed``
    The module gives X in both cases, and X differs from Y in at least one.
    This proves what the module does. It does not prove that Y is right.
``refuted``
    The output is the one rule that the text of the issue names, and the text
    names no input other than the one that differs. The module
    gives Y in both cases, the two Y differ from each other, and X differs from
    Y in at least one. This proves that the claim, as the second call restated
    it, describes the module wrongly at these two points. It proves nothing
    about other points, and it cannot show that the restatement is faithful:
    a wrong X, Y or fixed input in it looks the same, and so does a rule or an
    input that the issue describes in other words than its name. An issue that the second
    call marks as making a further claim is never ``refuted``, and neither is a claim about a rule seen through another
    output: a later step can hide a wrong value, or never read it.
``unverifiable``
    Everything else, with the reason. Doubt always ends here.

The bounds on ``refuted`` are structural. A module that gives the same value in
both cases cannot be ``refuted``: agreement at one value does not show that the
condition is read. Every input that the output can read in the period must be
assigned by the claim, so no result rests on a default, and a fact that the
module does not know ends the claim: the required value was stated for a person
the module cannot describe. A program whose expressions are not all in the
strict-read subset, whose output reads a relation, or whose output is a date is
not judged. A claim about an input that only an imported module declares does
not run, because the companion runner refuses that input by this module's name.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import yaml

from .candidate_review_record import SEVERITY_BLOCKING, parse_issue_text
from .generalist_review_chunks import MAX_PROMPT_BYTES
from .harness.strict_compiled_inputs import compiled_program_has_strict_input_reads

if TYPE_CHECKING:
    from .harness.validator_pipeline import ValidationResult, ValidatorPipeline

# The one switch. ``False``: the eval path makes no evidence call and records
# nothing. ``True`` adds one reviewer call after each readable refusal and a
# record beside the verdict; the verdict itself does not read the record.
COLLECT_REVIEW_VALUE_EVIDENCE: Final = False

SCHEMA: Final = "axiom-encode/review-value-evidence/v1"
MODE_REPORT: Final = "report"
# The report on an in-process metrics object. It is not a metrics field.
METRICS_ATTR: Final = "_axiom_review_value_evidence"

STATUS_COLLECTED: Final = "collected"
STATUS_NOT_COLLECTED: Final = "not_collected"

CONFIRMED: Final = "confirmed"
REFUTED: Final = "refuted"
UNVERIFIABLE: Final = "unverifiable"

_SCORE_ISSUE_PREFIX: Final = "reviewer_score_below_pass_threshold: "
_MIN_QUOTE_WORDS: Final = 4
_INPUT_MARK: Final = "#input."
_JUDGMENT_VALUES: Final = frozenset({"holds", "not_holds"})

_CLAIM_KEYS: Final = frozenset(
    {
        "issue",
        "kind",
        "other_claims",
        "source_quote",
        "rule",
        "output",
        "period",
        "inputs",
        "condition_input",
        "cases",
    }
)
_CASE_KEYS: Final = frozenset({"condition_value", "module_gives", "source_requires"})

REVIEW_VALUE_EVIDENCE_PROMPT: Final = """You reviewed the RuleSpec encoding below and refused it. The refusal stands: nothing you write here changes it. Restate each of your blocking issues as a claim that a program can check by running the module.

Write one entry for each numbered blocking issue, and state the claim that the issue makes. Do not correct an issue or drop it because you now doubt it: the program finds out whether it holds.

Use `kind` "value" when the issue, if it is right, means that some household or person gets a wrong value from an output of this module. A condition that is missing, added, reversed or merged, a wrong amount, bound or order of steps, and a rule that is constant although the source states a condition are all "value" issues. Use `kind` "other" only when no output of this module would have a wrong value: a missing output, a name, a citation, a summary, or a doubt about what an input means.

For a "value" entry give a pair of cases. Both cases use the same `period` and the same `inputs`. They differ only in the value of `condition_input`, the one input that carries the condition the issue is about.

- `issue`: the number of the blocking issue.
- `other_claims`: true when the issue also says anything that this pair does not test.
- `source_quote`: the words of the source that state the required result, copied exactly.
- `rule`: the name of the rule in this module that the issue calls wrong.
- `output`: the derived rule whose value shows it. Use the same name as `rule` when `rule` is a derived rule. Use a derived rule that reads it only when `rule` is a parameter.
- `period`: "YYYY-MM" for a monthly output, "YYYY-MM-DD" for a daily output, or {"period_kind": "tax_year", "start": "YYYY-MM-DD", "end": "YYYY-MM-DD"} for a yearly output.
- `inputs`: every other input that the output can read, by its name in the module, with a value. Include the inputs that only one branch of a condition reads. Name no input that the module does not have.
- `condition_input`: the name of the input that differs, or null when the module has no input for the condition.
- `cases`: exactly two entries. `condition_value` is the value of `condition_input`. `module_gives` is the value the module gives when the issue describes the module correctly. `source_requires` is the value the source requires when the issue reads the source correctly. A judgment is "holds" or "not_holds".

In at least one case the two values must differ: that is the defect. Choose the two condition values so that the source requires a different result in each case, when the source allows it.

Your whole reply must be exactly one JSON object of this form, with no text before or after it and no other key. One ```json code fence around the object is allowed.

{
  "claims": [
    {
      "issue": 1,
      "kind": "value",
      "other_claims": false,
      "source_quote": "<exact words of the source>",
      "rule": "<rule name>",
      "output": "<derived rule name>",
      "period": "2026-10",
      "inputs": {"<input name>": 100},
      "condition_input": "<input name>",
      "cases": [
        {"condition_value": true, "module_gives": 0, "source_requires": 50},
        {"condition_value": false, "module_gives": 0, "source_requires": 0}
      ]
    },
    {"issue": 2, "kind": "other"}
  ]
}
"""


class _Unverifiable(Exception):
    """One claim that cannot be judged, with a short stable reason."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class _Reads:
    """What one output can read in one period, through every live version."""

    rules: frozenset[str]
    inputs: frozenset[str]


def blocking_issue_texts(issues: Sequence[object]) -> list[str]:
    """The reviewer's own blocking issues, without the marks of the pipeline."""

    texts: list[str] = []
    for issue in issues:
        if not isinstance(issue, str):
            continue
        _call, severity, text = parse_issue_text(issue)
        if severity == SEVERITY_BLOCKING and not text.startswith(_SCORE_ISSUE_PREFIX):
            texts.append(text)
    return texts


def build_evidence_prompt(
    *,
    rulespec_content: str,
    test_content: str | None,
    source_text: str,
    blocking_issues: Sequence[str],
) -> str:
    """The prompt of the evidence call. It shows every text whole."""

    # One line for each issue: a list inside an issue must not add a number.
    numbered = "\n".join(
        f"{number}. {' '.join(issue.split())}"
        for number, issue in enumerate(blocking_issues, 1)
    )
    test_section = (
        ""
        if test_content is None
        else f"\n## Companion Test File\n\n{test_content.rstrip()}\n"
    )
    return (
        f"{REVIEW_VALUE_EVIDENCE_PROMPT}\n---\n\n"
        f"## Your blocking issues\n\n{numbered}\n\n"
        f"## Source\n\n{source_text.strip()}\n\n"
        f"## Module\n\n{rulespec_content.rstrip()}\n{test_section}"
    )


def _json_type(value: object, kind: type) -> bool:
    return type(value) is kind


def read_claims(output: str, issue_count: int) -> dict[int, dict[str, Any]]:
    """Return the claims by issue number, or raise ``ValueError``.

    The whole reply must be one JSON object with the one key ``claims``. An
    entry that has no usable issue number, or a number that occurs twice,
    makes the reply unreadable: it is not clear which issue it speaks for.
    The fields of an entry are checked per claim, in :func:`verify_claim`.
    """

    from .harness.validator_pipeline import _decode_whole_reviewer_output

    data = _decode_whole_reviewer_output(output)
    if type(data) is not dict or set(data) != {"claims"}:
        raise ValueError("the reply is not one object with the key claims")
    if type(data["claims"]) is not list:
        raise ValueError("claims is not a list")
    claims: dict[int, dict[str, Any]] = {}
    for entry in data["claims"]:
        if type(entry) is not dict:
            raise ValueError("a claim is not an object")
        number = entry.get("issue")
        if type(number) is not int or not 1 <= number <= issue_count:
            raise ValueError("a claim names no blocking issue")
        if number in claims:
            raise ValueError("two claims name the same blocking issue")
        claims[number] = entry
    return claims


def _scalar(value: object) -> bool:
    if type(value) is float:
        return math.isfinite(value)
    return type(value) in (bool, int, str)


def _check_claim_shape(claim: Mapping[str, Any]) -> None:
    def require(condition: bool, field: str) -> None:
        if not condition:
            raise _Unverifiable("malformed_claim", field)

    require(set(claim) == _CLAIM_KEYS, "keys")
    require(_json_type(claim["other_claims"], bool), "other_claims")
    for field in ("source_quote", "rule", "output"):
        require(_json_type(claim[field], str) and bool(claim[field].strip()), field)
    require(type(claim["period"]) in (str, dict), "period")
    require(_json_type(claim["inputs"], dict), "inputs")
    require(all(_scalar(value) for value in claim["inputs"].values()), "inputs")
    if claim["condition_input"] is None:
        raise _Unverifiable("no_input_for_condition")
    require(_json_type(claim["condition_input"], str), "condition_input")
    cases = claim["cases"]
    require(_json_type(cases, list) and len(cases) == 2, "cases")
    for case in cases:
        require(type(case) is dict and set(case) == _CASE_KEYS, "cases")
        require(all(_scalar(value) for value in case.values()), "cases")


def _quote_offset(source_text: str, quote: str) -> int:
    """The offset of the quote in the source, both with single spaces."""

    source, wanted = " ".join(source_text.split()), " ".join(quote.split())
    if len(wanted.split()) < _MIN_QUOTE_WORDS:
        raise _Unverifiable("quote_too_short")
    offset = source.find(wanted)
    if offset < 0:
        raise _Unverifiable("quote_not_in_source")
    return offset


def _coerce_period(pipeline: ValidatorPipeline, value: object) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            # A daily period: a companion test writes it as a YAML date.
            value = date.fromisoformat(value) if len(value) == 10 else value
        except ValueError as exc:
            raise _Unverifiable("period_invalid", str(exc)) from exc
    try:
        period = pipeline._coerce_rulespec_period(value)
        start, end = (date.fromisoformat(str(period[k])) for k in ("start", "end"))
    except (ValueError, TypeError, KeyError) as exc:
        raise _Unverifiable("period_invalid", str(exc)) from exc
    if end < start:
        raise _Unverifiable("period_invalid", "end before start")
    return period


def _check_period_kind(period: Mapping[str, Any], declared: object) -> None:
    """The claim's period must have the length the output is declared for."""

    start, end = (date.fromisoformat(str(period[key])) for key in ("start", "end"))
    kind = period["period_kind"]
    if declared == "Month":
        following = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
        fits = (
            kind == "month"
            and start.day == 1
            and end + timedelta(days=1) == (following)
        )
    elif declared == "Day":
        fits = kind == "custom" and start == end
    elif declared == "Year":
        next_day = end + timedelta(days=1)
        fits = (
            kind in {"tax_year", "custom"}
            and next_day.year == start.year + 1
            and (next_day.month, next_day.day) == (start.month, start.day)
        )
    else:
        fits = False
    if not fits:
        raise _Unverifiable("period_kind_differs", f"{kind} for {declared}")


def _live_version(
    item: Mapping[str, Any], period: Mapping[str, Any]
) -> Mapping[str, Any]:
    """The one version of a rule that covers the whole period."""

    start, end = (date.fromisoformat(str(period[key])) for key in ("start", "end"))
    live: list[tuple[date, Mapping[str, Any]]] = []
    for version in item.get("versions") or []:
        effective_from = date.fromisoformat(str(version["effective_from"]))
        if start < effective_from <= end:
            raise _Unverifiable("version_changes_in_period", str(item.get("name")))
        if effective_from <= start:
            live.append((effective_from, version))
    if not live:
        raise _Unverifiable("no_version_in_period", str(item.get("name")))
    newest = max(effective_from for effective_from, _version in live)
    versions = [version for start_day, version in live if start_day == newest]
    effective_to = versions[0].get("effective_to")
    if len(versions) != 1 or (
        effective_to is not None and date.fromisoformat(str(effective_to)) < end
    ):
        raise _Unverifiable("no_version_in_period", str(item.get("name")))
    return versions[0]


def _named(items: object, name: str) -> Mapping[str, Any] | None:
    """The one compiled item of this name; two of them are never told apart."""

    found = [
        item
        for item in (items if isinstance(items, list) else [])
        if isinstance(item, dict) and name in (item.get("name"), item.get("id"))
    ]
    if len(found) > 1:
        raise _Unverifiable("ambiguous_name", name)
    return found[0] if found else None


def _output_reads(
    program: Mapping[str, Any], output: str, period: Mapping[str, Any]
) -> _Reads:
    """Every rule and input that ``output`` can read in ``period``.

    Both branches of a condition count: an input that only the branch not
    taken reads must still be assigned.
    """

    rules: set[str] = set()
    inputs: set[str] = set()
    pending = [output]
    while pending:
        name = pending.pop()
        if name in rules:
            continue
        derived = _named(program.get("derived"), name)
        parameter = _named(program.get("parameters"), name)
        if (derived is None) == (parameter is None):
            raise _Unverifiable("ambiguous_name", name)
        rules.add(name)
        if parameter is not None:
            _live_version(parameter, period)
            continue
        assert derived is not None
        nodes: list[object] = [_live_version(derived, period)["expr"]]
        while nodes:
            node = nodes.pop()
            if isinstance(node, list):
                nodes.extend(node)
            if not isinstance(node, dict):
                continue
            kind = node.get("kind")
            if "relation" in node:
                raise _Unverifiable("output_reads_a_relation", name)
            if kind == "input":
                inputs.add(str(node["name"]))
            elif kind == "derived":
                pending.append(str(node["name"]))
            elif kind == "parameter_lookup":
                pending.append(str(node["parameter"]))
            nodes.extend(node.values())
    return _Reads(frozenset(rules), frozenset(inputs))


def _program_inputs(program: Mapping[str, Any]) -> set[str]:
    """Every input that some rule of the compiled program reads."""

    names: set[str] = set()
    nodes: list[object] = [program.get("derived")]
    while nodes:
        node = nodes.pop()
        if isinstance(node, list):
            nodes.extend(node)
        elif isinstance(node, dict):
            if node.get("kind") == "input":
                names.add(str(node["name"]))
            nodes.extend(node.values())
    return names


def _case_inputs(
    claim: Mapping[str, Any],
    reads: _Reads,
    *,
    known: set[str],
    target: str | None,
) -> tuple[str, dict[str, Any], list[str]]:
    """The condition input, the shared assignments and the ones left out."""

    def bare(name: str) -> str:
        prefix, mark, local = name.rpartition(_INPUT_MARK)
        if mark and prefix != target:
            raise _Unverifiable("unknown_input", name)
        return local

    condition = bare(claim["condition_input"])
    shared: dict[str, Any] = {}
    for name, value in claim["inputs"].items():
        local = bare(name)
        if local in shared or local == condition:
            raise _Unverifiable("input_assigned_twice", local)
        shared[local] = value
    unknown = sorted(({condition} | shared.keys()) - known)
    if unknown:
        raise _Unverifiable("unknown_input", ", ".join(unknown))
    if condition not in reads.inputs:
        raise _Unverifiable("condition_not_read_by_output", condition)
    missing = sorted(reads.inputs - shared.keys() - {condition})
    if missing:
        raise _Unverifiable("input_not_assigned", ", ".join(missing))
    # An input that only another output reads has no effect on this one. It is
    # left out, and named in the record, so a fact of another entity cannot
    # stop the run.
    unread = sorted(shared.keys() - reads.inputs)
    return (
        condition,
        {name: shared[name] for name in reads.inputs - {condition}},
        unread,
    )


class _Runner:
    """Runs one case at a time and compares values as the executor does."""

    def __init__(
        self,
        pipeline: ValidatorPipeline,
        *,
        rules_file: Path,
        compiled_path: Path,
        compiled_payload: dict[str, Any],
    ) -> None:
        self._compare = pipeline._compare_rulespec_output
        self._scalar_value = pipeline._rulespec_expected_scalar_value
        self._seen: list[object] = []
        # A copy: the caller's pipeline keeps its comparison and its hint.
        self._pipeline = copy.copy(pipeline)
        self._pipeline.policyengine_rule_hint = None
        self._pipeline._compare_rulespec_output = self._record  # type: ignore[method-assign]
        self._arguments = {
            "rules_file": rules_file,
            "compiled_path": compiled_path,
            "compiled_payload": compiled_payload,
        }

    def _record(self, *, actual_output: object, **_ignored: object) -> None:
        self._seen.append(actual_output)

    def actual(self, case: dict[str, Any]) -> object:
        """The value the module gives for the one output of ``case``."""

        self._seen = []
        issues = self._pipeline._run_rulespec_test_cases(
            **self._arguments, cases=[case]
        )
        if issues or len(self._seen) != 1:
            raise _Unverifiable("case_did_not_run", "; ".join(map(str, issues))[:300])
        return self._seen[0]

    def gives(self, actual: object, value: object) -> bool:
        return (
            self._compare(
                case_name="claim",
                output_name="output",
                expected_value=value,
                actual_output=actual,
            )
            is None
        )

    def same(self, left: object, right: object, *, judgment: bool) -> bool:
        """Whether the executor cannot tell the two claimed values apart."""

        def as_actual(value: object) -> dict[str, Any]:
            if judgment:
                return {"kind": "judgment", "outcome": value}
            return {"kind": "scalar", "value": self._scalar_value(value)}

        return self.gives(as_actual(left), right) or self.gives(as_actual(right), left)


def _is_value_of(actual: object, value: object) -> bool:
    """Whether a claimed value has the type of the value the module gives.

    Without this, ``true`` claimed for a number would differ from every number
    by its type alone.
    """

    if not isinstance(actual, dict):
        return False
    if actual.get("kind") == "judgment":
        return isinstance(value, str) and value in _JUDGMENT_VALUES
    scalar = actual.get("value")
    kind = scalar.get("kind") if isinstance(scalar, dict) else None
    if kind == "date":
        raise _Unverifiable("output_type_not_supported", "date")
    if kind == "bool":
        return type(value) is bool
    if kind in {"integer", "decimal"}:
        return type(value) in (int, float)
    return type(value) is str


def _displayed(actual: object) -> object:
    if isinstance(actual, dict):
        if actual.get("kind") == "judgment":
            return actual.get("outcome")
        value = actual.get("value")
        return value.get("value") if isinstance(value, dict) else value
    return None


def _local_rule_kinds(rulespec_content: str) -> dict[str, str]:
    payload = yaml.safe_load(rulespec_content)
    rules = payload.get("rules") if isinstance(payload, dict) else None
    return {
        str(rule["name"]): str(rule.get("kind"))
        for rule in (rules if isinstance(rules, list) else [])
        if isinstance(rule, dict) and rule.get("name")
    }


def _names_in(holder: Mapping[str, Any], *lists: str) -> set[str]:
    return {
        str(item["name"])
        for key in lists
        for item in holder.get(key) or ()
        if isinstance(item, dict) and "name" in item
    }


def _names_exactly(text: str, name: str) -> bool:
    """Whether ``text`` surely names this rule.

    A name of one plain word, such as ``result``, is also a word of prose, so
    it counts in backticks only.
    """

    if f"`{name}`" in text:
        return True
    return "_" in name and bool(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text))


def _forms(word: str) -> set[str]:
    """The word and each singular it may have: two words with a common form
    may be the same word."""

    word = word.lower()
    forms = {word}
    if word.endswith("s"):
        forms.add(word[:-1])
    if word.endswith("es"):
        forms.add(word[:-2])
    if word.endswith("ies"):
        forms.add(word[:-3] + "y")
    return forms


def _may_name(text: str, name: str) -> bool:
    """Whether ``text`` may name this rule or input, also as words of prose:
    ``blind_deduction`` as "Blind deductions" or "blind-deduction".

    Words inside one longer identifier are not prose: ``countable_income`` does
    not name ``income``.
    """

    if _names_exactly(text, name):
        return True
    # A possessive "s" may be a word of the name or not: read the text both ways.
    bare = re.sub(r"(?i)(?<=\w)['\u2019]s\b", "", text)
    return _words_name(text, name) or _words_name(bare, name)


def _words_name(text: str, name: str) -> bool:
    words = [
        (_forms(word), token.start() if "_" in token[0] else None)
        for token in re.finditer(r"\w+", text)
        for word in token[0].split("_")
        if word
    ]
    wanted = [_forms(word) for word in re.findall(r"[^\W_]+", name)]
    for start in range(len(words) - len(wanted) + 1):
        found = words[start : start + len(wanted)]
        if all(forms & want for (forms, _), want in zip(found, wanted, strict=True)):
            identifiers = {identifier for _, identifier in found}
            if len(identifiers) != 1 or identifiers == {None}:
                return True
    return False


def _check_issue_fits_claim(
    issue: str,
    rule: str,
    condition: str,
    *,
    rules: Iterable[str],
    inputs: Iterable[str],
) -> None:
    """The reviewer's own words must be about this rule and this input.

    The second call wrote the claim, and it may have moved to a later rule or
    to another input, where the module is right. Each doubt stands in the way
    of a refutation. An identifier that nothing in the module has is a doubt
    too: the issue may say that the module misses it.
    """

    if not _names_exactly(issue, rule):
        raise _Unverifiable("issue_does_not_name_the_rule", rule)
    for other in sorted(set(rules) - {rule}):
        if _may_name(issue, other):
            raise _Unverifiable("issue_names_another_rule", other)
    for other in sorted(set(inputs) - {condition}):
        if _may_name(issue, other):
            raise _Unverifiable("issue_names_another_input", other)
    named = re.findall(r"`([^`]*)`", issue) + re.findall(r"\w*_\w*", issue)
    unknown = sorted(set(named) - {rule, condition})
    if unknown:
        raise _Unverifiable("issue_names_something_else", unknown[0])


def verify_claim(
    claim: Mapping[str, Any],
    *,
    issue: str,
    pipeline: ValidatorPipeline,
    rules_file: Path,
    rulespec_content: str,
    compiled_path: Path,
    compiled_payload: dict[str, Any],
    source_text: str,
) -> dict[str, Any]:
    """Run one claim and return its result, never a verdict on the module."""

    record: dict[str, Any] = {"result": UNVERIFIABLE}
    try:
        if claim.get("kind") == "other" and set(claim) == {"issue", "kind"}:
            raise _Unverifiable("not_a_value_claim")
        if claim.get("kind") != "value":
            raise _Unverifiable("malformed_claim", "kind")
        _check_claim_shape(claim)
        record["source_quote_offset"] = _quote_offset(
            source_text, claim["source_quote"]
        )

        if not compiled_program_has_strict_input_reads(compiled_payload):
            raise _Unverifiable("program_not_strict_read")
        program = compiled_payload["program"]
        kinds = _local_rule_kinds(rulespec_content)
        rule, output = claim["rule"].strip(), claim["output"].strip()
        if rule not in kinds:
            raise _Unverifiable("rule_not_in_module", rule)
        if kinds.get(output) != "derived":
            raise _Unverifiable("output_not_in_module", output)
        item = _named(program["derived"], output)
        if item is None:
            raise _Unverifiable("output_not_in_module", output)
        period = _coerce_period(pipeline, claim["period"])
        _check_period_kind(period, item.get("period"))
        reads = _output_reads(program, output, period)
        if rule not in reads.rules:
            raise _Unverifiable("output_does_not_read_rule", rule)
        output_id = str(item.get("id") or output)
        target = output_id.split("#", 1)[0] if "#" in output_id else None
        known = _program_inputs(program)
        condition, shared, unread = _case_inputs(
            claim, reads, known=known, target=target
        )
        if unread:
            record["inputs_left_out"] = unread

        judgment = item.get("semantics") == "judgment"
        cases = claim["cases"]
        if pipeline._rulespec_scalar_values_equal(
            *(
                pipeline._rulespec_scalar_value(case["condition_value"])
                for case in cases
            )
        ):
            raise _Unverifiable("cases_do_not_differ")
        claimed = [(case["module_gives"], case["source_requires"]) for case in cases]
        if judgment != all(
            isinstance(value, str) and value in _JUDGMENT_VALUES
            for pair in claimed
            for value in pair
        ):
            raise _Unverifiable("value_not_of_output_type")

        def key(name: str) -> str:
            return name if target is None else f"{target}{_INPUT_MARK}{name}"

        runner = _Runner(
            pipeline,
            rules_file=rules_file,
            compiled_path=compiled_path,
            compiled_payload=compiled_payload,
        )
        disputed = [
            not runner.same(module, source, judgment=judgment)
            for module, source in claimed
        ]
        if not any(disputed):
            raise _Unverifiable("claim_names_no_difference")
        actuals = [
            runner.actual(
                {
                    "name": f"claim_{number}",
                    "period": period,
                    "input": {
                        **{key(name): value for name, value in shared.items()},
                        key(condition): case["condition_value"],
                    },
                    "output": {output_id: case["source_requires"]},
                }
            )
            for number, case in enumerate(cases, 1)
        ]
        record["actual"] = [_displayed(actual) for actual in actuals]
        if not all(
            _is_value_of(actual, value)
            for actual, pair in zip(actuals, claimed, strict=True)
            for value in pair
        ):
            raise _Unverifiable("value_not_of_output_type")
        gives_module = [
            runner.gives(actual, module)
            for actual, (module, _source) in zip(actuals, claimed, strict=True)
        ]
        gives_source = [
            runner.gives(actual, source)
            for actual, (_module, source) in zip(actuals, claimed, strict=True)
        ]
        if all(gives_module) and not all(gives_source):
            record["result"] = CONFIRMED
            return record
        if not all(gives_source) or all(gives_module):
            raise _Unverifiable("module_gives_another_value")
        if runner.same(claimed[0][1], claimed[1][1], judgment=judgment):
            raise _Unverifiable("pair_does_not_discriminate")
        if output != rule:
            raise _Unverifiable("rule_is_not_the_output")
        _check_issue_fits_claim(
            issue,
            rule,
            condition,
            rules=kinds.keys() | _names_in(program, "derived", "parameters"),
            inputs=known | _names_in(yaml.safe_load(rulespec_content), "inputs"),
        )
        if claim["other_claims"]:
            raise _Unverifiable("issue_makes_another_claim")
        record["result"] = REFUTED
    except _Unverifiable as reason:
        record["reason"] = reason.reason
        if reason.detail:
            record["detail"] = reason.detail
    except Exception as exc:  # noqa: BLE001 - a report never stops a review
        record["reason"] = "verifier_error"
        record["detail"] = f"{type(exc).__name__}: {exc}"[:300]
    return record


def _not_collected(reason: str, **fields: object) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "mode": MODE_REPORT,
        "status": STATUS_NOT_COLLECTED,
        "reason": reason,
        **fields,
    }


def verify_claims(
    claims: Mapping[int, Mapping[str, Any]],
    blocking: Sequence[str],
    *,
    pipeline: ValidatorPipeline,
    rules_file: Path,
    source_text: str,
) -> list[dict[str, Any]]:
    """Compile the module once and judge the claim of every blocking issue."""

    rulespec_content = rules_file.read_text(encoding="utf-8")
    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="axiom-review-evidence-") as directory:
        compiled_path = Path(directory).resolve() / "compiled.json"
        _process, payload = pipeline._compile_rulespec_to_artifact(
            rules_file, compiled_path
        )
        for number, issue in enumerate(blocking, 1):
            claim = claims.get(number)
            if claim is None:
                record: dict[str, Any] = {
                    "result": UNVERIFIABLE,
                    "reason": "no_claim_for_issue",
                }
            elif payload is None:
                record = {"result": UNVERIFIABLE, "reason": "module_does_not_compile"}
            else:
                record = verify_claim(
                    claim,
                    issue=issue,
                    pipeline=pipeline,
                    rules_file=rules_file,
                    rulespec_content=rulespec_content,
                    compiled_path=compiled_path,
                    compiled_payload=payload,
                    source_text=source_text,
                )
            records.append(
                {
                    "issue": number,
                    "issue_sha256": hashlib.sha256(issue.encode("utf-8")).hexdigest(),
                    **record,
                    "claim": None if claim is None else dict(claim),
                }
            )
    return records


def collect_review_value_evidence(
    pipeline: ValidatorPipeline,
    rules_file: Path,
    review: ValidationResult,
    *,
    source_text: str,
) -> dict[str, Any] | None:
    """Ask for the claims behind a refusal and check them.

    ``None`` when there is no readable refusal to explain. ``review`` is read
    only: its verdict, score and issues are those of the review call.
    """

    try:
        if review.passed or review.score is None:
            return None
        blocking = blocking_issue_texts(review.issues)
        if not blocking:
            return None
        report = _collect(pipeline, rules_file, blocking, source_text=source_text)
        # A reply can hold what no JSON file can: infinity, or half a character.
        json.dumps(report, allow_nan=False, ensure_ascii=False).encode("utf-8")
        return report
    except Exception as exc:  # noqa: BLE001 - a report never stops a review
        return _not_collected("collector_error", detail=type(exc).__name__)


def run_log_attrs(report: object) -> dict[str, Any]:
    """The results of a report for the run log: no claim and no source text."""

    if not isinstance(report, Mapping):
        return {}
    kept = {
        name: report[name]
        for name in ("status", "reason", "prompt_sha256", "counts")
        if name in report
    }
    claims = [
        {
            name: record[name]
            for name in ("issue", "issue_sha256", "result", "reason")
            if name in record
        }
        for record in report.get("claims", ())
    ]
    return {"value_evidence": {"mode": MODE_REPORT, **kept, "claims": claims}}


def _collect(
    pipeline: ValidatorPipeline,
    rules_file: Path,
    blocking: list[str],
    *,
    source_text: str,
) -> dict[str, Any]:
    from .constants import REVIEWER_CLI_MODEL
    from .harness import validator_pipeline

    test_file = pipeline._rulespec_test_path(rules_file)
    prompt = build_evidence_prompt(
        rulespec_content=rules_file.read_text(encoding="utf-8"),
        test_content=(
            test_file.read_text(encoding="utf-8") if test_file.exists() else None
        ),
        source_text=source_text,
        blocking_issues=blocking,
    )
    raw = prompt.encode("utf-8")
    if len(raw) > MAX_PROMPT_BYTES:
        return _not_collected("prompt_too_large", blocking_issue_count=len(blocking))
    call = {
        "prompt_sha256": hashlib.sha256(raw).hexdigest(),
        "blocking_issue_count": len(blocking),
    }
    output, returncode = validator_pipeline.run_claude_code(
        prompt,
        model=REVIEWER_CLI_MODEL,
        timeout=int(os.getenv("AXIOM_ENCODE_REVIEWER_TIMEOUT_SECONDS", "300")),
        cwd=pipeline.policy_repo_path,
    )
    if returncode != 0:
        return _not_collected("reviewer_call_failed", returncode=returncode, **call)
    try:
        claims = read_claims(output, len(blocking))
    except ValueError as exc:
        return _not_collected("reply_not_readable", detail=str(exc)[:300], **call)
    records = verify_claims(
        claims,
        blocking,
        pipeline=pipeline,
        rules_file=rules_file,
        source_text=source_text,
    )
    counts = Counter(record["result"] for record in records)
    return {
        "schema": SCHEMA,
        "mode": MODE_REPORT,
        "status": STATUS_COLLECTED,
        **call,
        "counts": {
            result: counts[result] for result in (CONFIRMED, REFUTED, UNVERIFIABLE)
        },
        "claims": records,
    }
