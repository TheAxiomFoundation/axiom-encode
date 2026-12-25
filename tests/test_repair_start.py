"""A short answer for a rule whose start alone changes (issue #3107).

Only ``encode --generate-from-repair-candidate`` takes it. The runs go through the
whole command with made-up text; a stand-in answers, and no test starts a model.
"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode.harness import evals
from axiom_encode.harness.amendment_start_evidence import amendment_starts
from axiom_encode.harness.engine_read_keys import find_engine_unread_key_issues
from axiom_encode.harness.evals import ValidationRetryCandidate
from axiom_encode.harness.proof_validator import find_rulespec_proof_issues
from axiom_encode.harness.start_date_evidence import (
    StartDateEvidence,
    start_basis_issues,
)
from axiom_encode.yaml_serialization import safe_dump_yaml
from tests.test_generate_from_repair_candidate import (
    CHANGED,
    MODULE_HEAD,
    SOURCE_SHA256,
    TESTS,
    _answer,
    _args,
    _encode,
)

UNIT = "us/statute/26/1/j/2"
FIRST_ACT = "us/statute/public-law/1/1"
SECOND_ACT = "us/statute/public-law/2/1"
UNIT_TEXT = "(a) The first rate is 3 percent.\n(b) The second rate is 5 percent.\n"
FIRST_QUOTE = "Effective April 1, 2025, the first rate is 3 percent."
SECOND_QUOTE = "Effective April 1, 2026, the second rate is 5 percent."
TEXTS = {
    UNIT: UNIT_TEXT,
    FIRST_ACT: f"SECTION 1. {FIRST_QUOTE}",
    SECOND_ACT: f"SECTION 1. {SECOND_QUOTE}",
}


def _rule(name: str, start: str, formula: str, quote: str) -> str:
    return f"""\
- name: {name}
  kind: parameter
  dtype: Rate
  source: 26 USC 1(j)(2)
  metadata:
    note: 'Keep: these "words", and 0.030.'
    proof:
      atoms:
      - path: versions[0].formula
        kind: parameter
        source:
          corpus_citation_path: {UNIT}
          excerpt: {quote}
  versions:
  - effective_from: '{start}'
    formula: '{formula}'
"""


HEAD = f"""\
format: rulespec/v1
module:
  summary: Made-up module.
  source_verification:
    corpus_citation_path: {UNIT}
    source_sha256: {SOURCE_SHA256}
rules:
"""
FIRST = _rule("first_rate", "2024-01-01", "0.03", "The first rate is 3 percent.")
SECOND = _rule("second_rate", "2024-01-01", "0.05", "The second rate is 5 percent.")
MODULE = HEAD + FIRST + SECOND


def _short(
    name: str = "first_rate",
    day: str = "'2025-04-01'",
    path: str = FIRST_ACT,
    quote: str = FIRST_QUOTE,
) -> str:
    return f"""\
- name: {name}
  repair_start: {day}
  repair_start_proof:
    corpus_citation_path: {path}
    excerpt: {quote}
"""


SECOND_SHORT = _short("second_rate", "'2026-04-01'", SECOND_ACT, SECOND_QUOTE)


def _rules(*items: str) -> str:
    return _answer("format: rulespec/v1\nrules:\n" + "".join(items), TESTS)


def _staged_rules(module: str) -> dict[str, dict]:
    return {rule["name"]: rule for rule in yaml.safe_load(module)["rules"]}


def _dumped(rule: dict) -> list[str]:
    return safe_dump_yaml(rule, sort_keys=False, allow_unicode=True).splitlines()


def _proof_check(rulespec_file) -> list[str]:
    """The proof check of a normal run, on the file that the run staged."""

    return [
        str(issue)
        for issue in find_rulespec_proof_issues(
            rulespec_file.read_text(), source_texts=TEXTS
        )
    ]


def _bound_act(path: str, day: str) -> SimpleNamespace:
    return SimpleNamespace(
        citation_path=path,
        body=TEXTS[path],
        metadata={"commencement_date": day},
        required_for_target=True,
        match_tier="citation",
    )


def _start_check(module: str, *acts: SimpleNamespace) -> list[str]:
    evidence = StartDateEvidence(
        source_as_of=date(2026, 12, 1),
        expression_date=date(2026, 12, 1),
        unit_citation_paths=(UNIT,),
        amendment_context=True,
        amendment_starts=amendment_starts(acts, {}, None),
    )
    return [
        str(issue)
        for issue in start_basis_issues(
            yaml.safe_load(module),
            UNIT_TEXT,
            corpus_citation_path=UNIT,
            evidence=evidence,
            raw_content=module,
        )
    ]


def _records(monkeypatch) -> list[list[dict]]:
    """The ``repair_starts`` of the record of each try, as the result holds them."""

    found: list[list[dict]] = []
    run = evals._run_single_eval

    def recorded(*args, **kwargs):
        result = run(*args, **kwargs)
        # What the run writes and reads again.
        saved = evals._pipeline_repairs_from_payload(
            result.to_dict(), artifact_name="the result"
        )
        found.append(
            [move for record in saved for move in record.get("repair_starts", ())]
        )
        return result

    monkeypatch.setattr(evals, "_run_single_eval", recorded)
    return found


# What the encoder writes


@pytest.mark.parametrize("day", ["'2025-04-01'", "2025-04-01"])
def test_a_short_answer_moves_one_start_and_keeps_every_other_word(
    tmp_path, capsys, monkeypatch, day
):
    records = _records(monkeypatch)
    code, _prompts, staged = _encode(
        _args(tmp_path, module=MODULE),
        [_rules(_short(day=day))],
        [_proof_check],
    )
    assert code == 0
    before, after = _staged_rules(MODULE), _staged_rules(staged[0][0])
    # The rule that no answer names is the candidate's, word for word.
    assert _dumped(after["second_rate"]) == _dumped(before["second_rate"])
    old, new = _dumped(before["first_rate"]), _dumped(after["first_rate"])
    atom = [
        "    - path: versions[0].effective_from",
        "      kind: effective_period",
        "      source:",
        f"        corpus_citation_path: {FIRST_ACT}",
        f"        excerpt: {FIRST_QUOTE}",
    ]
    at = new.index(atom[0])
    assert new[at : at + len(atom)] == atom
    del new[at : at + len(atom)]
    changed = [(a, b) for a, b in zip(old, new, strict=True) if a != b]
    assert changed == [
        ("- effective_from: '2024-01-01'", "- effective_from: '2025-04-01'")
    ]
    assert "repair_start:first_rate:2024-01-01->2025-04-01" in capsys.readouterr().out
    assert records == [
        [
            {
                "rule": "first_rate",
                "old": "2024-01-01",
                "new": "2025-04-01",
                "corpus_citation_path": FIRST_ACT,
                "excerpt": FIRST_QUOTE,
            }
        ]
    ]


def test_a_start_without_quotes_and_a_rule_without_a_proof(tmp_path):
    module = MODULE.replace(
        "effective_from: '2024-01-01'", "effective_from: 2024-01-01"
    )
    module = module.replace("  metadata:", "  other:").replace(
        "dtype: Rate", "dtype: Money"
    )
    shared = _short(day="&day 2025-04-01") + _short("second_rate", "*day")
    code, _prompts, staged = _encode(
        _args(tmp_path, module=module), [_rules(shared)], [_proof_check]
    )
    assert code == 0
    assert staged[0][0].count("- effective_from: 2025-04-01\n") == 2
    for rule in _staged_rules(staged[0][0]).values():
        assert [atom["path"] for atom in rule["metadata"]["proof"]["atoms"]] == [
            "versions[0].effective_from"
        ]


def test_only_the_named_rules_of_a_long_module_move(tmp_path, capsys):
    names = [f"rate_{number}" for number in range(26)]
    module = HEAD + "".join(
        _rule(name, "2024-01-01", "0.03", "The first rate is 3 percent.")
        for name in names
    )
    whole = _rule("rate_3", "2025-04-01", "0.05", "The second rate is 5 percent.")
    code, _prompts, staged = _encode(
        _args(tmp_path, module=module),
        [_rules(whole, *map(_short, names[10:]))],
        [_proof_check],
    )
    assert code == 0
    after = _staged_rules(staged[0][0])
    moved = {
        name
        for name, rule in after.items()
        if rule["versions"][0]["effective_from"] == "2025-04-01"
    }
    assert after.keys() == set(names)
    assert moved == {"rate_3", *names[10:]}
    log = capsys.readouterr().out
    assert log.count("->2025-04-01") == 16
    assert "repair_start:rate_3:" not in log


# The checks of main speak as before


def test_the_proof_check_refuses_a_quote_that_the_document_does_not_hold(
    tmp_path, monkeypatch
):
    records = _records(monkeypatch)
    wrong = "Effective April 1, 2025, both rates change."
    code, prompts, staged = _encode(
        _args(tmp_path, module=MODULE),
        [_rules(_short(quote=wrong)), _rules(SECOND_SHORT), _rules(_short())],
        [_proof_check] * 3,
    )
    assert code == 0
    assert "Proof source evidence not found" in prompts[1]
    assert "rule `first_rate`" in prompts[1]
    # A new short answer replaces the quote that the earlier one brought.
    atoms = _staged_rules(staged[2][0])["first_rate"]["metadata"]["proof"]["atoms"]
    assert [atom["source"]["excerpt"] for atom in atoms] == [
        "The first rate is 3 percent.",
        FIRST_QUOTE,
    ]
    # The record of the last try has both moves, each with the candidate's day.
    assert [
        {(move["rule"], move["old"], move["new"], move["excerpt"]) for move in moves}
        for moves in records
    ] == [
        {("first_rate", "2024-01-01", "2025-04-01", wrong)},
        {
            ("first_rate", "2024-01-01", "2025-04-01", wrong),
            ("second_rate", "2024-01-01", "2026-04-01", SECOND_QUOTE),
        },
        {
            ("first_rate", "2024-01-01", "2025-04-01", FIRST_QUOTE),
            ("second_rate", "2024-01-01", "2026-04-01", SECOND_QUOTE),
        },
    ]


def test_a_rule_that_no_answer_names_keeps_its_start_and_its_refusal(tmp_path):
    # Both acts of the issue's unit are bound. Paragraph (b) changed a year later.
    acts = (_bound_act(FIRST_ACT, "2025-04-01"), _bound_act(SECOND_ACT, "2026-04-01"))
    _code, prompts, staged = _encode(
        _args(tmp_path, module=MODULE),
        [_rules(_short()), _rules(SECOND_SHORT)],
        [lambda file: _start_check(file.read_text(), *acts)] * 2,
    )
    second = _staged_rules(staged[0][0])["second_rate"]
    assert second == _staged_rules(MODULE)["second_rate"]
    assert "`2024-01-01` in 1 version(s) (rules `second_rate`)" in prompts[1]
    after = _staged_rules(staged[1][0])
    assert after["first_rate"]["versions"][0]["effective_from"] == "2025-04-01"
    assert after["second_rate"]["versions"][0]["effective_from"] == "2026-04-01"


def test_the_start_check_reads_the_added_proof(tmp_path):
    # The bound act's row states no day: only the quote gives the start a basis.
    act = _bound_act(FIRST_ACT, "")
    module = HEAD + FIRST
    code, _prompts, staged = _encode(
        _args(tmp_path, module=module),
        [_rules(_short())],
        [lambda file: _start_check(file.read_text(), act)],
    )
    assert code == 0
    assert _start_check(module.replace("2024-01-01", "2025-04-01"), act)
    assert _start_check(staged[0][0], act) == []


# Refusals

TWO_VERSIONS = MODULE.replace(
    "    formula: '0.03'\n",
    "    effective_to: '2024-12-31'\n    formula: '0.02'\n"
    "  - effective_from: '2025-01-01'\n    formula: '0.03'\n",
)

NOTE_FOR_METADATA = (
    HEAD
    + FIRST.split("  metadata:")[0]
    + "  metadata: a note\n  versions:"
    + FIRST.split("  versions:")[1]
)


@pytest.mark.parametrize(
    ("answer", "module", "message"),
    [
        (_short(), TWO_VERSIONS, "a rule with exactly one version"),
        (_short(), MODULE.replace("effective_from", "from"), "exactly one version"),
        (_short(), NOTE_FOR_METADATA, "takes no further atom"),
        (_short("third_rate"), MODULE, "names no rule of the repair candidate"),
        (_short() + _short(), MODULE, "duplicate name `first_rate`"),
        (_short() + FIRST, MODULE, "duplicate name `first_rate`"),
        (FIRST + _short(), MODULE, "duplicate name `first_rate`"),
        (_short() + "  dtype: Rate\n", MODULE, "not `dtype`; write the whole rule"),
        (_short() + "  repair_remove: true\n", MODULE, "not `repair_remove`"),
        (_short() + "    quote: x\n", MODULE, "and nothing else"),
        (_short(quote="''"), MODULE, "must hold `corpus_citation_path` and"),
        (_short(quote="' '"), MODULE, "must hold `corpus_citation_path` and"),
        (_short(path="''"), MODULE, "must hold `corpus_citation_path` and"),
        (_short(quote="[a]"), MODULE, "both with text"),
        (_short().split("    excerpt")[0], MODULE, "`excerpt`, both with text"),
        (_short().split("  repair_start_proof")[0], MODULE, "`repair_start_proof`"),
        (_short(day="'2025-02-30'"), MODULE, "in the form YYYY-MM-DD, not `2025-02"),
        (_short(day="2025-02-30"), MODULE, "in the form YYYY-MM-DD, not `2025-02"),
        (_short(day="2025"), MODULE, "in the form YYYY-MM-DD, not `2025`"),
        (_short(day="'20250401'"), MODULE, "in the form YYYY-MM-DD"),
        (_short(day="2025-04-01 10:00:00"), MODULE, "in the form YYYY-MM-DD"),
        (_short(day="April 1, 2025"), MODULE, "in the form YYYY-MM-DD"),
        (_short(day=""), MODULE, "in the form YYYY-MM-DD, not `None`"),
        (
            _short().replace("  repair_start: '2025-04-01'\n", ""),
            MODULE,
            "in the form YYYY-MM-DD, not `None`",
        ),
    ],
)
def test_a_short_answer_that_says_more_or_less_is_refused(
    tmp_path, monkeypatch, answer, module, message
):
    records = _records(monkeypatch)
    _code, prompts, staged = _encode(
        _args(tmp_path, module=module), [_rules(answer), _answer(CHANGED)]
    )
    # The candidate is back, no start moved, and the next try hears why.
    assert staged[0] == (module, TESTS)
    assert records[0] == []
    refusal = " ".join(prompts[1].split("REASONS FOR THE REFUSAL")[1].split())
    assert message in refusal
    assert "`third_rate`" in refusal or "`first_rate`" in refusal


@pytest.mark.parametrize("role", ["rejected", "replacement_baseline"])
def test_no_other_run_takes_a_short_answer(tmp_path, role):
    target = tmp_path / "2.yaml"
    target.write_text("rules:\n" + _short())
    candidate = ValidationRetryCandidate(MODULE, TESTS, context_role=role)
    with pytest.raises(ValueError, match="rule `first_rate`: `repair_start` is read o"):
        evals._recorded_retry_candidate_overlay(
            target, artifact_root=tmp_path, candidate=candidate
        )
    assert target.read_text() == "rules:\n" + _short()


def test_a_run_without_a_candidate_refuses_the_key(tmp_path):
    # No overlay reads such an answer; the check on unknown keys of main does.
    issues = [
        str(issue)
        for issue in find_engine_unread_key_issues(MODULE_HEAD + "rules:\n" + _short())
    ]
    assert any("`first_rate`" in issue and "repair_start" in issue for issue in issues)


# The prompt


def test_every_prompt_of_such_a_run_explains_the_short_form(tmp_path):
    example = """\
  rules:
  - name: first_rate
    repair_start: '2025-04-01'
    repair_start_proof:
      corpus_citation_path: <bound amendment document>
      excerpt: <the words that date this paragraph>
"""
    _code, prompts, _staged = _encode(
        _args(tmp_path, module=MODULE),
        [_rules(_short()), _rules(SECOND_SHORT)],
        [("something is wrong",)],
    )
    assert "REJECTED CANDIDATE RULESPEC" in prompts[1]
    for prompt in prompts:
        text, _, rest = prompt.partition("- When only the start of a rule changes")
        assert rest and "repair_start" not in text.split("=== BEGIN UNTRUSTED")[0]
        explained, found, _ = rest.partition(example)
        assert found and len(explained.strip().splitlines()) <= 6


def test_no_other_prompt_names_the_short_form():
    for role in ("rejected", "replacement_baseline", "passing"):
        prompt = evals._format_validation_retry_candidate(
            ValidationRetryCandidate(MODULE, TESTS, context_role=role),
            target_file_name="2.yaml",
        )
        assert "repair_start" not in prompt
