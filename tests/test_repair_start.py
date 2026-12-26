"""A short answer for a rule whose start alone changes (issue #3107).

Only ``encode --generate-from-repair-candidate`` takes it. The runs go through the
whole command with made-up text; a stand-in answers, and no test starts a model.
"""

from __future__ import annotations

import re
import subprocess
from datetime import date
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode import cli
from axiom_encode.corpus_resolver import resolve_local_corpus_source
from axiom_encode.harness import evals
from axiom_encode.harness.amendment_start_evidence import amendment_starts
from axiom_encode.harness.encodebench_facts import pipeline_repair_columns
from axiom_encode.harness.engine_read_keys import find_engine_unread_key_issues
from axiom_encode.harness.evals import ValidationRetryCandidate
from axiom_encode.harness.proof_validator import find_rulespec_proof_issues
from axiom_encode.harness.repair_answer import rules_share_text
from axiom_encode.harness.start_date_evidence import (
    StartDateEvidence,
    start_basis_issues,
)
from axiom_encode.yaml_anchor_expansion import write_repeats_as_aliases
from axiom_encode.yaml_serialization import safe_dump_yaml
from tests.test_evals import (
    _canonical_rulespec_content_root,
    _write_test_corpus_release,
)
from tests.test_generate_from_repair_candidate import (
    CHANGED,
    MODULE_HEAD,
    SOURCE_SHA256,
    TESTS,
    _answer,
    _args,
    _encode,
    _formulas,
)
from tests.test_pipeline_repair_record import _eval_result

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


def _bound_act(path: str, day: str | None, body: str = "") -> SimpleNamespace:
    return SimpleNamespace(
        citation_path=path,
        body=body or TEXTS[path],
        # A row that knows no commencement has no such field.
        metadata={} if day is None else {"commencement_date": day},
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
    module = re.sub(r"  metadata:\n(    .*\n)+", "", module)
    module = module.replace("dtype: Rate", "dtype: Money")
    assert "metadata" not in module and find_engine_unread_key_issues(module) == []
    shared = _short(day="2025-04-01") + _short("second_rate", "2025-04-01")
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
    # `rate_3` came whole: the log and the record name short answers only.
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
    act = _bound_act(FIRST_ACT, None)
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
        # Without the dash: no step would read the rule, short or whole.
        (_short().replace("- ", "  ", 1), MODULE, "`rules` is one mapping"),
        (FIRST.replace("- ", "  ", 1), MODULE, "`rules` is one mapping"),
        ("  first_rate: {repair_start: 2025-04-01}\n", MODULE, "with a dash"),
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
    assert re.search("`(first|third)_rate`|the answer: `rules`", refusal)


def test_an_empty_mapping_of_rules_loses_nothing(tmp_path):
    answer = _answer(MODULE_HEAD + "rules: {}\n").replace("Made-up", "Another")
    _code, prompts, staged = _encode(_args(tmp_path, module=MODULE), [answer])
    assert len(prompts) == 1 and "Another module." in staged[0][0]
    assert _staged_rules(staged[0][0]) == _staged_rules(MODULE)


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

OFFER = "- When only the start of a rule changes"


def test_every_prompt_of_such_a_run_explains_the_short_form(tmp_path):
    # Whole: an answer without the `format` line isn't staged.
    example = """\
  format: rulespec/v1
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
        text, _, rest = prompt.partition(OFFER)
        assert rest and "repair_start" not in text.split("=== BEGIN UNTRUSTED")[0]
        explained, found, _ = rest.partition(example)
        assert found and len(explained.strip().splitlines()) <= 6


def test_the_short_form_stands_beside_the_note_on_short_companion_tests():
    row = "{income: 1, size: 2}"
    tests = f"- name: two equal rows\n  tables:\n    rows: [{row}, {row}]\n"
    short = write_repeats_as_aliases(tests)
    assert "&id001" in short
    prompt = evals._format_validation_retry_candidate(
        ValidationRetryCandidate(MODULE, tests, prompt_tests=short),
        target_file_name="2.yaml",
        repair_starts=True,
    )
    start, example, tests = (
        prompt.index(OFFER),
        prompt.index("      excerpt: <the words that date this paragraph>\n"),
        prompt.index("- The companion tests below are a short form"),
    )
    assert start < example < tests


def test_no_other_prompt_names_the_short_form():
    for role in ("rejected", "replacement_baseline", "passing"):
        prompt = evals._format_validation_retry_candidate(
            ValidationRetryCandidate(MODULE, TESTS, context_role=role),
            target_file_name="2.yaml",
        )
        assert "repair_start" not in prompt


# A repeated key

JANUARY_QUOTE = "Effective January 1, 2025, the employee contribution is 3 percent."
TWO_STARTS = _short(day="'2025-01-01'", quote=JANUARY_QUOTE).replace(
    "  repair_start_proof:",
    "  repair_start: '2025-07-01'\n  repair_start_proof:",
)


@pytest.mark.parametrize(
    ("answer", "where", "values"),
    [
        (TWO_STARTS, "rule `first_rate`: the key `repair_start`", "01-01|07-01"),
        # An anchor makes a step write the answer again before the overlay.
        (
            TWO_STARTS + _short("second_rate", "&day 2025-04-01") + "- *day\n",
            "rule `first_rate`: the key `repair_start`",
            "01-01|07-01",
        ),
        (
            _short() + "    excerpt: another\n",
            "rule `first_rate`: the key `excerpt`",
            f"{FIRST_QUOTE}|another",
        ),
        (
            _short() + f"    corpus_citation_path: {SECOND_ACT}\n",
            "rule `first_rate`: the key `corpus_citation_path`",
            f"{FIRST_ACT}|{SECOND_ACT}",
        ),
        (
            _short() + "  repair_start_proof: {excerpt: another}\n",
            "rule `first_rate`: the key `repair_start_proof`",
            "corpus_citation_path: us|{excerpt: another}",
        ),
        (
            _short() + "  name: second_rate\n",
            "rules[0]`: the key `name`",
            "first_rate|second_rate",
        ),
        # The values part only after eighty characters.
        (
            _short(quote="A" * 90 + " January 1") + f"    excerpt: {'A' * 90} July 1\n",
            "rule `first_rate`: the key `excerpt`",
            "A January 1`|A July 1`",
        ),
        (
            _short() + "  !!bool tru: 1\n  !!bool tru: 2\n",
            "rule `first_rate`: the key `tru`",
            "`1`|`2`",
        ),
        (
            _short() + "  ? [a]\n  : 1\n  ? [a]\n  : 2\n",
            "rule `first_rate`: the key `[a]`",
            "`1`|`2`",
        ),
        # Two merge keys that bring nothing in are written twice all the same.
        (
            _short(day="!!timestamp '2025-4-1'") + "  <<: {}\n  <<: {}\n",
            "rule `first_rate`: the key `<<`",
            "`{}` and `{}`",
        ),
        # The merge brings the other value in under the very same key.
        (
            _short().replace("repair_start:", "&k repair_start:")
            + "  <<: {*k : '2025-07-01'}\n",
            "rule `first_rate`: the key `repair_start`",
            "2025-04-01|2025-07-01",
        ),
        (
            _short().replace("excerpt:", "&e excerpt:") + "    <<: {*e : other}\n",
            "rule `first_rate`: the key `excerpt`",
            f"{FIRST_QUOTE}|`other`",
        ),
        # A merge key brings the other start in.
        (
            _short() + "  <<: {repair_start: '2025-07-01'}\n",
            "rule `first_rate`: the key `repair_start`",
            "2025-04-01|2025-07-01",
        ),
        (
            FIRST + "    formula: '0.04'\n",
            "rule `first_rate`: the key `formula`",
            "`0.03`|`0.04`",
        ),
        (
            _short() + "rules: []\n",
            "the answer: the key `rules`",
            "- name: first_rate|`[]`",
        ),
        (
            _short() + "module: {summary: One., summary: Two.}\n",
            "the answer: the key `summary`",
            "`One.`|`Two.`",
        ),
    ],
)
def test_a_repeated_key_of_the_answer_is_refused_with_both_values(
    tmp_path, monkeypatch, answer, where, values
):
    records = _records(monkeypatch)
    _code, prompts, staged = _encode(
        _args(tmp_path, module=MODULE), [_rules(answer), _answer(CHANGED)]
    )
    assert staged[0] == (MODULE, TESTS)
    assert records[0] == []
    refusal = " ".join(prompts[1].split("REASONS FOR THE REFUSAL")[1].split())
    assert f"{where} is there twice in one mapping" in refusal
    for value in values.split("|"):
        assert value in refusal


def test_a_key_that_wins_over_a_merged_one_is_no_repeated_key(tmp_path):
    # YAML defines this, and the rule isn't a short answer.
    second = SECOND.replace("- name: second_rate", "- <<: *first\n  name: second_rate")
    answer = FIRST.replace("- name:", "- &first\n  name:") + second
    code, _prompts, staged = _encode(
        _args(tmp_path, module=MODULE), [_rules(answer.replace("0.03", "0.04"))]
    )
    assert code == 0
    assert _staged_rules(staged[0][0])["second_rate"]["versions"][0]["formula"] == (
        "0.05"
    )


@pytest.mark.parametrize(
    ("short", "message"),
    [
        (TWO_STARTS, "`repair_start` is there twice"),
        (_short(day="2025-02-30"), "`repair_start` must be a day"),
    ],
)
def test_a_file_that_the_model_wrote_itself_is_read_the_same_way(
    tmp_path, short, message
):
    target = tmp_path / "out" / "2.yaml"
    target.parent.mkdir()
    answer = "format: rulespec/v1\nrules:\n" + short + "x: &a 1\ny: *a\n"
    assert evals._materialize_eval_artifact(
        "",
        target,
        workspace_root=tmp_path,
        workspace_artifacts={"2.yaml": answer, "2.test.yaml": TESTS},
        repair_base=MODULE,
    )
    assert target.read_text() == answer
    with pytest.raises(ValueError, match=message):
        evals._recorded_retry_candidate_overlay(
            target,
            artifact_root=tmp_path,
            candidate=ValidationRetryCandidate(MODULE, TESTS),
            keep_omitted=True,
        )


@pytest.mark.parametrize(
    "other",
    [
        _rules(_short(day="'2025-07-01'")),
        "=== FILE: statutes/26/1/j/2.yaml ===\nformat: rulespec/v1\nrules:\n" + FIRST,
        f"=== FILE: 2.test.yaml ===\n{TESTS}",
        "=== FILE: 2.yaml ===\n",
    ],
)
def test_an_answer_with_two_sections_for_one_file_is_refused(
    tmp_path, monkeypatch, other
):
    records = _records(monkeypatch)
    _code, prompts, staged = _encode(
        _args(tmp_path, module=MODULE), [_rules(_short()) + other, _answer(CHANGED)]
    )
    assert staged[0] == (MODULE, TESTS)
    assert records[0] == []
    assert "the answer has two sections for the file `2." in prompts[1]


def test_two_sections_are_refused_also_beside_a_file_that_the_model_wrote(tmp_path):
    target = tmp_path / "out" / "2.yaml"
    target.parent.mkdir()
    assert evals._materialize_eval_artifact(
        _rules(_short()) + _rules(_short(day="'2025-07-01'")),
        target,
        workspace_root=tmp_path,
        workspace_artifacts={"2.yaml": "format: rulespec/v1\nrules:\n" + _short()},
        repair_base=MODULE,
    )
    with pytest.raises(ValueError, match="two sections for the file `2.yaml`"):
        evals._recorded_retry_candidate_overlay(
            target,
            artifact_root=tmp_path,
            candidate=ValidationRetryCandidate(MODULE, TESTS),
            keep_omitted=True,
        )


def test_another_run_reads_the_last_of_two_sections_as_before(tmp_path):
    target = tmp_path / "2.yaml"
    answer = _rules(FIRST) + _rules(SECOND)
    assert evals._materialize_eval_artifact(answer, target)
    assert target.read_text() == "format: rulespec/v1\nrules:\n" + SECOND


# A rule that nobody named

JULY = "Effective July 1, 2025, the employer contribution is 3 percent."
EMPLOYEE = _rule("employee_rate", "2025-01-01", "0.03", "is 3 percent.")
EMPLOYER = _rule("employer_rate", "2025-01-01", "0.03", "is 3 percent.")


def test_a_short_answer_moves_no_rule_that_shares_text_with_the_named_one(tmp_path):
    target = tmp_path / "2.yaml"
    # The source pin refuses a module with anchors, and the next try builds on it.
    merged = EMPLOYEE.replace("- name", "- &employee\n  name", 1) + (
        "- <<: *employee\n  name: employer_rate\n"
    )

    def lay(answer: str, candidate: str) -> str:
        target.write_text("format: rulespec/v1\nrules:\n" + answer)
        evals._recorded_retry_candidate_overlay(
            target,
            artifact_root=tmp_path,
            candidate=ValidationRetryCandidate(candidate),
            keep_omitted=True,
        )
        return target.read_text()

    refused = lay(merged, HEAD + EMPLOYEE + EMPLOYER)
    july = _short("employer_rate", "'2025-07-01'", SECOND_ACT, JULY)
    for candidate in (refused, HEAD + merged):
        with pytest.raises(ValueError) as stopped:
            lay(july, candidate)
        message = str(stopped.value)
        assert message.startswith("rule `employer_rate`: the rules of the repair")
        assert message.endswith("write the whole rule")
        # The whole rule moves alone.
        whole = EMPLOYER.replace("2025-01-01", "2025-07-01")
        rules = _staged_rules(lay(whole, candidate))
        assert {
            name: rule["versions"][0]["effective_from"] for name, rule in rules.items()
        } == {"employee_rate": "2025-01-01", "employer_rate": "2025-07-01"}
    # The candidate of two plain rules takes the short answer.
    rules = _staged_rules(lay(july, HEAD + EMPLOYEE + EMPLOYER))
    assert rules["employee_rate"]["versions"][0]["effective_from"] == "2025-01-01"
    assert rules["employer_rate"]["versions"][0]["effective_from"] == "2025-07-01"


@pytest.mark.parametrize(
    ("module", "shared"),
    [
        (MODULE, False),
        (HEAD.replace("Made-up", "&text Made-up") + FIRST, False),
        (HEAD + "- {name: '<<', note: '&a *a'}\n", False),
        ("x: {<<: {a: 1}}\n" + HEAD + FIRST + "y: {<<: {a: 1}}\n", False),
        (HEAD + FIRST.replace("3 percent.", "&q 3 percent.", 1), False),
        (HEAD + FIRST.replace("kind: parameter", "kind: &k parameter", 1), True),
        ("a: &a 1\n" + HEAD + FIRST.replace("Rate", "*a", 1), True),
        (HEAD + FIRST + "  <<: {}\n", True),
        (HEAD + FIRST + "  !!merge x: {}\n", True),
        ("a: &a []\nrules: *a\n", True),
        ("<<: {rules: []}\n" + HEAD + FIRST, True),
        ("? [a]\n: 1\n" + HEAD + FIRST, True),
        ("rules: &all\n" + FIRST, True),
        ("a: [1, {b: 2}]\n'rules':\n" + FIRST + "- &a b\n", True),
    ],
)
def test_which_rules_share_text(module, shared):
    assert rules_share_text(module) is shared


def test_a_move_that_changes_more_than_the_start_and_the_proof_is_refused():
    document = yaml.safe_load(MODULE)
    first, second = document["rules"]
    moved = yaml.safe_load(MOVED)[0]
    assert evals._with_moved_rule(document, "first_rate", moved)["rules"] == [
        moved,
        second,
    ]
    for change in (
        {"dtype": "Money"},
        {"metadata": {"proof": moved["metadata"]["proof"]}},
        {"versions": [{**moved["versions"][0], "formula": 0.03}]},
    ):
        with pytest.raises(ValueError, match="rule `first_rate`: .* write the whole"):
            evals._with_moved_rule(document, "first_rate", {**moved, **change})


def test_the_move_itself_makes_the_comparison():
    # Two rules of one name: the move of the first would replace the other one.
    document = yaml.safe_load(MODULE)
    document["rules"][1]["name"] = "first_rate"
    with pytest.raises(ValueError, match="would change more than the start"):
        evals._whole_repair_start_rules(yaml.safe_load(_short()), document, {})


def test_the_candidate_itself_stays_as_it_is_when_a_rule_moves():
    document = yaml.safe_load(MODULE)
    answer = yaml.safe_load(_short())
    assert evals._whole_repair_start_rules(answer, document, {})
    assert document == yaml.safe_load(MODULE)
    assert answer[0]["versions"][0]["effective_from"] == "2025-04-01"


# The type of an expected value

NOTICE = "Effective April 1, 2026, enter notice code 03 for a missed interview."
CODE = _rule("notice_code", "2024-01-01", '"03"', NOTICE).replace("Rate", "String")
CODE_TESTS = """\
- name: a missed interview
  period: 2026-05
  input: {}
  output:
    us:statutes/26/1/j/2#notice_code: '03'
"""


@pytest.mark.parametrize(
    "answer",
    [
        CODE.replace("2024-01-01", "2026-04-01"),
        _short("notice_code", "'2026-04-01'", SECOND_ACT, NOTICE),
        SECOND_SHORT,  # which leaves the code out
    ],
)
@pytest.mark.parametrize("direct", [False, True])
def test_the_text_of_an_expected_value_stays_text(tmp_path, answer, direct):
    module = HEAD + CODE + SECOND
    answer = "format: rulespec/v1\nrules:\n" + answer
    if direct:  # files that the model wrote itself
        target = tmp_path / "statutes/26/1/j/2.yaml"
        target.parent.mkdir(parents=True)
        assert evals._materialize_eval_artifact(
            "",
            target,
            workspace_root=tmp_path,
            workspace_artifacts={"2.yaml": answer, "2.test.yaml": CODE_TESTS},
            repair_base=module,
        )
        tests = target.with_suffix(".test.yaml").read_text()
    else:
        _code, _prompts, staged = _encode(
            _args(tmp_path, module=module, tests=CODE_TESTS),
            [_answer(answer, CODE_TESTS)],
        )
        tests = staged[0][1]
    [case] = yaml.safe_load(tests)
    assert case["output"] == {"us:statutes/26/1/j/2#notice_code": "03"}


def test_the_answer_decides_the_type_of_a_rule_that_it_writes_whole():
    base = HEAD + CODE + SECOND
    whole = "rules:\n" + CODE.replace("String", "Integer")
    for answer, names in (
        (whole, set()),
        ("rules:\n" + CODE.replace("  dtype: String\n", ""), set()),
        ("rules:\n" + SECOND.replace("Rate", "String"), {"notice_code", "second_rate"}),
        ("rules:\n" + _short("notice_code"), {"notice_code"}),
    ):
        typed = evals._typed_with_repair_base(answer, base)
        assert evals._rulespec_string_rule_names(typed) == names
    assert evals._typed_with_repair_base(whole, None) == whole


# The value of `repair_start`, and no other text

PROSE = "Enter repair_start: 2025-04-01, followed by the contractor number."


@pytest.mark.parametrize("mode", [False, True])
@pytest.mark.parametrize(
    "line", [f"'{PROSE}'", f'"{PROSE}"', "|\n    repair_start: 2025-04-01"]
)
def test_text_that_looks_like_a_start_stays_as_it_is(tmp_path, mode, line):
    module = HEAD + FIRST.replace("  kind:", f"  description: {line}\n  kind:")
    assert (
        evals._normalize_main_eval_content(
            module,
            target_path=tmp_path / "2.yaml",
            single_amount_table_slice=False,
            **({"repair_base": MODULE} if mode else {}),
        )
        == module
    )


@pytest.mark.parametrize("day", ["2025-02-30", "2025-04-01"])
def test_no_other_run_rewrites_a_start(tmp_path, day):
    short = "format: rulespec/v1\nrules:\n" + _short(day=day)
    target = tmp_path / "2.yaml"

    def staged():
        return evals._normalize_main_eval_content(
            short, target_path=target, single_amount_table_slice=False
        )

    if day == "2025-04-01":
        assert staged() == short
    else:
        with pytest.raises(ValueError, match="day is out of range"):
            staged()


@pytest.mark.parametrize(
    "answer",
    [
        _short(day="&day 2025-02-30"),
        _short(day="&day 2025-02-30") + _short("second_rate", "*day"),
        _short(day="2025-02-30 10:00:00"),
        _short(day="!!timestamp '2025-4-1'"),
        _short(day="!!timestamp '2025-04-01 10:00:00'"),
        _short(day="!!timestamp '2025-02-30'"),
        "- {name: first_rate, repair_start: 2025-02-30}\n",
        SECOND_SHORT + _short(day="2025-13-01 # a comment"),
        _short(day="!!timestamp 'April 1, 2025'"),
        _short(day="!!int ''"),
        _short(day="!!bool tru"),
        _short(day="[2025-02-30]"),
        _short(day="{a: 2025-02-30}"),
        _short(day="[2025-04-01]"),
    ],
)
def test_every_day_that_yaml_cannot_build_gets_the_named_message(tmp_path, answer):
    _code, prompts, staged = _encode(
        _args(tmp_path, module=MODULE), [_rules(answer), _answer(CHANGED)]
    )
    assert staged[0] == (MODULE, TESTS)
    refusal = " ".join(prompts[1].split("REASONS FOR THE REFUSAL")[1].split())
    assert "rule `first_rate`: `repair_start` must be a day in the form" in refusal
    assert "YYYY-MM-DD, not `" in refusal


@pytest.mark.parametrize(
    "answer",
    [
        SECOND.replace("'2024-01-01'", "&day 2025-04-01") + _short(day="*day"),
        _short(day="&day 2025-04-01"),
        _short() + SECOND.replace("kind: parameter", "<<: {kind: parameter}"),
        _short() + "x: &x 1\n" + "rules: &r []\n",
    ],
)
def test_a_short_answer_beside_an_anchor_is_refused(tmp_path, monkeypatch, answer):
    # The text that the model sent decides, before any anchor is written out.
    records = _records(monkeypatch)
    _code, prompts, staged = _encode(
        _args(tmp_path, module=MODULE), [_rules(answer), _answer(CHANGED)]
    )
    assert staged[0] == (MODULE, TESTS)
    assert records[0] == []
    refusal = " ".join(prompts[1].split("REASONS FOR THE REFUSAL")[1].split())
    assert "hold an anchor" in refusal or "is there twice" in refusal
    assert "rule `first_rate`: " in refusal or "`rules`" in refusal


SHARING = [
    # Staging writes both out, and the next candidate shows no sharing.
    FIRST.replace("dtype: Rate", "dtype: &type Rate")
    + SECOND.replace("dtype: Rate", "dtype: *type"),
    FIRST + SECOND.replace("  dtype: Rate\n", "  <<: {dtype: Rate}\n"),
]


@pytest.mark.parametrize("answer", SHARING, ids=["anchor", "merge key"])
def test_a_prompt_offers_no_short_answer_that_is_refused_for_certain(tmp_path, answer):
    # The first try corrects both formulas and shares text. The prompt of the next
    # one asks for whole rules, and what it gets stands on the corrected ones.
    def corrected(text):
        return text.replace("'0.03'", "'0.04'").replace("'0.05'", "'0.06'")

    whole = corrected(FIRST).replace("2024-01-01", "2025-04-01")
    (tmp_path / "earlier").mkdir()
    code, prompts, staged = _encode(
        _args(tmp_path / "earlier", module=MODULE),
        [_rules(corrected(answer)), _rules(whole), _rules(SECOND_SHORT)],
        [("something is wrong",)] * 2,
    )
    assert code == 0
    # Once a try shares nothing, the offer is back.
    assert [OFFER in prompt for prompt in prompts] == [True, False, True]
    assert "repair_start" not in prompts[1]
    assert _formulas(staged[2][0]) == {"first_rate": "0.04", "second_rate": "0.06"}
    assert {
        name: rule["versions"][0]["effective_from"]
        for name, rule in _staged_rules(staged[2][0]).items()
    } == {"first_rate": "2025-04-01", "second_rate": "2026-04-01"}
    # The candidate file itself shares text.
    (tmp_path / "file").mkdir()
    _code, prompts, _staged = _encode(
        _args(tmp_path / "file", module=HEAD + answer), [_rules(whole)]
    )
    assert [OFFER in prompt for prompt in prompts] == [False]


def test_the_note_on_shared_rules_is_no_counted_repair():
    step = {
        "phase": "staging",
        "repair": "yaml_anchor_expansion",
        "file": "2.yaml",
        "before_sha256": "a" * 64,
        "after_sha256": "b" * 64,
        "count": 1,
    }
    note = {**step, "repair": "rules_shared_text", "count": 0}
    for entries, names in (
        ([note, step], ["yaml_anchor_expansion"]),
        ([{**note, "phase": "carried"}], []),
    ):
        outcome = cli._initial_encode_outcome(
            _eval_result(pipeline_repairs=entries), apply_requested=False
        )
        assert outcome["pipeline_repair_count"] == len(names)
        assert outcome["pipeline_repairs"] == entries  # the note stays on record
        assert pipeline_repair_columns(outcome) == {
            "pipeline_repair_count": len(names),
            "pipeline_repairs": names,
        }


@pytest.mark.parametrize("answer", SHARING, ids=["anchor", "merge key"])
def test_the_next_try_takes_no_short_answer_for_rules_that_the_model_shared(
    tmp_path, answer
):
    answer = answer.replace("0.05", "0.06")
    whole = FIRST.replace("2024-01-01", "2025-04-01")
    _code, prompts, staged = _encode(
        _args(tmp_path, module=MODULE),
        [_rules(answer), _rules(_short()), _rules(whole)],
        [("something is wrong",)],
    )
    assert not rules_share_text(staged[0][0])  # the written-out copy
    refusal = " ".join(prompts[2].split("REASONS FOR THE REFUSAL")[1].split())
    assert "rule `first_rate`: the rules of the repair candidate were" in refusal
    assert staged[1] == (MODULE, TESTS)
    # An anchor outside the rules, or a whole answer, is no reason.
    outside = "y: &y 1\nz: *y\n" + "".join(("rules:\n", FIRST))
    base = {"repair_base": MODULE, "single_amount_table_slice": False}
    token = evals._PIPELINE_REPAIRS.set([])
    try:
        for text, names in (
            (outside, ["yaml_anchor_expansion"]),
            ("rules:\n" + answer, ["rules_shared_text"]),
        ):
            evals._PIPELINE_REPAIRS.get().clear()
            evals._normalize_main_eval_content(
                "format: rulespec/v1\n" + text, target_path=tmp_path / "2.yaml", **base
            )
            found = [record["repair"] for record in evals._PIPELINE_REPAIRS.get()]
            assert found[: len(names)] == names
        # No other run writes the entry.
        evals._PIPELINE_REPAIRS.get().clear()
        evals._normalize_main_eval_content(
            "format: rulespec/v1\nrules:\n" + answer,
            target_path=tmp_path / "2.yaml",
            single_amount_table_slice=False,
        )
        assert "rules_shared_text" not in {
            record["repair"] for record in evals._PIPELINE_REPAIRS.get()
        }
    finally:
        evals._PIPELINE_REPAIRS.reset(token)


# The record of a move, when a later try writes the rule whole

MOVE = {
    "rule": "first_rate",
    "old": "2024-01-01",
    "new": "2025-04-01",
    "corpus_citation_path": FIRST_ACT,
    "excerpt": FIRST_QUOTE,
}
START_ATOM = f"""\
      - path: versions[0].effective_from
        kind: effective_period
        source:
          corpus_citation_path: {FIRST_ACT}
          excerpt: {FIRST_QUOTE}
"""
MOVED = FIRST.replace("2024-01-01", "2025-04-01").replace(
    "  versions:", START_ATOM + "  versions:"
)


def _tries(tmp_path, monkeypatch, *answers) -> tuple[list[list[dict]], dict]:
    """The record of each try, and the first rule as the last one staged it."""

    records = _records(monkeypatch)
    _code, _prompts, staged = _encode(
        _args(tmp_path, module=MODULE),
        list(answers),
        [("something is wrong",)] * (len(answers) - 1),
    )
    return records, _staged_rules(staged[-1][0])["first_rate"]


def _start_quotes(rule: dict) -> list[str]:
    return [
        atom["source"]["excerpt"]
        for atom in rule["metadata"]["proof"]["atoms"]
        if atom["path"] == "versions[0].effective_from"
    ]


def test_the_record_stays_when_a_later_answer_repeats_the_moved_rule(
    tmp_path, monkeypatch
):
    better = f"SECTION 1. {FIRST_QUOTE}"
    second = SECOND.replace("0.05", "0.06")
    records, rule = _tries(
        tmp_path,
        monkeypatch,
        _rules(_short()),
        _rules(MOVED, second),
        _rules(_short(quote=better)),
    )
    # The later short answer replaces the earlier quote; the old day stays.
    assert records == [[MOVE], [MOVE], [{**MOVE, "excerpt": better}]]
    assert _start_quotes(rule) == [better]


@pytest.mark.parametrize(
    ("whole", "now"),
    [
        (MOVED.replace("2025-04-01", "2025-07-01"), {"start_now": "2025-07-01"}),
        (
            MOVED.replace(FIRST_QUOTE, "Another quote."),
            {"quote_now": f"{FIRST_ACT}: Another quote."},
        ),
        (
            MOVED.replace(FIRST_ACT, SECOND_ACT),
            {"quote_now": f"{SECOND_ACT}: {FIRST_QUOTE}"},
        ),
        (
            FIRST.replace("0.03", "0.04"),
            {"start_now": "2024-01-01", "quote_now": ""},
        ),
        (
            MOVED + "  - effective_from: '2026-01-01'\n    formula: '0.04'\n",
            {"start_now": "2025-04-01, 2026-01-01"},
        ),
    ],
)
def test_the_record_says_what_a_whole_rule_changed(tmp_path, monkeypatch, whole, now):
    records, _rule_now = _tries(
        tmp_path,
        monkeypatch,
        _rules(_short()),
        _rules(whole),
        _rules(SECOND_SHORT),  # the changed rule only stays
        _rules(MOVED),  # and is put back
    )
    assert records[0] == [MOVE]
    assert records[1] == [{**MOVE, **now}]
    second = {"second_rate"}
    assert [move for move in records[2] if move["rule"] not in second] == records[1]
    assert [move for move in records[3] if move["rule"] not in second] == [MOVE]


def test_a_new_quote_replaces_only_the_one_that_a_short_answer_brought(
    tmp_path, monkeypatch
):
    own = MOVED.replace(FIRST_QUOTE, "The words that the whole rule quotes.")
    records, rule = _tries(
        tmp_path, monkeypatch, _rules(_short()), _rules(own), _rules(_short())
    )
    assert records[-1] == [MOVE]
    assert _start_quotes(rule) == [
        "The words that the whole rule quotes.",
        FIRST_QUOTE,
    ]


CURLY = "Effective April 1, 2025, the \u2018first rate\u2019 is 3 percent."
STRAIGHT = CURLY.replace("\u2018", "'").replace("\u2019", "'")


def _correction(tmp_path, texts: dict[str, str], *expected: str):
    """The encoder's own repair of proof excerpts, on a file that a run staged."""

    release = _write_test_corpus_release(
        tmp_path / "corpus",
        [{"citation_path": path, "body": body} for path, body in texts.items()],
    )

    def correct(file):
        issues = [
            str(issue)
            for issue in find_rulespec_proof_issues(
                file.read_text(), source_texts={**TEXTS, **texts}
            )
        ]
        repairs = evals._apply_generated_eval_repairs(
            rulespec_file=file,
            policy_repo_root=tmp_path,
            axiom_rules_path=tmp_path,
            issues=issues,
            local_corpus_release=release,
        )
        assert repairs == [f"proof_excerpt:{item}" for item in expected]
        return ("something is wrong",)

    return correct


def test_the_record_names_the_quote_as_the_encoder_corrected_it(tmp_path, monkeypatch):
    records = _records(monkeypatch)
    correct = _correction(tmp_path, {FIRST_ACT: f"SECTION 1. {CURLY}"}, "first_rate[1]")
    _code, _prompts, staged = _encode(
        _args(tmp_path, module=MODULE),
        [_rules(_short(quote=STRAIGHT)), _rules(SECOND_SHORT), _rules(_short())],
        [correct, ("something is wrong",)],
    )
    for moves in records[:2]:
        first = [move for move in moves if move["rule"] == "first_rate"]
        assert first == [{**MOVE, "excerpt": CURLY}]
    assert _start_quotes(_staged_rules(staged[1][0])["first_rate"]) == [CURLY]
    assert _start_quotes(_staged_rules(staged[2][0])["first_rate"]) == [FIRST_QUOTE]


@pytest.mark.parametrize("own_is_corrected", [False, True])
def test_a_correction_takes_no_older_entry_for_the_one_of_the_program(
    tmp_path, monkeypatch, own_is_corrected
):
    # The candidate's own proof has the same words with a wider space.
    printed = CURLY if own_is_corrected else FIRST_QUOTE
    older = printed.replace("Effective ", "Effective  ", 1)
    module = MODULE.replace(FIRST, MOVED.replace("2025-04-01", "2024-01-01"))
    module = module.replace(FIRST_QUOTE, f"'{older}'")
    second = SECOND_QUOTE.replace("second rate", "\u2018second rate\u2019")
    typed = SECOND_QUOTE.replace("second rate", "'second rate'")
    correct = _correction(
        tmp_path,
        {FIRST_ACT: f"SECTION 1. {printed}", SECOND_ACT: f"SECTION 1. {second}"},
        *(["first_rate[2]"] if own_is_corrected else []),
        "second_rate[1]",
    )
    records = _records(monkeypatch)
    later = "Effective April 1, 2025"
    _code, _prompts, staged = _encode(
        _args(tmp_path, module=module),
        [
            _rules(
                _short(quote=STRAIGHT if own_is_corrected else FIRST_QUOTE),
                _short("second_rate", "'2026-04-01'", SECOND_ACT, typed),
            ),
            _rules(_short(quote=later)),
        ],
        [correct],
    )
    assert records[0][0] == {**MOVE, "excerpt": printed}
    assert _start_quotes(_staged_rules(staged[1][0])["first_rate"]) == [older, later]


def test_a_correction_leaves_the_record_of_an_entry_that_still_stands(
    tmp_path, monkeypatch
):
    # The model put a copy with a wider space behind the entry of the program.
    wider = START_ATOM.replace(
        FIRST_QUOTE, "'" + FIRST_QUOTE.replace(" ", "  ", 1) + "'"
    )
    whole = MOVED.replace("  versions:", wider + "  versions:")
    second = SECOND_QUOTE.replace("second rate", "\u2018second rate\u2019")
    typed = SECOND_QUOTE.replace("second rate", "'second rate'")
    correct = _correction(
        tmp_path, {SECOND_ACT: f"SECTION 1. {second}"}, "second_rate[1]"
    )
    records = _records(monkeypatch)
    _encode(
        _args(tmp_path, module=MODULE),
        [
            _rules(_short()),
            _rules(whole, _short("second_rate", "'2026-04-01'", SECOND_ACT, typed)),
            _rules(SECOND_SHORT),
        ],
        [("something is wrong",), correct],
    )
    assert MOVE in records[1]


def test_the_record_says_what_stands_there_after_a_correction(tmp_path, monkeypatch):
    printed = "The \u2018other\u2019 words."
    records = _records(monkeypatch)
    _encode(
        _args(tmp_path, module=MODULE),
        [
            _rules(_short()),
            _rules(MOVED.replace(FIRST_QUOTE, "The 'other' words.")),
            _rules(SECOND_SHORT),
        ],
        [
            ("something is wrong",),
            _correction(tmp_path, {FIRST_ACT: printed}, "first_rate[1]"),
        ],
    )
    now = {**MOVE, "quote_now": f"{FIRST_ACT}: {printed}"}
    assert records[1] == [now]
    assert now in records[2]


def test_the_record_reads_the_quotes_of_every_version(tmp_path, monkeypatch):
    whole = MOVED.replace(
        "  - effective_from: '2025-04-01'\n",
        "  - effective_from: '2024-01-01'\n    formula: '0.02'\n"
        "  - effective_from: '2025-04-01'\n",
    ).replace("path: versions[0].effective_from", "path: versions[1].effective_from")
    records, _rule_now = _tries(tmp_path, monkeypatch, _rules(_short()), _rules(whole))
    assert records[1] == [{**MOVE, "start_now": "2024-01-01, 2025-04-01"}]


def test_an_entry_that_the_model_extended_stays(tmp_path, monkeypatch):
    extended = MOVED.replace(
        f"          excerpt: {FIRST_QUOTE}\n",
        f"          excerpt: {FIRST_QUOTE}\n          quote: The model's own words.\n",
    )
    later = "Effective April 1, 2025"
    records, rule = _tries(
        tmp_path,
        monkeypatch,
        _rules(_short()),
        _rules(extended),
        _rules(_short(quote=later)),
    )
    assert records == [[MOVE], [MOVE], [{**MOVE, "excerpt": later}]]
    sources = [
        atom["source"]
        for atom in rule["metadata"]["proof"]["atoms"]
        if atom["path"] == "versions[0].effective_from"
    ]
    assert [source.get("quote") for source in sources] == [
        "The model's own words.",
        None,
    ]


@pytest.mark.parametrize(
    ("day", "words", "now"),
    [
        ("2025-04-01", FIRST_QUOTE, {}),
        ("2025-07-01", FIRST_QUOTE, {"start_now": "2025-07-01"}),
        ("2025-04-01", "Other.", {"quote_now": f"{FIRST_ACT}: Other."}),
    ],
)
def test_the_record_reads_the_other_spellings_of_a_start_and_a_quote(
    tmp_path, monkeypatch, day, words, now
):
    whole = (
        MOVED.replace("effective_from: '2025-04-01'", f"from: '{day}'")
        .replace("versions[0].effective_from", "versions[0].from")
        .replace(f"excerpt: {FIRST_QUOTE}", f"quote: {words}")
    )
    assert "effective_from" not in whole
    records, _rule_now = _tries(tmp_path, monkeypatch, _rules(_short()), _rules(whole))
    assert records == [[MOVE], [{**MOVE, **now}]]


def test_other_quotation_marks_make_no_other_quote(tmp_path, monkeypatch):
    printed = "Effective April 1, 2025, the \u2018first rate\u2019 is 3 percent."
    typed = printed.replace("\u2018", "'").replace("\u2019", "'")
    records, _rule_now = _tries(
        tmp_path,
        monkeypatch,
        _rules(_short(quote=printed)),
        _rules(MOVED.replace(FIRST_QUOTE, typed)),
    )
    assert records == [[{**MOVE, "excerpt": printed}]] * 2


@pytest.mark.parametrize("path", ["[versions, 0]", "{versions: 0}"])
def test_a_proof_path_that_is_no_text_is_no_quote_of_the_start(
    tmp_path, monkeypatch, path
):
    whole = MOVED.replace("path: versions[0].effective_from", f"path: {path}")
    records, _rule_now = _tries(tmp_path, monkeypatch, _rules(_short()), _rules(whole))
    assert records == [[MOVE], [{**MOVE, "quote_now": ""}]]


def test_the_record_stays_when_the_overlay_changes_no_byte(tmp_path, monkeypatch):
    # The second answer is the whole module, just as the encoder writes it.
    _code, _prompts, staged = _encode(
        _args(tmp_path / "one", module=MODULE), [_rules(_short())]
    )
    whole, tests = staged[0]
    records, _rule_now = _tries(
        tmp_path / "two", monkeypatch, _rules(_short()), _answer(whole, tests)
    )
    assert records == [[MOVE], [MOVE]]


# The proof that the candidate has


def test_an_older_proof_of_the_start_stays(tmp_path):
    older = START_ATOM.replace(FIRST_QUOTE, "The words for the old start.")
    first = FIRST.replace("  versions:", older + "  versions:")
    _code, _prompts, staged = _encode(
        _args(tmp_path, module=HEAD + first), [_rules(_short())]
    )
    rule = _staged_rules(staged[0][0])["first_rate"]
    assert _start_quotes(rule) == ["The words for the old start.", FIRST_QUOTE]


def test_a_proof_beside_the_metadata_takes_the_quote(tmp_path):
    first = FIRST.replace(
        "  metadata:\n    note: 'Keep: these \"words\", and 0.030.'\n    proof:\n",
        "  proof:\n",
    )
    assert "metadata" not in first
    _code, _prompts, staged = _encode(
        _args(tmp_path, module=HEAD + first), [_rules(_short())]
    )
    rule = _staged_rules(staged[0][0])["first_rate"]
    assert "metadata" not in rule
    assert [atom["path"] for atom in rule["proof"]["atoms"]] == [
        "versions[0].formula",
        "versions[0].effective_from",
    ]


# What the start check says of a quote, as for a rule written whole


@pytest.mark.parametrize(
    ("text", "day", "passes"),
    [
        ("Effective October 1, 2025, the allotment is $298.", "2025-10-01", True),
        (
            "The exclusion shall be effective March 1, 2026.",
            "2026-03-01",
            True,
        ),
        (
            "For the benefit month of 04/2026 and ongoing, disregard $50.",
            "2026-04-01",
            True,
        ),
        ("This Act takes effect on July 1, 2025.", "2025-07-01", True),
        ("The waiver is no longer effective May 1, 2025.", "2025-05-01", False),
        (
            "For taxable years beginning after December 31, 2024.",
            "2025-01-01",
            False,
        ),
    ],
)
def test_the_start_check_judges_a_short_answer_like_a_whole_rule(
    tmp_path, text, day, passes
):
    act = _bound_act(FIRST_ACT, None, text)
    # Quoted: `$298.` and a colon are plain text here.
    short = _short(day=f"'{day}'", quote=f"'{text}'")
    _code, _prompts, staged = _encode(
        _args(tmp_path, module=HEAD + FIRST), [_rules(short)]
    )
    whole = MOVED.replace("2025-04-01", day).replace(FIRST_QUOTE, f"'{text}'")
    # The short answer did move the start; the check doesn't judge the old one.
    rule = _staged_rules(staged[0][0])["first_rate"]
    assert rule["versions"][0]["effective_from"] == day != "2024-01-01"
    assert _start_quotes(rule) == [text]
    found = _start_check(staged[0][0], act)
    assert found == _start_check(HEAD + whole, act)
    assert (found == []) is passes


# Every check of a normal run at once


def _validated(tmp_path, monkeypatch, answer: str, *, stated: bool = True) -> list[str]:
    """What the normal validation says of the staged answer.

    Only the call of the rules engine is replaced; it is not installed here.
    """

    rows = [
        {
            "citation_path": path,
            "body": body,
            "source_as_of": "2026-12-01",
            "expression_date": "2026-12-01",
        }
        for path, body in TEXTS.items()
    ]
    release = _write_test_corpus_release(tmp_path / "corpus", rows)
    source = resolve_local_corpus_source(UNIT, release)
    policy = _canonical_rulespec_content_root(tmp_path / "policy", "us")
    monkeypatch.setattr(
        evals.ValidatorPipeline,
        "_compile_rulespec_to_artifact",
        lambda *_args: (
            subprocess.CompletedProcess(["axiom-rules-engine"], 0, "", ""),
            {"program": {"parameters": [], "derived": [], "relations": []}},
        ),
    )
    found: list[str] = []

    def validate(staged_file):
        target = policy / "statutes/26/1/j/2.yaml"
        target.parent.mkdir(parents=True)
        for suffix in (".yaml", ".test.yaml"):
            target.with_suffix(suffix).write_text(
                staged_file.with_suffix(suffix).read_text()
            )
        metrics = evals.evaluate_artifact(
            rulespec_file=target,
            policy_repo_root=policy,
            axiom_rules_path=tmp_path / "axiom-rules-engine",
            source_text=source.body,
            local_corpus_release=release,
            source_metadata={"source_attestation": source.to_attestation()},
            source_citation_path=UNIT,
            require_complete_source_unit=True,
            amendment_documents=[
                evals.CorpusAmendmentDocument(
                    citation_path=path,
                    title=path,
                    expression_date="2026-12-01",
                    metadata={"commencement_date": day} if stated else {},
                    body=TEXTS[path],
                    match_tier="structured",
                    required_for_target=True,
                )
                for path, day in (
                    (FIRST_ACT, "2025-04-01"),
                    (SECOND_ACT, "2026-04-01"),
                )
            ],
            skip_reviewers=True,
        )
        found.extend((*metrics.compile_issues, *metrics.ci_issues))
        return ()

    _encode(
        _args(tmp_path, module=MODULE, tests="[]\n"),
        [_answer("format: rulespec/v1\nrules:\n" + answer, "[]\n")],
        [validate],
    )
    return found


@pytest.mark.parametrize("stated", [True, False])
def test_the_whole_validation_passes_a_right_short_answer(
    tmp_path, monkeypatch, stated
):
    # Also when the row of the bound act states no commencement.
    found = _validated(tmp_path, monkeypatch, _short() + SECOND_SHORT, stated=stated)
    assert found == []


@pytest.mark.parametrize(
    ("first", "message"),
    [
        (_short(day="'2025-03-01'"), "Amendment timing: rule `first_rate`"),
        (_short(day="'2025-03-01'"), "`2025-03-01` in 1 version(s) (rules `first_ra"),
        (
            _short(quote="Effective April 1, 2025, both rates change."),
            "Proof source evidence not found: rule `first_rate`",
        ),
        (FIRST.replace("0.03", "0.030"), "`2024-01-01` in 1 version(s) (rules `first"),
    ],
)
def test_the_whole_validation_refuses_a_wrong_short_answer(
    tmp_path, monkeypatch, first, message
):
    found = _validated(tmp_path, monkeypatch, first + SECOND_SHORT)
    assert any(message in issue for issue in found)
    assert not any("second_rate" in issue for issue in found)
