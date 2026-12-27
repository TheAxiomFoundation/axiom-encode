"""Stating-text checks: every derived rule is stated by a quoted sentence.

``proof:source-evidence/excerpt-required``, ``proof:operator-support/floor-
unstated`` and ``proof:operator-support/default-unstated`` with their modes.
"""

from __future__ import annotations

import ast
import inspect
import json
import re
import subprocess
import textwrap
import typing
from collections.abc import Mapping, Set

import pytest
import yaml

from axiom_encode import checks
from axiom_encode.harness import formula_nodes as fn
from axiom_encode.harness import source_statement_checks as S
from axiom_encode.harness import validator_pipeline
from axiom_encode.harness.validator_pipeline import ValidatorPipeline

UNIT = "us/regulation/7/273/10"
SOURCE = (
    "(1) Add the gross monthly income of all members to determine the total "
    "gross income. (2) Subtract the standard deduction; the result, if any, "
    "is the net income. (3) The deduction shall not exceed $500. (4) The "
    "allowance is the lesser of the cost or the cap. (5) A household that "
    "fails the test is not eligible and no benefits shall be issued. "
    "(6) For households of 8 or more, use the largest amount. "
    "(7) The household's net monthly income has been determined. "
    "(8) Payments between $0.54 and $1.00 are rounded."
)
TEXTS = {
    UNIT: SOURCE,
    f"{UNIT}/e": SOURCE,
    f"{UNIT}0": SOURCE,
    "us/regulation/7/273/9": "Other text.",
}

EXCERPT = "proof:source-evidence/excerpt-required"
FLOOR = "proof:operator-support/floor-unstated"
DEFAULT = "proof:operator-support/default-unstated"


#: Wall-clock bounds in this file guard against super-linear work, where a
#: regression costs orders of magnitude. A loaded CI shard ran the bounded
#: cases 2.5x slower than the bound, so every bound carries this slack.
_CLOCK_SLACK = 5


def _atom(excerpt=None, *, path="versions[0].formula", citation=UNIT, kind="formula"):
    source = {"corpus_citation_path": citation}
    if excerpt is not None:
        source["excerpt"] = excerpt
    return {"path": path, "kind": kind, "source": source}


IMPORT_ATOM = {
    "path": "versions[0].formula",
    "kind": "import",
    "import": {"target": "us:statutes/7/2014#x", "output": "x", "hash": "sha256:0"},
}


def _module(formula, atoms, *, kind="derived", extra_rules=(), name="rule_a"):
    rule = {
        "name": name,
        "kind": kind,
        "entity": "Household",
        "dtype": "Money",
        "period": "Month",
        "versions": [{"effective_from": "2025-10-01", "formula": formula}],
    }
    if atoms is not None:
        rule["metadata"] = {"proof": {"atoms": list(atoms)}}
    return {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": UNIT}},
        "rules": [rule, *extra_rules],
    }


def assert_no_placeholder(issues, inputs=""):
    """No reported field names an internal placeholder (any ``__axiom_``
    token that the input formulas do not contain themselves)."""
    records, _ = S.bounded_report(issues)
    serialized = json.dumps(
        [records, [str(i) for i in issues], [repr(i) for i in issues]],
        default=str,
    )
    serialized += "".join(
        str(getattr(i, field, "") or "")
        for i in issues
        for field in ("found", "expected", "evidence")
    )
    leaked = set(re.findall(r"__axiom_\w*", serialized)) - set(
        re.findall(r"__axiom_\w*", inputs)
    )
    assert not leaked, leaked


def _issues(payload, source_texts=TEXTS, **kwargs):
    """The finder, with every report checked for placeholders."""
    issues = S.find_source_statement_issues(
        payload, source_texts=source_texts, **kwargs
    )
    inputs = " ".join(
        str(version.get("formula", ""))
        for rule in (payload.get("rules") or [] if isinstance(payload, dict) else [])
        if isinstance(rule, dict)
        for version in rule.get("versions") or []
        if isinstance(version, dict)
    )
    assert_no_placeholder(issues, inputs)
    return issues


def _findings(payload, texts=TEXTS):
    return [
        (issue.check, issue.subject.rule)
        for issue in _issues(payload, source_texts=texts)
    ]


def _checks(payload, texts=TEXTS):
    return [check for check, _rule in _findings(payload, texts)]


STATED = (
    "Add the gross monthly income of all members to determine the total gross income."
)

# --------------------------------------------------------------------------
# Modes: declared Final, pinned to "report", read at call time
# --------------------------------------------------------------------------


def test_every_mode_ships_in_report_and_is_final():
    assert S.EXCERPT_REQUIRED_MODE == "report"
    assert S.FLOOR_UNSTATED_MODE == "report"
    assert S.DEFAULT_UNSTATED_MODE == "report"
    hints = inspect.get_annotations(S, eval_str=False)
    for name in (
        "EXCERPT_REQUIRED_MODE",
        "FLOOR_UNSTATED_MODE",
        "DEFAULT_UNSTATED_MODE",
    ):
        assert "Final" in str(hints[name]), name
    assert S.MODES == ("off", "report", "refuse")
    assert S.source_statement_checks_refuse() is False
    assert typing.get_origin(typing.Final[str]) is typing.Final


@pytest.mark.parametrize("value", ["Report", "warn", "", None, "refuse "])
def test_an_unknown_mode_raises(monkeypatch, value):
    monkeypatch.setattr(S, "FLOOR_UNSTATED_MODE", value)
    with pytest.raises(ValueError):
        S.check_mode(FLOOR)


@pytest.mark.parametrize(
    ("mode", "refused", "reported"),
    [("off", 0, 0), ("report", 0, 1), ("refuse", 1, 0)],
)
def test_partition_follows_each_mode_at_call_time(monkeypatch, mode, refused, reported):
    payload = _module("max(0, a - b)", [_atom(STATED)])
    issues = _issues(payload, source_texts=TEXTS)
    assert [issue.check for issue in issues] == [FLOOR]
    monkeypatch.setattr(S, "FLOOR_UNSTATED_MODE", mode)
    got = S.partition_source_statement_issues(issues)
    assert (len(got[0]), len(got[1])) == (refused, reported)


def test_modes_are_independent(monkeypatch):
    payload = _module("max(0, a - b)", [])
    issues = _issues(payload, source_texts=TEXTS)
    assert sorted(issue.check for issue in issues) == [FLOOR, EXCERPT]
    monkeypatch.setattr(S, "EXCERPT_REQUIRED_MODE", "refuse")
    monkeypatch.setattr(S, "FLOOR_UNSTATED_MODE", "off")
    refused, reported = S.partition_source_statement_issues(issues)
    assert [issue.check for issue in refused] == [EXCERPT]
    assert reported == []
    assert S.source_statement_checks_refuse() is True


def test_untyped_and_other_findings_are_never_partitioned_in():
    other = checks.ValidationIssue("x", check="proof:source-evidence/not-found")
    assert S.partition_source_statement_issues([other, "text"]) == ([], [])


def test_the_registry_declares_the_three_checks_blocking_in_ci():
    registry = checks.load_checks()
    for check_id in (EXCERPT, FLOOR, DEFAULT):
        check = registry[check_id]
        assert check.gate == "ci"
        assert check.enforcement == "blocking"
        assert check.fix and check.why
    assert "no-else" not in registry[DEFAULT].fix
    assert "requires `else:`" in registry[DEFAULT].fix
    assert "limited to those households" in registry[DEFAULT].fix


# --------------------------------------------------------------------------
# Check 1: excerpt-required
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("atoms", "flagged"),
    [
        ([_atom(STATED)], False),
        ([_atom(STATED, citation=f"{UNIT}/e")], False),  # a descendant path
        ([_atom(STATED), IMPORT_ATOM], False),
        ([_atom()], True),  # citation path only
        ([IMPORT_ATOM], True),  # import only
        ([], True),
        (None, True),
        ([_atom(STATED, citation="us/regulation/7/273/9")], True),  # another unit
        ([_atom(STATED, citation="us/regulation/7/273/1")], True),  # prefix, not child
        ([_atom(STATED, citation=f"{UNIT}0")], True),  # sibling sharing a prefix
        ([_atom("Add the net income of all members.")], True),  # not verbatim
        ([_atom(STATED, path="versions[0].effective_from")], True),
        ([_atom(STATED, path="versions[1].formula")], False),
        (  # partial fragments state rules too
            [
                _atom(
                    "Add the gross monthly income ... to determine the total gross income."
                )
            ],
            False,
        ),
        (  # each fragment is a whole sentence
            [
                _atom(
                    STATED
                    + " ... The household's net monthly income has been determined."
                )
            ],
            False,
        ),
        (
            [
                _atom(
                    STATED.rstrip(".")
                    + " \u2026 The household's net monthly income has been determined."
                )
            ],
            False,
        ),
        ([_atom("shall")], True),  # verbatim, but no sentence
        ([_atom("The")], True),
        ([_atom("gross monthly income of all members")], False),  # partial quote
        ([_atom("$0.54")], False),  # a number with no label
        ([_atom("Payments between")], True),
        ([_atom("Payments between $0.54 and $1.00 are rounded.")], False),
        ([_atom("Add the gross monthly income ... the total net income.")], True),
        ([_atom("Subtract the standard deduction; is the net income.")], False),
        ([_atom("Subtract the standard deduction; is the gross income.")], True),
        ([_atom("   ")], True),
    ],
)
def test_excerpt_required_table(atoms, flagged):
    payload = _module("a + b", atoms)
    assert (EXCERPT in _checks(payload)) is flagged


def test_unresolved_citation_never_supports():
    payload = _module("a + b", [_atom(STATED)])
    assert EXCERPT in _checks(payload, texts={})
    assert EXCERPT in _checks(payload, texts={UNIT: None})


def test_without_a_bound_corpus_a_nonempty_excerpt_counts():
    assert _checks(_module("a + b", [_atom("anything at all here")]), texts=None) == []
    assert _checks(_module("a + b", [_atom("anything")]), texts=None) == [EXCERPT]
    assert _checks(_module("a + b", [_atom()]), texts=None) == [EXCERPT]


def test_an_alias_needs_an_excerpt_stating_the_equivalence():
    findings = _issues(_module("imported_value", [IMPORT_ATOM]), source_texts=TEXTS)
    assert [issue.check for issue in findings] == [EXCERPT]
    assert "alias of one name" in str(findings[0])
    assert "equivalence" in str(findings[0])
    assert _checks(_module("imported_value", [_atom(STATED), IMPORT_ATOM])) == []


@pytest.mark.parametrize(
    ("kind", "formula", "in_scope"),
    [
        ("parameter", "0.20", False),
        ("parameter", "-5", False),
        ("parameter", "true", False),
        ("parameter", "rate * 12", True),
        ("parameter", "if a: 1 else: 2", True),
        ("derived", "35", True),
        ("derived_relation", "a", True),
        ("source_relation", "a + b", False),
        ("data_relation", "a + b", False),
    ],
)
def test_scope_of_check_one(kind, formula, in_scope):
    assert (EXCERPT in _checks(_module(formula, [], kind=kind))) is in_scope


def test_parameter_table_is_out_of_scope():
    payload = _module("1", [])
    payload["rules"][0]["kind"] = "parameter"
    payload["rules"][0]["versions"] = [
        {"effective_from": "2025-10-01", "values": {1: 5}}
    ]
    assert _checks(payload) == []


def test_composition_and_other_formats_are_out_of_scope():
    payload = _module("max(0, a)", [])
    payload["module"]["kind"] = "composition"
    assert _checks(payload) == []
    assert _issues("format: other\n", source_texts=TEXTS) == []
    assert _issues("::: not yaml", source_texts=TEXTS) == []


def test_issue_names_rule_construct_and_examined_excerpts():
    (issue,) = _issues(
        _module("a + b", [_atom("Add the net income of all members.")]),
        source_texts=TEXTS,
    )
    text = str(issue)
    assert "`rule_a`" in text
    assert "not verbatim" in text
    assert '"Add the net income of all members."' in text
    assert issue.subject.citation == UNIT
    assert issue.subject.rule == "rule_a"


def test_string_content_is_read_like_a_payload():
    content = yaml.safe_dump(_module("a + b", [_atom()]))
    assert [i.check for i in _issues(content, source_texts=TEXTS)] == [EXCERPT]


# --------------------------------------------------------------------------
# Check 2: floor-unstated
# --------------------------------------------------------------------------

LESSER = "The allowance is the lesser of the cost or the cap."
IF_ANY = "Subtract the standard deduction; the result, if any, is the net income."
NOT_EXCEED = "The deduction shall not exceed $500."
OR_MORE = "For households of 8 or more, use the largest amount."
NET = "The household's net monthly income has been determined."
PARAM = {
    "name": "cap_param",
    "kind": "parameter",
    "versions": [{"effective_from": "2025-10-01", "formula": "500"}],
    "metadata": {"proof": {"atoms": [_atom(NOT_EXCEED, kind="amount")]}},
}


@pytest.mark.parametrize(
    ("formula", "excerpt", "construct", "flagged"),
    [
        ("max(0, a - b)", NET, "zero-floor", True),
        ("max(0, a - b)", IF_ANY, "zero-floor", False),
        ("max(a - b, 0)", NET, "zero-floor", True),
        ("max(a - b, 0.0)", IF_ANY, "zero-floor", False),
        ("min(a, 500)", NET, "constant-cap", True),
        ("min(a, 500)", NOT_EXCEED, "constant-cap", False),
        ("min(a, cap_param)", NET, "constant-cap", True),
        ("min(a, cap_param)", NOT_EXCEED, "constant-cap", False),
        ("max(a, 5)", NET, "constant-floor", True),
        ("min(a, 0)", NET, "constant-cap", True),
        ("min(0, a)", NOT_EXCEED, "constant-cap", True),  # 0 not in the clause
        ("min(a, b)", NET, "lesser-of", True),
        ("min(a, b)", LESSER, "lesser-of", False),
        ("min(a, b)", NOT_EXCEED, "lesser-of", True),  # a cap of $500, not of b
        ("max(a, b)", LESSER, "greater-of", True),
        ("table[max(min(n, 8), 1)]", NET, "bound-form-not-recognized", True),
        ("table[min(n, 8)]", OR_MORE, "index-upper-clamp", False),
        ("table[max(min(n, 8), 1)]", OR_MORE, "index-lower-clamp", True),
        ("if c: max(0, a - b) else: d", NET, "zero-floor", True),
        ("x + (if c: min(a, 500) else: d)", NET, "constant-cap", True),
        ("if c:\n  a\nelif d:\n  max(0, e)\nelse:\n  f", NET, "zero-floor", True),
        ("match n:\n  1 => max(0, a)\n  _ => b", NET, "zero-floor", True),
    ],
)
def test_floor_constructs_table(formula, excerpt, construct, flagged):
    payload = _module(formula, [_atom(excerpt)], extra_rules=[PARAM])
    issues = [
        issue
        for issue in _issues(payload, source_texts=TEXTS)
        if issue.check == FLOOR and issue.subject.rule == "rule_a"
    ]
    assert bool(issues) is flagged
    if flagged:
        assert any(construct in str(issue) for issue in issues)
        assert "Excerpts examined" in str(issues[0])


@pytest.mark.parametrize(
    "formula",
    [
        "a + b",
        "floor(a * 0.2)",
        "if c: a else: b",
    ],
)
def test_not_a_floor_construct(formula):
    assert FLOOR not in _checks(_module(formula, [_atom(STATED)]))


def test_only_the_whole_index_is_an_index_clamp():
    parts = S.formula_parts("table[max(min(n, 8), 1)]")
    kinds = [c.kind for c in S.floor_constructs(parts, frozenset())]
    assert kinds == ["index-lower-clamp", "bound-form-not-recognized"]


def test_a_stating_phrase_in_a_non_verbatim_excerpt_does_not_count():
    payload = _module("max(0, a - b)", [_atom("the excess, if any, invented here")])
    assert sorted(_checks(payload)) == [FLOOR, EXCERPT]


@pytest.mark.parametrize(
    ("imports", "flagged"),
    [
        (["us:regulations/7-cfr/273/9"], False),
        (["us:statutes/7/2014"], True),
        ([], True),
    ],
)
def test_another_unit_supports_a_floor_only_through_an_import(imports, flagged):
    texts = {**TEXTS, "us/regulation/7/273/9": "The amount, if any, is paid."}
    payload = _module(
        "max(0, a - b)",
        [
            _atom(STATED),
            _atom("The amount, if any, is paid.", citation="us/regulation/7/273/9"),
        ],
    )
    payload["imports"] = imports
    assert (FLOOR in _checks(payload, texts)) is flagged


def test_another_unit_supports_a_floor_when_the_unit_text_cites_it():
    texts = {
        **TEXTS,
        UNIT: SOURCE + " Compute the excess as provided in \u00a7 273.9.",
        "us/regulation/7/273/9": "The amount, if any, is paid.",
    }
    payload = _module(
        "max(0, a - b)",
        [
            _atom(STATED),
            _atom("The amount, if any, is paid.", citation="us/regulation/7/273/9"),
        ],
    )
    assert _checks(payload, texts) == []


def test_phrases_match_whole_words_only():
    assert S.stating_phrase("zero-floor", ["the excessive amount"]) is None
    assert S.stating_phrase("zero-floor", ["the nonexcess amount"]) is None
    assert S.stating_phrase("else-default", ["costs US$0 here"]) is None
    assert S.stating_phrase("zero-floor", ["the excess amount"]) == "excess"
    assert S.stating_phrase("constant-cap", ["UP  TO\n$5"]) == "up to"
    assert S.stating_phrase("else-default", ["between $0.54 and $1"]) is None
    assert S.stating_phrase("else-default", ["a zero grant ($0)"]) == "$0"


def test_non_english_wording_is_not_on_any_list():
    # The corpus holds only English text; a French cap phrase states nothing
    # to these lists, so the construct is reported, never silently passed.
    assert list(S.STATING_PHRASES) == ["en"]
    assert S.stating_phrase("constant-cap", ["ne peut excéder 500 euros"]) is None
    assert S.stating_phrase("lesser-of", ["el menor de los dos"]) is None


def test_no_list_holds_a_bare_computation_word():
    words = {
        phrase
        for lists in S.STATING_PHRASES.values()
        for p in lists.values()
        for phrase in p
    }
    for bare in ("subtract", "minus", "difference", "reduced by", "if", "not", "no"):
        assert bare not in words


# --------------------------------------------------------------------------
# Check 3: default-unstated
# --------------------------------------------------------------------------

INELIGIBLE = (
    "A household that fails the test is not eligible and no benefits shall be issued."
)


@pytest.mark.parametrize(
    ("formula", "excerpt", "flagged"),
    [
        ("if c: a else: 0", STATED, True),
        ("if c: a else: 0", INELIGIBLE, True),  # condition shares no word
        ("if household_fails_test: a else: 0", INELIGIBLE, False),
        ("if c: a else: 0.0", STATED, True),
        ("if c: true else: false", STATED, True),
        ('if c: "x" else: ""', STATED, True),
        ("if c: a else: []", STATED, True),
        ("if c:\n  a\nelif d:\n  b\nelse:\n  0", STATED, True),
        ("if c: a else: if d: b else: 0", STATED, True),
        ("match n:\n  1 => a\n  _ => 0", STATED, True),
        ("match n:\n  1 => 0\n  _ => a", STATED, False),
        ("match n:\n  1 => a\n  2 => 0", STATED, False),
        ("if c: 0 else: a", STATED, False),
        ("if c: a else: b", STATED, False),
        ("if c: a else: 1", STATED, False),
        ("a * 0", STATED, False),
    ],
)
def test_default_constructs_table(formula, excerpt, flagged):
    assert (DEFAULT in _checks(_module(formula, [_atom(excerpt)]))) is flagged


def test_default_issue_tells_what_to_do_when_the_text_is_silent():
    (issue,) = [
        i
        for i in _issues(
            _module("if c: a else: 0", [_atom(STATED)]), source_texts=TEXTS
        )
        if i.check == DEFAULT
    ]
    assert "else: 0" in str(issue)
    assert "do not write the conditional" in str(issue)


def test_rule_level_findings_are_deterministic():
    payload = _module("if c: max(0, a - b) else: 0", [_atom()])
    first = [str(i) for i in _issues(payload, source_texts=TEXTS)]
    second = [str(i) for i in _issues(payload, source_texts=TEXTS)]
    assert first == second
    assert len(first) == 3


# --------------------------------------------------------------------------
# The CI step: "report" changes no verdict, "refuse" blocks
# --------------------------------------------------------------------------

CONTENT = textwrap.dedent(
    f"""\
    format: rulespec/v1
    module:
      status: deferred
      summary: A deferred unit with one unstated floor.
      source_verification:
        corpus_citation_path: {UNIT}
    rules: []
    """
)


def _ci(tmp_path, monkeypatch, findings):
    """Run the real CI step; the engine, corpus and the finder are stubs."""
    finder = (
        findings
        if callable(findings)
        else (lambda content, source_texts, **_kw: list(findings))
    )
    policy_repo = tmp_path / "rulespec-us" / "us"
    policy_repo.mkdir(parents=True, exist_ok=True)
    pipeline = ValidatorPipeline(
        policy_repo_path=policy_repo,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        local_corpus_release=None,
        source_citation_path=UNIT,
        enable_oracles=False,
        enforce_repository_layout=False,
    )
    rules_file = policy_repo / "regulations/7-cfr/273/10.yaml"
    rules_file.parent.mkdir(parents=True, exist_ok=True)
    rules_file.write_text(CONTENT)
    monkeypatch.setattr(
        validator_pipeline, "_fetch_corpus_source_text", lambda _c: SOURCE
    )
    monkeypatch.setattr(
        pipeline, "_source_texts_for_rulespec_content", lambda _c: {UNIT: SOURCE}
    )
    monkeypatch.setattr(
        pipeline,
        "_compile_rulespec_to_artifact",
        lambda _p, _o: (
            subprocess.CompletedProcess(["test-engine"], 0, "", ""),
            {"program": {"parameters": [], "derived": [], "relations": []}},
        ),
    )
    monkeypatch.setattr(pipeline, "_complete_source_unit_issues", lambda *a, **k: [])
    monkeypatch.setattr(validator_pipeline, "find_source_statement_issues", finder)
    return pipeline._normalize_validation_staging_result(
        pipeline._run_rulespec_ci(rules_file)
    )


def _finding(check):
    return checks.ValidationIssue(
        f"[{check}] Rule `rule_a` finding.",
        check=check,
        subject=checks.IssueSubject(citation=UNIT, rule="rule_a"),
    )


@pytest.mark.parametrize("check_id", [EXCERPT, FLOOR, DEFAULT])
def test_report_mode_changes_no_verdict(tmp_path, monkeypatch, check_id):
    baseline = _ci(tmp_path / "a", monkeypatch, [])
    result = _ci(tmp_path / "b", monkeypatch, [_finding(check_id)])
    assert (result.passed, result.issues, result.error) == (
        baseline.passed,
        baseline.issues,
        baseline.error,
    )
    assert result.advisory_issues == baseline.advisory_issues
    (record,) = result.details["source_statement_report"]
    assert record["check"] == check_id
    assert "enforcement" not in record
    assert "source_statement_report" not in baseline.details


@pytest.mark.parametrize("check_id", [EXCERPT, FLOOR, DEFAULT])
def test_off_mode_records_nothing(tmp_path, monkeypatch, check_id):
    monkeypatch.setattr(S, S._CHECK_MODE_NAMES[check_id], "off")
    baseline = _ci(tmp_path / "a", monkeypatch, [])
    result = _ci(tmp_path / "b", monkeypatch, [_finding(check_id)])
    assert result.details == baseline.details
    assert (result.passed, result.issues) == (baseline.passed, baseline.issues)


@pytest.mark.parametrize("check_id", [EXCERPT, FLOOR, DEFAULT])
def test_refuse_mode_blocks(tmp_path, monkeypatch, check_id):
    monkeypatch.setattr(S, S._CHECK_MODE_NAMES[check_id], "refuse")
    finding = _finding(check_id)
    result = _ci(tmp_path, monkeypatch, [finding])
    assert result.passed is False
    assert finding in result.issues
    assert "source_statement_report" not in result.details


def test_a_crash_in_report_mode_changes_no_verdict(tmp_path, monkeypatch):
    def boom(content, source_texts, **_kw):
        raise RuntimeError("parser crashed")

    baseline = _ci(tmp_path / "a", monkeypatch, [])
    result = _ci(tmp_path / "b", monkeypatch, boom)
    assert (result.passed, result.issues) == (baseline.passed, baseline.issues)
    assert "parser crashed" in result.details["source_statement_report_error"]
    monkeypatch.setattr(S, "FLOOR_UNSTATED_MODE", "refuse")
    with pytest.raises(RuntimeError, match="parser crashed"):
        _ci(tmp_path / "c", monkeypatch, boom)


def test_the_real_finder_runs_in_the_ci_step(tmp_path, monkeypatch):
    seen = []
    real = S.find_source_statement_issues

    def spy(content, source_texts, **_kw):
        seen.append((content, dict(source_texts)))
        return real(content, source_texts=source_texts)

    result = _ci(tmp_path, monkeypatch, spy)
    assert len(seen) == 1 and seen[0][0] == CONTENT
    assert "source_statement_report" not in result.details


RESTRICTION_UNIT = "us/statute/7/2014/a"
RESTRICTION = (
    "Participation in the supplemental nutrition assistance program shall be "
    "limited to those households whose incomes and other financial resources "
    "are determined to be a substantial limiting factor."
)


@pytest.mark.parametrize(
    ("excerpt", "flagged"),
    [
        (RESTRICTION, False),
        ("Participation in the supplemental nutrition assistance program", True),
    ],
)
def test_a_restriction_in_a_cited_unit_supports_else_zero(excerpt, flagged):
    # 7 USC 2017(a) cites "section 2014(d) and (e) of this title".
    own = "us/statute/7/2017/a"
    texts = {
        own: "allotments as determined in accordance with section 2014(d) and (e) "
        "of this title, rounded to the nearest lower whole dollar.",
        RESTRICTION_UNIT: RESTRICTION,
    }
    payload = _module(
        "if household_participation_permitted: snap_allotment else: 0",
        [_atom(excerpt, citation=RESTRICTION_UNIT, kind="condition")],
    )
    payload["module"]["source_verification"]["corpus_citation_path"] = own
    assert (DEFAULT in _checks(payload, texts)) is flagged


def test_the_restriction_is_not_admissible_without_a_relation_or_word():
    texts = {**TEXTS, RESTRICTION_UNIT: RESTRICTION}
    # 273.10 neither imports nor cites 7 USC 2014.
    payload = _module(
        "if household_participation_permitted: snap_allotment else: 0",
        [_atom(STATED), _atom(RESTRICTION, citation=RESTRICTION_UNIT)],
    )
    assert DEFAULT in _checks(payload, texts)
    # Cited, but `snap_eligible` shares no word with the quote.
    own = "us/statute/7/2017/a"
    texts[own] = "as determined in accordance with section 2014(d) of this title."
    payload = _module(
        "if snap_eligible: snap_allotment else: 0",
        [_atom(RESTRICTION, citation=RESTRICTION_UNIT)],
    )
    payload["module"]["source_verification"]["corpus_citation_path"] = own
    assert DEFAULT in _checks(payload, texts)


def test_an_excerpt_off_the_formula_path_supports_no_default():
    # Review r1 item 4: an effective_from atom quoting another unit's
    # restriction cleared `if age > 50: amount else: 0`.
    texts = {**TEXTS, RESTRICTION_UNIT: RESTRICTION}
    payload = _module(
        "if household_age > 50: amount else: 0",
        [
            _atom(STATED),
            _atom(
                RESTRICTION,
                citation=RESTRICTION_UNIT,
                path="versions[0].effective_from",
            ),
        ],
    )
    payload["imports"] = ["us:statutes/7/2014"]
    assert DEFAULT in _checks(payload, texts)


def test_support_is_bound_to_its_own_version():
    payload = _module("max(0, a - b)", [_atom(IF_ANY, path="versions[1].formula")])
    payload["rules"][0]["versions"].append(
        {"effective_from": "2026-10-01", "formula": "max(0, a - b)"}
    )
    findings = [i for i in _issues(payload, source_texts=TEXTS) if i.check == FLOOR]
    assert [str(i).split("versions[")[1][:1] for i in findings] == ["0"]


def _texts_with(sentence):
    return {UNIT: sentence}


REVIEW_PROBES = [
    # (formula, verbatim sentence, flagged) from review r1 items 5-7.
    ("max(0, x)", "Report the resulting balance, whether positive or negative.", True),
    ("max(0, x)", "The allowance must be nonnegative.", False),
    (
        "min(a, 500)",
        "A household of three or more persons shall receive its income as an allowance.",
        True,
    ),
    ("min(a, 500)", "The allowance may never exceed $500.", False),
    ("max(a, 500)", "At least one household member shall sign the application.", True),
    ("max(a, 500)", "The allowance may never fall below $500.", False),
    (
        "min(actual_expenses, scheduled_amount)",
        "The filing fee shall not exceed $500.",
        True,
    ),
    (
        "min(actual_expenses, scheduled_amount)",
        "Pay whichever amount is smallest: actual expenses or the scheduled amount.",
        False,
    ),
    (
        "max(actual_expenses, scheduled_amount)",
        "At least one household member shall sign the application.",
        True,
    ),
    (
        "max(actual_expenses, scheduled_amount)",
        "Pay whichever amount is largest: actual expenses or the scheduled amount.",
        False,
    ),
    (
        "table[min(n, 8)]",
        "For each additional household member, increase the allowance by $100.",
        True,
    ),
    (
        "table[min(n, 8)]",
        "For households of eight or any larger number, use row eight.",
        False,
    ),
    (
        "table[min(n, 8)]",
        "To select the table row, use the lesser of the household size and eight.",
        False,
    ),
    (
        "max(0, income - expenses)",
        "The allowance shall be the greater of zero and income minus expenses.",
        False,
    ),
    (
        "if x < 0: 0 else: x",
        "Subtract the expenses from the income to compute the allowance.",
        True,
    ),
    (
        "if income > 500: 500 else: income",
        "Subtract the expenses from the income to compute the allowance.",
        True,
    ),
    (
        "floor(max(0, x))",
        "Subtract the expenses from the income to compute the allowance.",
        True,
    ),
    # Real modules: AZ shelter_deduction, NY TAX 620-A, CO 39-22-304.
    (
        "min(shelter, 500)",
        "The shelter deduction does not have a maximum of $500 for elderly households.",
        True,
    ),
    ("max(0, credit - tax)", "The credit shall not exceed the tax.", True),
]


@pytest.mark.parametrize(("formula", "sentence", "flagged"), REVIEW_PROBES)
def test_review_r1_floor_probes(formula, sentence, flagged):
    payload = _module(formula, [_atom(sentence)])
    assert (FLOOR in _checks(payload, _texts_with(sentence))) is flagged


DEFAULT_PROBES = [
    (
        "if household_eligible: amount else: 0",
        "No benefits under this Act shall be denied on account of age.",
        True,
    ),
    (
        "if household_eligible: amount else: 0",
        "Each eligible household shall receive the allowance; every other household shall receive nothing.",
        False,
    ),
    (
        "if household_eligible: amount else: 0 * amount",
        "Each household shall receive the allowance.",
        True,
    ),
    (
        "if household_eligible: true else: false and household_eligible",
        "Each household shall receive the allowance.",
        True,
    ),
    (
        "if marijuana_business_eligible: amount else: 0",
        "The federal deduction for a marijuana business is disallowed.",
        True,
    ),
]


@pytest.mark.parametrize(("formula", "sentence", "flagged"), DEFAULT_PROBES)
def test_review_r1_default_probes(formula, sentence, flagged):
    payload = _module(formula, [_atom(sentence)])
    assert (DEFAULT in _checks(payload, _texts_with(sentence))) is flagged


def test_a_parameter_equal_to_zero_is_a_zero_floor():
    zero = {"name": "zero_amount", "kind": "parameter", "versions": [{"formula": "0"}]}
    sentence = "The allowance is the excess of income over expenses."
    payload = _module("max(zero_amount, a - b)", [_atom(sentence)], extra_rules=[zero])
    assert FLOOR not in _checks(payload, _texts_with(sentence))
    payload = _module("max(zero_amount, a - b)", [_atom(STATED)], extra_rules=[zero])
    found = [str(i) for i in _issues(payload, source_texts=TEXTS) if i.check == FLOOR]
    assert found and "zero-floor" in found[0]


def test_negation_window_is_bounded_to_its_clause():
    assert (
        S.stating_phrase(
            "constant-cap", ["no tax is due; up to $500 is allowed"], bound=500
        )
        == "up to"
    )
    assert (
        S.stating_phrase("constant-cap", ["it is not allowed up to $500"], bound=500)
        is None
    )


def test_the_report_is_bounded_by_count_and_bytes(monkeypatch):
    # Review r1 item 1: 300 rules x 100 floors produced 30,000 reports
    # (34,989,090 bytes) and broke the 32 MiB verdict limit.
    # This test is about the report bound, not the wall clock: a loaded CI
    # shard reached the 10 s module deadline after 257 of 300 rules.
    monkeypatch.setattr(S, "MAX_CHECK_SECONDS", 600.0)
    rules = []
    for index in range(300):
        formula = " + ".join(f"max(0, amount_{k} - expense_{k})" for k in range(100))
        rules.append(
            {
                "name": f"rule_{index}",
                "kind": "derived",
                "dtype": "Money",
                "versions": [{"formula": formula}],
                "metadata": {"proof": {"atoms": [_atom(STATED)]}},
            }
        )
    payload = _module("a", [_atom(STATED)])
    payload["rules"] = rules
    issues = _issues(payload, source_texts=TEXTS)
    assert len(issues) == 30_000
    records, truncated = S.bounded_report(issues)
    import json as _json

    assert len(records) <= S.MAX_REPORT_RECORDS
    assert len(_json.dumps(records).encode()) <= S.MAX_REPORT_BYTES
    assert sum(truncated.values()) == 30_000 - len(records)
    assert set(truncated) == {FLOOR}


def test_a_crash_while_bounding_the_report_changes_no_verdict(tmp_path, monkeypatch):
    baseline = _ci(tmp_path / "a", monkeypatch, [])

    def boom(_issues):
        raise RuntimeError("serialization crashed")

    monkeypatch.setattr(validator_pipeline, "bounded_report", boom)
    result = _ci(tmp_path / "b", monkeypatch, [_finding(FLOOR)])
    assert (result.passed, result.issues) == (baseline.passed, baseline.issues)
    assert "serialization crashed" in result.details["source_statement_report_error"]


def test_truncation_counts_reach_the_ci_details(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "MAX_REPORT_RECORDS", 1)
    result = _ci(
        tmp_path, monkeypatch, [_finding(FLOOR), _finding(FLOOR), _finding(DEFAULT)]
    )
    assert len(result.details["source_statement_report"]) == 1
    assert result.details["source_statement_report_truncated"] == {FLOOR: 1, DEFAULT: 1}


def test_a_whole_sentence_shorter_than_the_minimum_is_not_enough():
    texts = {UNIT: "Benefits are paid. " + SOURCE}
    assert EXCERPT in _checks(_module("a + b", [_atom("Benefits are paid.")]), texts)
    assert S.MIN_EXCERPT_WORDS == 4


def test_an_ancestor_unit_of_the_module_is_admissible_for_a_floor():
    parent = "us/regulation/7/273"
    texts = {**TEXTS, parent: "The amount, if any, is paid."}
    payload = _module(
        "max(0, a - b)",
        [_atom(STATED), _atom("The amount, if any, is paid.", citation=parent)],
    )
    assert FLOOR not in _checks(payload, texts)


def test_each_joined_fragment_needs_four_words_or_a_number():
    assert S.excerpt_is_long_enough(
        "Subtract the standard deduction ... the net monthly income"
    )
    assert not S.excerpt_is_long_enough(
        "Subtract it ... the net income", contiguous=False
    )
    assert S.excerpt_is_long_enough("The allowance is $50; payable monthly.")
    assert S.excerpt_is_long_enough("one $209 ... two $223")


def test_every_branch_default_is_examined():
    # Review r2 item 1: a supported first branch hid the second.
    sentence = (
        "Only households that are eligible receive the travel allowance. "
        "The reimbursement equals the charge."
    )
    for formula in (
        "(if household_eligible: amount else: 0) + (if administrator_approves: charge else: 0)",
        "(if administrator_approves: charge else: 0) + (if household_eligible: amount else: 0)",
    ):
        findings = [
            i
            for i in _issues(
                _module(formula, [_atom(sentence)]), source_texts=_texts_with(sentence)
            )
            if i.check == DEFAULT
        ]
        assert len(findings) == 1 and "administrator_approves" in str(findings[0])


def test_every_version_is_examined():
    payload = _module("min(amount, 500)", [_atom(NOT_EXCEED)])
    payload["rules"][0]["versions"].append(
        {"effective_from": "2026-10-01", "formula": "min(amount, 500)"}
    )
    findings = [i for i in _issues(payload, source_texts=TEXTS) if i.check == FLOOR]
    assert [str(i).split("versions[")[1][:1] for i in findings] == ["1"]


BOUND_PROBES = [
    # Review r2 item 3.
    ("min(income, 500)", "The deduction shall not exceed $400.", True),
    ("min(income, ceiling)", "The deduction shall not exceed $400.", True),
    ("min(income, ceiling)", "The deduction shall not exceed $500.", False),
    ("max(income, 500, 1000)", "The allowance may never fall below $500.", True),
    ("max(income, 500, 1000)", "The allowance may never fall below $1,000.", False),
    ("min(income, 1000, 500)", "The allowance may never exceed $1000.", True),
    ("min(rate, 0.125)", "The rate shall not exceed 0.12.", True),
    ("min(rate, 0.125)", "The rate shall not exceed 0.125.", False),
    ("min(rate, 0.5)", "The rate shall not exceed 50 percent.", False),
    ("min(rate, 0.075)", "The rate shall not exceed 7.5%.", False),
    ("min(amount, 12.5)", "The fee shall not exceed $12.50.", False),
]


@pytest.mark.parametrize(("formula", "sentence", "flagged"), BOUND_PROBES)
def test_review_r2_numeric_bounds(formula, sentence, flagged):
    ceiling = {"name": "ceiling", "kind": "parameter", "versions": [{"formula": "500"}]}
    payload = _module(formula, [_atom(sentence)], extra_rules=[ceiling])
    assert (FLOOR in _checks(payload, _texts_with(sentence))) is flagged


WORDING_PROBES = [
    # Review r2 item 4: (formula, sentence, flagged).
    ("max(0, x)", "The resulting income may be below zero.", True),
    ("max(0, x)", "The result shall not be below zero.", False),
    ("min(amount, 50)", "Persons aged 50 or more shall receive the full amount.", True),
    (
        "min(amount, 500)",
        "The amount shall not exceed, in any calendar month, $500.",
        False,
    ),
    ("max(amount, 500)", "The amount shall be reduced below $500.", True),
    ("max(amount, 500)", "The amount shall not be reduced below $500.", False),
    (
        "min(actual_expenses, scheduled_amount)",
        "Of actual expenses and the scheduled amount, pay whichever amount is lower.",
        False,
    ),
    (
        "max(actual_expenses, scheduled_amount)",
        "Of actual expenses and the scheduled amount, pay whichever amount is higher.",
        False,
    ),
    (
        "table[min(n, 8)]",
        "Use the row for the household size; for sizes exceeding eight, use row eight.",
        False,
    ),
    (
        "table[max(n, 1)]",
        "Use the row for the household size; for sizes below one, use row one.",
        False,
    ),
    # Colorado 39-29-104: the first 625,000 tons are exempt.
    (
        "max(0, ore_tons - exemption_tons)",
        "no tax provided for in this section shall be imposed on the first six hundred twenty-five thousand tons",
        False,
    ),
    # Review r2 item 7: arithmetic forms of a zero floor.
    ("(income + max(income, -income)) / 2", "The allowance shall equal income.", True),
    (
        "if income < 0: 0 * income else: income",
        "The allowance shall equal income.",
        True,
    ),
    ("if a <= b: a else: b", "The allowance shall equal income.", True),
]


@pytest.mark.parametrize(("formula", "sentence", "flagged"), WORDING_PROBES)
def test_review_r2_wording(formula, sentence, flagged):
    assert (
        FLOOR in _checks(_module(formula, [_atom(sentence)]), _texts_with(sentence))
    ) is flagged


def test_a_lesser_or_equal_comparison_is_a_lesser_of():
    parts = S.formula_parts("if a <= b: a else: b")
    assert [c.kind for c in S.floor_constructs(parts, {})] == ["lesser-of"]
    parts = S.formula_parts("if a >= b: b else: a")
    assert [c.kind for c in S.floor_constructs(parts, {})] == ["lesser-of"]


def test_a_zero_numerator_fallback_is_a_default():
    sentence = "Each household shall receive the allowance."
    payload = _module(
        "if household_eligible: amount else: 0 / amount", [_atom(sentence)]
    )
    assert DEFAULT in _checks(payload, _texts_with(sentence))


DEFAULT_LINK_PROBES = [
    # Review r2 item 5.
    (
        "if household_age > 50: amount else: 0",
        "No household shall be ineligible for the allowance on account of age.",
        True,
    ),
    (
        "if qualifies: 500 else: 0",
        "A household with annual income below $10,000 shall receive $500. "
        "In all other cases, the payment shall be zero.",
        False,
    ),
]


@pytest.mark.parametrize(("formula", "sentence", "flagged"), DEFAULT_LINK_PROBES)
def test_review_r2_default_linkage(formula, sentence, flagged):
    assert (
        DEFAULT in _checks(_module(formula, [_atom(sentence)]), _texts_with(sentence))
    ) is flagged


def test_a_condition_alias_carries_its_definition_words():
    qualifies = {
        "name": "qualifies",
        "kind": "derived",
        "versions": [{"formula": "annual_income < 10000"}],
    }
    sentence = "A household with annual income below $10,000 is not eligible."
    payload = _module(
        "if qualifies: 500 else: 0", [_atom(sentence)], extra_rules=[qualifies]
    )
    assert DEFAULT not in _checks(payload, _texts_with(sentence))


def test_a_generic_shared_word_does_not_link_a_restriction_to_an_age_gate():
    texts = {**TEXTS, RESTRICTION_UNIT: RESTRICTION}
    payload = _module(
        "if household_age > 50: amount else: 0",
        [_atom(STATED), _atom(RESTRICTION, citation=RESTRICTION_UNIT)],
    )
    payload["imports"] = ["us:statutes/7/2014"]
    assert DEFAULT in _checks(payload, texts)


@pytest.mark.parametrize(
    ("excerpt", "ok"),
    [
        ("(1)", False),
        ("(a) 1.", False),
        ("$209", True),
        ("5% FPL disregard", True),
        ("Payment is prohibited.", False),
    ],
)
def test_numbering_is_not_a_number(excerpt, ok):
    assert S.excerpt_is_long_enough(excerpt) is ok


def test_reports_carry_a_reviewer_question():
    payload = _module("max(0, a - b)", [_atom(STATED)])
    issues = _issues(payload, source_texts=TEXTS)
    records, _ = S.bounded_report(issues)
    by_check = {record["check"]: record for record in records}
    question = by_check[FLOOR]["reviewer_question"]
    assert question["schema"] == "axiom-encode/stating-text-question/v1"
    assert question["construct"] == "max(0, a - b)"
    assert "yes or no" in question["question"]
    assert "reviewer_question" not in by_check.get(EXCERPT, {"x": 1})


def test_a_zero_numerator_folds_inside_a_conditional_bound():
    parts = S.formula_parts("if x < 0: 0 / x else: x")
    assert [c.kind for c in S.floor_constructs(parts, {})] == ["zero-floor"]


def test_an_unresolved_unit_is_reported_as_unavailable_not_as_a_mismatch():
    # Review r3: CA 63-301/92 quotes its row exactly, but the row cannot be
    # resolved; that is not a nonverbatim quotation.
    findings = _issues(_module("a + b", [_atom(STATED)]), source_texts={UNIT: None})
    (issue,) = findings
    assert "source unavailable" in issue.found
    assert "not verbatim" not in issue.found
    findings = _issues(
        _module("a + b", [_atom("Add the net income of all members.")]),
        source_texts=TEXTS,
    )
    assert "not verbatim" in findings[0].found
    assert "source unavailable" not in findings[0].found


@pytest.mark.parametrize(
    ("name", "dtype", "in_scope"),
    [
        ("taxable_income", "Money", True),
        ("snap_benefit_amount", "Money", True),
        ("allowance", "Money", True),
        ("household_size", "Integer", False),
        ("snap_benefit_flag", "Judgment", False),
    ],
)
def test_no_floor_is_exempt_and_scope_adds_only_a_sentence(
    monkeypatch, name, dtype, in_scope
):
    payload = _module("max(0, a - b)", [_atom(STATED)], name=name)
    payload["rules"][0]["dtype"] = dtype
    (finding,) = [i for i in _issues(payload, source_texts=TEXTS) if i.check == FLOOR]
    assert finding.subject.field is None
    assert ("convention:nonnegative-floor/*" in str(finding)) is in_scope
    assert "validator demands" not in str(finding)
    monkeypatch.setattr(S, "FLOOR_UNSTATED_MODE", "refuse")
    refused, reported = S.partition_source_statement_issues([finding])
    assert (len(refused), len(reported)) == (1, 0)


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        # Review r5: report the formula's own text, never a placeholder.
        (
            "max(0, earned_income + (if eligible: bonus else: 0))",
            "max(0, earned_income + (if eligible: bonus else: 0))",
        ),
        (
            "min(max(0, earned_income), (if eligible: cap else: 0))",
            "min(max(0, earned_income), (if eligible: cap else: 0))",
        ),
    ],
)
def test_reported_constructs_never_show_the_branch_placeholder(formula, expected):
    payload = _module(formula, [_atom(STATED)], name="taxable_income")
    found = [i.found for i in _issues(payload, source_texts=TEXTS) if i.check == FLOOR]
    assert expected in found
    assert not any("__axiom_branch" in text for text in found)


@pytest.mark.parametrize("convention_mode", ["report", "off", "refuse"])
def test_the_scope_sentence_follows_the_convention_floor_modes(
    monkeypatch, convention_mode
):
    # The convention floor checks ship in "report": they do not ask for the
    # floor, so the sentence must not say they may.
    for mode_name in (
        "NONNEGATIVE_FLOOR_TAXABLE_INCOME_MODE",
        "NONNEGATIVE_FLOOR_AMOUNT_REDUCTION_MODE",
        "NONNEGATIVE_FLOOR_INCOME_BASE_MODE",
    ):
        monkeypatch.setattr(validator_pipeline, mode_name, convention_mode)
    payload = _module("max(0, a - b)", [_atom(STATED)], name="taxable_income")
    (finding,) = [
        i
        for i in S.find_source_statement_issues(payload, source_texts=TEXTS)
        if i.check == FLOOR
    ]
    asks = "may currently ask for this floor" in str(finding)
    assert asks is (convention_mode == "refuse")
    assert ("it reports and does not support the floor" in str(finding)) is not asks


def test_the_convention_floor_checks_ship_in_report():
    for mode_name in (
        "NONNEGATIVE_FLOOR_TAXABLE_INCOME_MODE",
        "NONNEGATIVE_FLOOR_AMOUNT_REDUCTION_MODE",
        "NONNEGATIVE_FLOOR_INCOME_BASE_MODE",
    ):
        assert getattr(validator_pipeline, mode_name) == "report"


NESTED_FORMULAS = [
    "if (if household_income < income_limit: 1 else: 0) == 1: allowance else: 0",
    "max(0, earned_income + (if eligible: bonus else: 0))",
    "min(max(0, earned_income), (if eligible: cap else: 0))",
    "table[min((if large: n else: 8), 8)] + (if eligible: max(0, a - b) else: 0)",
    "if (if a > 0: a else: 0) > 5: (if b: max(0, c) else: 0) else: 0",
    "match (if eligible: n else: 0):\n  1 => amount\n  _ => 0",
]


@pytest.mark.parametrize("formula", NESTED_FORMULAS)
@pytest.mark.parametrize("excerpts", [[], [STATED]])
def test_no_report_of_any_check_shows_a_branch_placeholder(formula, excerpts):
    # Review r6: every field of every serialized report, all three checks.
    payload = _module(
        formula, [_atom(text) for text in excerpts], name="taxable_income"
    )
    issues = _issues(payload)
    assert issues  # each formula produces at least one finding


def test_a_nested_condition_keeps_its_words_for_the_default():
    sentence = (
        "Only households whose income is below the income limit shall receive "
        "the allowance."
    )
    for formula in (
        "if household_income < income_limit: allowance else: 0",
        "if (if household_income < income_limit: 1 else: 0) == 1:\n"
        "  allowance\nelse:\n  0",
    ):
        assert DEFAULT not in _checks(
            _module(formula, [_atom(sentence)]), _texts_with(sentence)
        ), formula


# --------------------------------------------------------------------------
# Recognized and not-recognized forms. Every recognized form of one
# construct gets the same class and the same verdict for the same quote;
# every not-recognized form gets exactly one FORM NOT RECOGNIZED finding,
# never a class and never a silent pass.
# --------------------------------------------------------------------------

RECOGNIZED_FORMS = {
    "zero-floor": [
        "max(0, x)",
        "max(x, 0)",
        "if x < 0: 0 else: x",
        "if x > 0: x else: 0",
        "if 0 > x: 0 else: x",
        "if x >= 0: x else: 0",
        "if x < 0:\n  0\nelse:\n  x",
        "if x < 0: 0 * x else: x",
    ],
    "constant-cap": [
        "min(x, 500)",
        "min(500, x)",
        "if x > 500: 500 else: x",
        "if x <= 500: x else: 500",
    ],
    "constant-floor": [
        "max(x, 500)",
        "if x < 500: 500 else: x",
        "if x >= 500: x else: 500",
    ],
    "lesser-of": ["min(a, b)", "if a < b: a else: b", "if a > b: b else: a"],
    "greater-of": ["max(a, b)", "if a > b: a else: b", "if a < b: b else: a"],
    "index-upper-clamp": [
        "table[min(n, 8)]",
        "table[(if n > 8: 8 else: n)]",
        "table[(if n <= 8: n else: 8)]",
    ],
    "index-lower-clamp": [
        "table[max(n, 1)]",
        "table[(if n < 1: 1 else: n)]",
        "table[(if n >= 1: n else: 1)]",
    ],
    "zero-default": [
        "if eligible: amount else: 0",
        "if eligible:\n  amount\nelse:\n  0",
        "if not eligible: 0 else: amount",
        "if eligible: amount else: 0 * amount",
        "if eligible: amount else: 0 / amount",
        "match eligible:\n  true => amount\n  _ => 0",
    ],
}
#: Forms of a bound the check does not classify; each must yield exactly one
#: FORM NOT RECOGNIZED finding (and the default check still runs).
NOT_RECOGNIZED_FORMS = [
    # Review r8 item 1: a bound arm in a mixed chain (its default is examined).
    "if x > 0: x elif eligible: amount else: 0",
    "if x > 0: x else: if eligible: amount else: 0",
    # Review r8 item 2: a call or conditional deeper inside a table index.
    "table[(if eligible: min(n, 8) else: n)]",
    "table[(if eligible: (if n > 8: 8 else: n) else: n)]",
    "table[min(n, 8) + 1]",
    "table[(if n > 8: 8 else: n) + 1]",
    "outer[(if eligible: inner[(if n > 8: 8 else: n)] else: m)]",
    # Review r8 item 3: arithmetic identities with an absolute value.
    "(x + max(x, -x)) / 2",
    "table[(x + max(x, -x)) / 2]",
    "max(x, -x)",
    "max(x, 0 - x)",
    # Review r10: a call of another arity is discovered and marked.
    "max(x)",
    "min(x)",
    "table[max(x, -x)]",
    # Chains, matches on comparisons, other one-sided returns.
    "if n > 8:\n  8\nelif n < 1:\n  1\nelse:\n  n",
    "match x < 0:\n  true => 0\n  _ => x",
    "if x > 8: 8 else: x + 1",
    "if x < 0: 0 else: y",
]
#: Mixed chains whose default is still a default (review r8 item 1).
_MIXED_CHAINS_WITH_DEFAULT = NOT_RECOGNIZED_FORMS[:2]
STATING_QUOTES = {
    "zero-floor": "The allowance is the excess, if any, of the income over the costs.",
    "constant-cap": "The allowance shall not exceed $500.",
    "constant-floor": "The allowance shall not be less than $500.",
    "lesser-of": "The allowance is the lesser of the two amounts.",
    "greater-of": "The allowance is the greater of the two amounts.",
    "index-upper-clamp": "For households of 8 or more, use the row for 8.",
    "index-lower-clamp": "Use the row for at least 1 member.",
    "zero-default": "An individual who is not eligible shall receive no allowance.",
}
NEUTRAL_QUOTE = "The allowance is computed from the income of the household."
_DEFAULT_KINDS = {"else-default", "match-default"}


def _kinds(formula):
    parts = S.formula_parts(formula)
    floors = S.floor_constructs(parts, {})
    origins = [c.origin for c in floors]
    assert len(origins) == len(set(origins)), formula  # one node, one finding
    kinds = [c.kind for c in floors]
    kinds += [
        "zero-default" if c.kind in _DEFAULT_KINDS else c.kind
        for c in S.default_constructs(parts)
    ]
    return kinds


def _flags(formula, quote):
    payload = _module(formula, [_atom(quote)])
    return sorted(set(_checks(payload, _texts_with(quote))) - {EXCERPT})


@pytest.mark.parametrize("kind", sorted(RECOGNIZED_FORMS))
def test_every_recognized_form_gets_the_same_class(kind):
    for formula in RECOGNIZED_FORMS[kind]:
        assert _kinds(formula) == [kind], formula
        if not kind.startswith("index-"):
            assert _kinds(f"y + ({formula})") == [kind], formula


@pytest.mark.parametrize("kind", sorted(RECOGNIZED_FORMS))
def test_every_recognized_form_gets_the_same_verdict_for_one_quote(kind):
    check = DEFAULT if kind == "zero-default" else FLOOR
    for formula in RECOGNIZED_FORMS[kind]:
        assert _flags(formula, STATING_QUOTES[kind]) == [], formula
        assert _flags(formula, NEUTRAL_QUOTE) == [check], formula


@pytest.mark.parametrize("formula", NOT_RECOGNIZED_FORMS)
def test_every_not_recognized_form_is_marked_once_and_never_passes(formula):
    floors = [kind for kind in _kinds(formula) if kind != "zero-default"]
    marked = [kind for kind in floors if kind == "bound-form-not-recognized"]
    assert len(marked) == 1, (formula, floors)
    # The marker is reported even with a quote that would state a bound.
    for quote in (NEUTRAL_QUOTE, STATING_QUOTES["zero-floor"]):
        findings = [
            str(i)
            for i in _issues(_module(formula, [_atom(quote)]), _texts_with(quote))
            if i.check == FLOOR and "FORM NOT RECOGNIZED" in str(i)
        ]
        assert len(findings) == 1, (formula, quote)


@pytest.mark.parametrize("formula", _MIXED_CHAINS_WITH_DEFAULT)
def test_a_mixed_chain_keeps_its_default(formula):
    quote = STATING_QUOTES["zero-floor"]
    assert DEFAULT in _checks(_module(formula, [_atom(quote)]), _texts_with(quote))


@pytest.mark.parametrize(
    "formula",
    [f for forms in RECOGNIZED_FORMS.values() for f in forms] + NOT_RECOGNIZED_FORMS,
)
def test_no_node_contributes_two_floor_findings(formula):
    _kinds(formula)  # asserts unique origins


def test_a_match_default_reads_its_patterns_like_an_if():
    # Review r7 item 1.
    sentence = (
        "The allowance shall be paid only to individuals who reside in rural areas."
    )
    for formula in (
        'if beneficiary_class == "rural": amount else: 0',
        'match beneficiary_class:\n  "rural" => amount\n  _ => 0',
    ):
        assert DEFAULT not in _checks(
            _module(formula, [_atom(sentence)]), _texts_with(sentence)
        ), formula


def test_a_conditional_table_clamp_is_an_index_clamp():
    # Review r7 item 2.
    sentence = "For households of 8 or more, use the amount listed for 8 persons."
    for formula in ("table[min(size, 8)]", "table[(if size > 8: 8 else: size)]"):
        assert _kinds(formula) == ["index-upper-clamp"], formula
        assert FLOOR not in _checks(
            _module(formula, [_atom(sentence)]), _texts_with(sentence)
        ), formula


# --------------------------------------------------------------------------
# Completeness: an exhaustive small grammar with its own tiny syntax tree.
# The oracle counts bound-like nodes on that tree; it shares no helper with
# the implementation (no formula_parts, no formula_tree, no _bound_like).
# For every generated formula: no error, no node with two findings, and as
# many findings as bound-like nodes. No Hypothesis: a fixed enumeration.
# --------------------------------------------------------------------------


class _G:
    """A node of the test grammar: ``kind`` and ``parts``."""

    def __init__(self, kind, *parts):
        self.kind, self.parts = kind, parts

    def text(self):
        k, p = self.kind, self.parts
        if k == "leaf":
            return p[0]
        if k == "cmp":
            return f"{p[0].text()} {p[1]} {p[2].text()}"
        if k == "not":
            return f"not ({p[0].text()})"
        if k in ("and", "or"):
            return f"{p[0].text()} {k} {p[1].text()}"
        if k == "if":
            return f"(if {p[0].text()}: {p[1].text()} else: {p[2].text()})"
        if k == "match":
            return f"(match {p[0].text()}:\n  {p[1]} => {p[2].text()}\n  _ => {p[3].text()})"
        if k == "call":
            return f"{p[0]}({', '.join(arg.text() for arg in p[1:])})"
        if k == "sub":
            return f"{p[0]}[{p[1].text()}]"
        if k == "add":
            return f"y + {p[0].text()}"
        raise AssertionError(k)

    def walk(self):
        yield self
        for part in self.parts:
            if isinstance(part, _G):
                yield from part.walk()


def _g_sides(selector):
    return {
        side.text()
        for node in selector.walk()
        if node.kind == "cmp"
        for side in (node.parts[0], node.parts[2])
    }


def _g_expected(tree):
    """Bound-like nodes: every min/max call; every conditional with an arm
    (that is not itself a conditional) equal to a comparison side anywhere
    in its selector."""
    count = 0
    for node in tree.walk():
        if node.kind == "call":
            count += 1
        elif node.kind in ("if", "match"):
            # Any arm, a conditional included, equal as a whole to a side.
            arms = node.parts[1:] if node.kind == "if" else node.parts[2:]
            sides = _g_sides(node.parts[0])
            count += any(arm.text() in sides for arm in arms)
    return count


_X, _E, _Y = _G("leaf", "x"), _G("leaf", "e"), _G("leaf", "y")
_C = _G("leaf", "0.123456789012345678")
_C2 = _G("leaf", "0.123456789012345679")
_FIVE = _G("leaf", "500")
# Conditional- and match-valued operands; matches that differ only in their
# patterns (review r11).
_COND = _G("if", _E, _X, _Y)
_M1 = _G("match", _G("leaf", "s"), "1", _X, _Y)
_M2 = _G("match", _G("leaf", "s"), "2", _X, _Y)
# Identifiers that look like internal placeholders (review r12).
_P1, _P2 = _G("leaf", "__axiom_tree_0__"), _G("leaf", "__axiom_branch_0__")
_G_ARMS = (_X, _FIVE, _C, _C2, _G("leaf", "x + 1"), _Y, _COND, _M1, _M2, _P1, _P2)
_G_SELECTORS = (
    _G("cmp", _X, ">", _FIVE),
    _G("cmp", _X, "<", _C),
    _G("cmp", _FIVE, ">=", _X),
    _G("not", _G("cmp", _X, ">", _FIVE)),
    _G("and", _G("cmp", _X, "<", _FIVE), _E),
    _G("or", _E, _G("cmp", _X, ">=", _C)),
    # A nested conditional in selector position (review r10 item 1).
    _G("if", _G("cmp", _X, ">", _FIVE), _G("leaf", "true"), _E),
    _G("cmp", _COND, "<", _FIVE),
    _G("cmp", _M1, ">", _FIVE),
    _G("cmp", _P1, "<", _FIVE),
    _E,
)
_G_WRAPPERS = (
    lambda f: _G("sub", "T", f),
    lambda f: _G("add", f),
    lambda f: _G("if", _E, f, _G("leaf", "m")),
    lambda f: _G("sub", "U", _G("sub", "T", f)),
)


def _g_bases():
    for selector in _G_SELECTORS:
        for a in _G_ARMS:
            for b in _G_ARMS:
                yield _G("if", selector, a, b)
    for function in ("min", "max"):
        for a in _G_ARMS:
            yield _G("call", function, a)  # one argument (review r10 item 2)
            for b in _G_ARMS:
                yield _G("call", function, a, b)
        yield _G("call", function, _X, _FIVE, _C)  # three arguments


def _g_formulas(depth):
    layer = list(_g_bases())
    formulas = list(layer)
    for _ in range(depth):
        layer = [wrap(tree) for tree in layer for wrap in _G_WRAPPERS]
        formulas += layer
    return formulas


def _assert_findings(text, expected):
    constructs = S.floor_constructs(S.formula_parts(text), {})
    origins = [c.origin for c in constructs]
    assert len(origins) == len(set(origins)), text
    assert len(constructs) == expected, (text, [c.kind for c in constructs])
    for construct in constructs:
        assert construct.kind in _RECOGNIZED_CLASSES | {_FNR}, text
        leaked = set(re.findall(r"__axiom_\w*", construct.text)) - set(
            re.findall(r"__axiom_\w*", text)
        )
        assert not leaked, (text, leaked)
    S.default_constructs(S.formula_parts(text))  # no error


_RECOGNIZED_CLASSES = {
    "zero-floor",
    "constant-cap",
    "constant-floor",
    "lesser-of",
    "greater-of",
    "index-upper-clamp",
    "index-lower-clamp",
}
_FNR = "bound-form-not-recognized"


def test_every_bound_like_node_of_a_small_grammar_gets_exactly_one_finding():
    trees = _g_formulas(depth=2)
    assert len(trees) > 5000
    for tree in trees:
        _assert_findings(tree.text(), _g_expected(tree))


def test_decimal_bounds_are_exact():
    # Review r10 item 3.
    exact = "The amount shall not exceed 0.123456789012345678."
    rounded = "The amount shall not exceed 0.12345678901234568."
    formula = "min(amount, 0.123456789012345678)"
    assert FLOOR not in _checks(_module(formula, [_atom(exact)]), _texts_with(exact))
    assert FLOOR in _checks(_module(formula, [_atom(rounded)]), _texts_with(rounded))
    # Arms that differ in the 18th digit are not the comparison's operands.
    kinds = [
        c.kind
        for c in S.floor_constructs(
            S.formula_parts(
                "if amount > 0.123456789012345678: 0.123456789012345679 else: amount"
            ),
            {},
        )
    ]
    assert kinds == [_FNR]


def test_a_nested_conditional_in_a_selector_is_found():
    # Review r10 item 1.
    text = "if (if income > 500: true else: eligible): 500 else: income"
    assert [c.kind for c in S.floor_constructs(S.formula_parts(text), {})] == [_FNR]


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        # Review r9, pinned.
        ("outer[inner[min(n, 8)]]", [_FNR]),
        ("outer[(if eligible: inner[min(n, 8)] else: m)]", [_FNR]),
        ("if not (x > 500): x else: 500", [_FNR]),
        ("if x < 500 and eligible: x else: 500", [_FNR]),
        ("outer[inner[(if n > 8: 8 else: n)]]", [_FNR]),
    ],
)
def test_review_r9_inputs(formula, expected):
    _assert_findings(formula, len(expected))
    assert [
        c.kind for c in S.floor_constructs(S.formula_parts(formula), {})
    ] == expected
    quote = "For households of 8 or more, use the row for 8; the amount shall not exceed $500."
    findings = [
        i
        for i in _issues(_module(formula, [_atom(quote)]), _texts_with(quote))
        if i.check == FLOOR
    ]
    assert len(findings) == 1 and "FORM NOT RECOGNIZED" in str(findings[0])


def test_review_r11_inputs():
    # Matches that differ only in patterns are different operands.
    text = (
        "if (match status:\n  1 => income\n  _ => deduction) + 1 < 500: "
        "(match status:\n  2 => income\n  _ => deduction) + 1 else: 500"
    )
    assert [c.kind for c in S.floor_constructs(S.formula_parts(text), {})] == [_FNR]
    quote = "The allowance shall not exceed $500."
    assert FLOOR in _checks(_module(text, [_atom(quote)]), _texts_with(quote))
    # Conditional-valued operands are discovered (and here elementary).
    text = (
        "if (if married: joint else: single) < (if rural: rural_cap else: urban_cap): "
        "(if married: joint else: single) else: (if rural: rural_cap else: urban_cap)"
    )
    assert [c.kind for c in S.floor_constructs(S.formula_parts(text), {})] == [
        "lesser-of"
    ]
    assert FLOOR in _checks(
        _module(text, [_atom(NEUTRAL_QUOTE)]), _texts_with(NEUTRAL_QUOTE)
    )


_D29 = "1.2345678901234567890123456789"


@pytest.mark.parametrize("precision", [None, 5])
def test_29_digit_decimals_are_exact_in_any_decimal_context(precision):
    import decimal

    context = decimal.localcontext()
    with context as ctx:
        if precision:
            ctx.prec = precision
        exact = f"The factor shall not exceed {_D29}."
        rounded = "The factor shall not exceed 1.234567890123456789012345679."
        formula = f"min(factor, {_D29})"
        assert FLOOR not in _checks(
            _module(formula, [_atom(exact)]), _texts_with(exact)
        )
        assert FLOOR in _checks(
            _module(formula, [_atom(rounded)]), _texts_with(rounded)
        )
        kinds = [
            c.kind
            for c in S.floor_constructs(
                S.formula_parts(
                    "if factor > 1.2345678901234567890123456789: "
                    "1.2345678901234567890123456788 else: factor"
                ),
                {},
            )
        ]
        assert kinds == [_FNR]


def _sample(field_type, variant):
    from fractions import Fraction

    from axiom_encode.harness import formula_nodes as fn

    text = str(field_type)
    if "Fraction" in text:
        return Fraction(1 + variant)
    if "tuple[tuple" in text:
        return (("k", fn.Name(f"v{variant}")),)
    if "tuple[str" in text:
        return (f"p{variant}",)
    if "tuple" in text:
        return (fn.Name(f"t{variant}"),)
    if "Node" in text:
        return fn.Name(f"n{variant}")
    return f"s{variant}"


def test_every_semantic_field_of_every_node_type_decides_equality():
    # Reflection over the dataclass fields: a new field cannot be forgotten.
    import dataclasses

    from axiom_encode.harness import formula_nodes as fn

    for node_type in fn.NODE_TYPES:
        fields = dataclasses.fields(node_type)
        base = node_type(**{f.name: _sample(f.type, 0) for f in fields})
        assert base == node_type(**{f.name: _sample(f.type, 0) for f in fields})
        for changed in fields:
            other = node_type(
                **{f.name: _sample(f.type, 1 if f is changed else 0) for f in fields}
            )
            if changed.compare:
                assert base != other, (node_type.__name__, changed.name)
            else:
                assert changed.name in {"lexeme", "children"} and base == other


def test_comparison_never_uses_ast_dump():
    import inspect as _inspect

    from axiom_encode.harness import formula_nodes as fn

    for module in (S, fn):
        assert "ast.dump" not in _inspect.getsource(module)
        assert "Decimal" not in _inspect.getsource(module)  # exact Fractions only


def test_exact_text_is_exact_or_none():
    from fractions import Fraction

    from axiom_encode.harness import formula_nodes as fn

    assert fn.exact_text(Fraction(1, 3)) is None
    assert fn.exact_text(Fraction(3, 40)) == "0.075"
    assert fn.exact_text(Fraction(_D29)) == _D29


@pytest.mark.parametrize(
    "literal", ["1e-10000", "1e-100000", "1e10000000", "1e5000", "9" * 5000]
)
def test_huge_literals_are_fast_and_not_recognized(literal, monkeypatch):
    conversions = []

    class CountingFraction(fn.Fraction):
        def __new__(cls, value):
            conversions.append(value)
            return super().__new__(cls, value)

    monkeypatch.setattr(fn, "Fraction", CountingFraction)
    constructs = S.floor_constructs(S.formula_parts(f"min(x, {literal})"), {})
    assert conversions == []
    assert [c.kind for c in constructs] == [_FNR]


def test_a_module_over_its_time_budget_reports_a_timeout(monkeypatch, tmp_path):
    monkeypatch.setattr(S, "MAX_CHECK_SECONDS", -1.0)
    with pytest.raises(S.SourceStatementTimeout):
        S.find_source_statement_issues(
            _module("max(0, a - b)", [_atom(STATED)]), source_texts=TEXTS
        )

    def over_budget(content, source_texts, **_kw):
        raise S.SourceStatementTimeout([_finding(FLOOR)], 1, 3)

    baseline = _ci(tmp_path / "a", monkeypatch, [])
    result = _ci(tmp_path / "b", monkeypatch, over_budget)
    assert (result.passed, result.issues) == (baseline.passed, baseline.issues)
    assert result.details["source_statement_report_error"].startswith("check-timeout")
    finding, timeout = result.details["source_statement_report"]
    assert finding["check"] == FLOOR
    assert timeout["category"] == S.CHECK_TIMEOUT_CATEGORY


@pytest.mark.parametrize(
    "fallback", ["z * x", "z / x", "-z * x", "x * z", "0 - z * x", "-0 * x"]
)
def test_a_zero_parameter_folds_in_a_fallback(fallback):
    zero = {"name": "z", "kind": "parameter", "versions": [{"formula": "0"}]}
    payload = _module(
        f"if household_eligible: amount else: {fallback}",
        [_atom(STATED)],
        extra_rules=[zero],
    )
    assert DEFAULT in _checks(payload)


@pytest.mark.parametrize(
    "formula",
    [
        "__axiom_tree_0__ + (if income < 500: income else: 500)",
        "__axiom_branch_0__ + (if income < 500: income else: 500)",
        "max(__axiom_tree_0__, (if a < b: a else: b))",
    ],
)
def test_formulas_using_internal_looking_names_do_not_collide(formula):
    constructs = S.floor_constructs(S.formula_parts(formula), {})
    origins = [c.origin for c in constructs]
    assert len(origins) == len(set(origins))
    assert len(constructs) == (2 if formula.startswith("max") else 1)
    _issues(_module(formula, [_atom(STATED)]))


@pytest.mark.parametrize(
    "formula", ["min([(if n > 8: 8 else: n)], 500)", "min(x << 1, 500)", "min(~x, 500)"]
)
def test_unsupported_syntax_is_reported_in_its_own_words(formula):
    constructs = S.floor_constructs(S.formula_parts(formula), {})
    assert [c.kind for c in constructs][:1] == [_FNR]
    _issues(_module(formula, [_atom(STATED)]))


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_conversion_never_raises_for_any_ast_class():
    from axiom_encode.harness import formula_nodes as fn

    def subclasses(base):
        found, stack = [], [base]
        while stack:
            cls = stack.pop()
            for sub in cls.__subclasses__():
                found.append(sub)
                stack.append(sub)
        return found

    a, b = ast.Name("a"), ast.Name("b")
    for op in subclasses(ast.operator):
        fn.from_ast(ast.BinOp(a, op(), b))
    for op in subclasses(ast.unaryop):
        fn.from_ast(ast.UnaryOp(op(), a))
    for op in subclasses(ast.cmpop):
        fn.from_ast(ast.Compare(a, [op()], [b]))
    for op in subclasses(ast.boolop):
        fn.from_ast(ast.BoolOp(op(), [a, b]))
    for node_class in subclasses(ast.expr):
        try:
            node = node_class()
        except TypeError:
            continue
        fn.from_ast(node)


def test_a_literal_with_a_huge_exponent_is_bounded_by_its_text():
    from axiom_encode.harness import formula_nodes as fn

    assert isinstance(fn.number("1e" + "0" * 5000 + "1"), fn.Other)
    assert fn.number("1e" + "0" * 5000 + "1").reason == "number-out-of-range"


def test_a_formula_beyond_the_input_limits_is_one_too_large_finding():
    from unittest.mock import patch

    for formula in (
        "min(" + ", ".join(f"x{i}" for i in range(6000)) + ")",
        "y + " + " + ".join(f"x{i}" for i in range(5000)),
    ):
        # The production path: the finder passes the formula text.
        with patch.object(S, "formula_tree", wraps=S.formula_tree) as parse:
            constructs = S.floor_constructs(formula, {})
        parse.assert_not_called()
        assert [c.kind for c in constructs] == [_FNR]
        assert "formula too large" in constructs[0].text


@pytest.mark.parametrize(
    "formula",
    [
        "min(" + ", ".join(f"x{i}" for i in range(32)) + ")",
        "max("
        + ", ".join(f"x{i}" for i in range(16))
        + ", "
        + ", ".join(f"-x{i}" for i in range(16))
        + ")",
        "y + " + " + ".join(f"max(0, x{i})" for i in range(150)),
        "(if a < b: a else: b)" + " + (if a < b: a else: b)" * 60,
    ],
)
def test_adversarial_formulas_under_the_limits_are_fast(formula, monkeypatch):
    visits = 0
    children = fn.children

    def counted(node):
        nonlocal visits
        visits += 1
        return children(node)

    monkeypatch.setattr(fn, "children", counted)
    assert len(formula) <= S.MAX_FORMULA_CHARS
    S.floor_constructs(S.formula_parts(formula), {})
    _issues(_module(formula, [_atom(STATED)]))
    # The floor pass and the whole module can each walk the tree several times.
    assert visits <= 6 * len(formula)


def test_the_deadline_also_covers_parameter_preprocessing(monkeypatch):
    monkeypatch.setattr(S, "MAX_CHECK_SECONDS", -1.0)
    zero = {"name": "z", "kind": "parameter", "versions": [{"formula": "0"}]}
    with pytest.raises(S.SourceStatementTimeout):
        S.find_source_statement_issues(
            _module("max(0, a)", [_atom(STATED)], extra_rules=[zero]),
            source_texts=TEXTS,
        )


def test_a_conditional_callee_never_leaks_a_placeholder():
    formula = "max(0, (if c: f else: g)(x))"
    constructs = S.floor_constructs(S.formula_parts(formula), {})
    # The conditional callee is an opaque part: one FNR with the original text.
    assert [(c.kind, c.text) for c in constructs] == [(_FNR, formula)]
    _issues(_module(formula, [_atom(STATED)]))


@pytest.mark.parametrize(
    ("variant", "literal", "quote"),
    [
        (
            "max(income - costs, -z)",
            "max(income - costs, 0)",
            STATING_QUOTES["zero-floor"],
        ),
        (
            "max(income - costs, 0 - z)",
            "max(income - costs, 0)",
            STATING_QUOTES["zero-floor"],
        ),
        ("min(x, -cap)", "min(x, -500)", "The adjustment shall not exceed -500."),
        ("min(x, 0 - cap)", "min(x, -500)", "The adjustment shall not exceed -500."),
        ("max(x, cap)", "max(x, 500)", STATING_QUOTES["constant-floor"]),
        ("min(x, cap - z)", "min(x, 500)", "The adjustment shall not exceed 500."),
        (
            "max(x, z - cap)",
            "max(x, -500)",
            "The adjustment shall not be less than -500.",
        ),
    ],
)
def test_signed_parameter_bounds_equal_their_literal_form(variant, literal, quote):
    # Review r13 item 3.
    extra = [
        {"name": "z", "kind": "parameter", "versions": [{"formula": "0"}]},
        {"name": "cap", "kind": "parameter", "versions": [{"formula": "500"}]},
    ]
    constants = {
        "z": __import__("fractions").Fraction(0),
        "cap": __import__("fractions").Fraction(500),
    }
    kinds = lambda f: [  # noqa: E731
        (c.kind, c.bound) for c in S.floor_constructs(S.formula_parts(f), constants)
    ]
    assert kinds(variant) == kinds(literal)
    for text in (variant, literal):
        for q in (quote, NEUTRAL_QUOTE):
            assert (
                FLOOR
                in _checks(_module(text, [_atom(q)], extra_rules=extra), _texts_with(q))
            ) is (q == NEUTRAL_QUOTE), (text, q)


@pytest.mark.parametrize(
    "formula",
    [
        "if household_eligible: amount else: 0 * (if status: x else: y)",
        "if household_eligible: amount else: false and (if status: x else: y)",
        "if household_eligible: amount else: 0 / (if status: x else: y)",
        "if not household_eligible: 0 * (if status: x else: y) else: amount",
    ],
)
def test_a_fallback_holding_a_conditional_is_still_folded(formula):
    # Review r13 item 4.
    assert DEFAULT in _checks(_module(formula, [_atom(STATED)]))


@pytest.mark.parametrize(
    ("formula", "kinds"),
    [
        ("[max(0, x)]", ["zero-floor"]),
        ("table[(max(0, x), 2)]", [_FNR]),
    ],
)
def test_bounds_inside_opaque_parts_are_discovered(formula, kinds):
    # Review r13 item 5.
    assert [c.kind for c in S.floor_constructs(S.formula_parts(formula), {})] == kinds


@pytest.mark.parametrize(
    "formula",
    [
        "max(0, f("
        + ", ".join("a" for _ in range(2_100))
        + "))",  # > MAX_FORMULA_NODES
        "min(" + ", ".join(f"x{i}" for i in range(33)) + ")",  # > MAX_BOUND_ARGUMENTS
    ],
)
def test_node_and_argument_limits_give_one_too_large_finding(formula):
    assert len(formula) <= S.MAX_FORMULA_CHARS
    constructs = S.floor_constructs(S.formula_parts(formula), {})
    assert [(c.kind, c.origin) for c in constructs] == [(_FNR, "too-large")]


def test_the_budget_is_spent_inside_the_walk():
    import time as _time

    with pytest.raises(S._OverBudget):
        S.floor_constructs(
            S.formula_parts("max(0, a)"),
            {},
            budget=S.WorkBudget(_time.monotonic() - 1),
        )
    with pytest.raises(S._OverBudget):
        S.floor_constructs(
            S.formula_parts("max(0, a)"), {}, budget=S.WorkBudget(None, module_units=1)
        )


def test_the_deadline_is_checked_for_a_rule_without_bounds(monkeypatch):
    monkeypatch.setattr(S, "MAX_MODULE_WORK", 30)
    # No bound-like node: only the per-rule and per-version spending can fire.
    with pytest.raises(S.SourceStatementTimeout):
        S.find_source_statement_issues(
            _module("a + b" + " + c" * 20, [_atom(STATED)]), source_texts=TEXTS
        )


def test_an_abs_pair_after_the_first_operand_is_found():
    constructs = S.floor_constructs(S.formula_parts("max(0, x, -x)"), {})
    assert [c.kind for c in constructs] == [_FNR]


def test_a_fallback_folds_structurally_before_the_literal_checks():
    formula = "if household_eligible: amount else: (false and (if s: x else: y)) + 0"
    assert DEFAULT in _checks(_module(formula, [_atom(STATED)]))


def test_nesting_beyond_the_recursion_limit_is_too_large_not_silent():
    # A left-deep sum under the node limit used to drop the bound at its
    # bottom when conversion hit the recursion limit.
    formula = "max(0, x) + " + " + ".join("a" for _ in range(990))
    assert len(formula) <= S.MAX_FORMULA_CHARS
    constructs = S.floor_constructs(S.formula_parts(formula), {})
    assert [(c.kind, c.origin) for c in constructs] == [(_FNR, "too-large")]


def test_the_character_limit_applies_to_a_formula_with_few_nodes():
    formula = "max(0, " + "a" * (S.MAX_FORMULA_CHARS + 1) + ")"
    constructs = S.floor_constructs(S.formula_parts(formula), {})
    assert [(c.kind, c.origin) for c in constructs] == [(_FNR, "too-large")]


# --- Review round 14 -------------------------------------------------------

#: For every ``ast`` expression class, a template that puts ``{P}`` in each
#: child field that can hold an expression (``NamedExpr.target`` cannot).
_FIELD_TEMPLATES = {
    ast.BoolOp: {"values": ["{P} and a", "a or {P}"]},
    ast.NamedExpr: {"value": ["(y := {P})"]},
    ast.BinOp: {"left": ["{P} + a"], "right": ["a * {P}"]},
    ast.UnaryOp: {"operand": ["-{P}", "not {P}"]},
    ast.Lambda: {
        "args": ["lambda y=({P}): y", "lambda *, k=({P}): k"],
        "body": ["lambda: {P}"],
    },
    ast.IfExp: {
        "test": ["a if {P} else b"],
        "body": ["{P} if c else b"],
        "orelse": ["a if c else {P}"],
    },
    ast.Dict: {"keys": ["{{{P}: a}}"], "values": ["{{a: {P}}}", "{{**{P}}}"]},
    ast.Set: {"elts": ["{{{P}}}"]},
    ast.ListComp: {
        "elt": ["[{P} for y in a]"],
        "generators": ["[y for y in {P}]", "[y for y in a if {P}]"],
    },
    ast.SetComp: {
        "elt": ["{{{P} for y in a}}"],
        "generators": ["{{y for y in {P}}}", "{{y for y in a if {P}}}"],
    },
    ast.DictComp: {
        "key": ["{{{P}: y for y in a}}"],
        "value": ["{{y: {P} for y in a}}"],
        "generators": ["{{y: y for y in {P}}}", "{{y: y for y in a if {P}}}"],
    },
    ast.GeneratorExp: {
        "elt": ["({P} for y in a)"],
        "generators": ["(y for y in {P})", "(y for y in a if {P})"],
    },
    ast.Await: {"value": ["await {P}"]},
    ast.Yield: {"value": ["(yield {P})"]},
    ast.YieldFrom: {"value": ["(yield from {P})"]},
    ast.Compare: {"left": ["{P} < a"], "comparators": ["a < {P}", "a < b <= {P}"]},
    ast.Call: {
        "func": ["({P})(a)"],
        "args": ["f({P})", "f(*{P})", "obj.f({P})"],
        "keywords": ["f(k={P})", "f(**{P})", "obj.f(limit={P})"],
    },
    ast.FormattedValue: {"value": ['f"{{{P}}}"'], "format_spec": ['f"{{a:{{{P}}}}}"']},
    ast.JoinedStr: {"values": ['f"x{{{P}}}y"']},
    ast.Constant: {},
    ast.Attribute: {"value": ["({P}).y"]},
    ast.Subscript: {"value": ["({P})[a]"], "slice": ["a[{P}]", "a[({P}, 2)]"]},
    ast.Starred: {"value": ["f(*{P})", "[*{P}]"]},
    ast.Name: {},
    ast.List: {"elts": ["[{P}]"]},
    ast.Tuple: {"elts": ["({P}, a)"]},
    ast.Slice: {"lower": ["a[{P}:b]"], "upper": ["a[b:{P}]"], "step": ["a[b:c:{P}]"]},
}
_NON_EXPRESSION_FIELDS = {"op", "ops", "ctx", "id", "attr", "conversion", "kind"}
_PROBES = {"call": "max(0, x)", "conditional": "(x if x < y else y)"}


def test_the_field_templates_cover_every_expression_class_and_field():
    assert set(_FIELD_TEMPLATES) == set(ast.expr.__subclasses__())
    for cls, fields in _FIELD_TEMPLATES.items():
        expected = set(cls._fields) - _NON_EXPRESSION_FIELDS
        if cls is ast.Constant:
            expected -= {"value"}  # a literal, not an expression
        if cls is ast.NamedExpr:
            expected -= {"target"}  # only a name can be assigned
        assert set(fields) == expected, cls.__name__


@pytest.mark.parametrize(
    ("template", "probe"),
    [
        (template, probe)
        for fields in _FIELD_TEMPLATES.values()
        for templates in fields.values()
        for template in templates
        for probe in _PROBES
    ],
)
def test_no_syntax_hides_a_bound(template, probe):
    # Review r14 item A: a min/max call or a conditional in any child field
    # of any expression class is discovered (or the formula is read by hand).
    source = template.format(P=_PROBES[probe])
    tree = fn.from_ast(ast.parse(source, mode="eval").body, source)
    kinds = (fn.Call,) if probe == "call" else (fn.If,)
    hidden = any(
        isinstance(n, fn.Other) and n.reason == fn.BOUND_HIDDEN for n in fn.walk(tree)
    )
    assert hidden or any(isinstance(n, kinds) for n in fn.walk(tree)), source
    assert not hidden, source  # every field is converted, the guard is a net
    assert S.floor_constructs(S.formula_parts(source), {}), source


def test_the_generic_walk_guard_catches_a_lost_bound(monkeypatch):
    monkeypatch.setattr(fn, "_tree_bound_count", lambda _tree: 0)
    S._unbudgeted_tree.cache_clear()
    constructs = S.floor_constructs(S.formula_parts("f(max(0, x))"), {})
    assert [(c.kind, c.origin) for c in constructs] == [(_FNR, "hidden")]


@pytest.mark.parametrize(
    "formula",
    [
        "(if c: f else: g)(limit=max(0, x))",
        "obj.f(limit=max(0, x))",
        "[x for x in range(max(0, n))]",
    ],
)
def test_bounds_behind_keywords_and_comprehensions_are_found(formula):
    # Review r14 item 1.
    constructs = S.floor_constructs(S.formula_parts(formula), {})
    assert [c.kind for c in constructs] == ["zero-floor"]
    q = "The allowance equals the computed household amount."
    assert FLOOR in _checks(_module(formula, [_atom(q)]), _texts_with(q))


def test_a_conditional_callee_prints_its_keyword_arguments():
    formula = "(if c: f else: g)(limit=max(0, x))"
    assert S.tree_text(S.formula_tree(formula)) == formula


@pytest.mark.parametrize("formula", ["max(*values)", "min(*(x, y))", "max(*[x, 0])"])
def test_starred_bound_calls_are_not_recognized(formula):
    # Review r14 item 2.
    constructs = S.floor_constructs(S.formula_parts(formula), {})
    assert [(c.kind, c.text) for c in constructs] == [(_FNR, formula)]


def _reviewer_selector_module(distinct=True):
    # Round 14's input. Since round 15 a repeated text is parsed once per
    # module, so the 24 identical versions finish without a timeout; the
    # distinct variant (other names in each version) is the timeout case.
    def formula(i):
        tag = f"v{i}_" if distinct else ""
        selector = " or ".join(f"{tag}a{j} < {tag}b{j}" for j in range(300))
        arm = " + ".join([f"{tag}x"] * 200)
        return f"if {selector}: {arm} else: {arm}"

    payload = _module(formula(0), [_atom(STATED)])
    payload["rules"][0]["versions"] = [
        {"effective_from": f"{2000 + i}-01-01", "formula": formula(i)}
        for i in range(24)
    ]
    return payload, TEXTS


def test_the_identical_selector_versions_finish_fast():
    import time as _time

    payload, texts = _reviewer_selector_module(distinct=False)
    timeouts: list[str] = []
    started = _time.monotonic()
    S.find_source_statement_issues(payload, source_texts=texts, timeouts=timeouts)
    assert _time.monotonic() - started < 2 * _CLOCK_SLACK


def _reviewer_atoms_module():
    sentence = "The allowance equals the computed household amount for each month. "
    source = (sentence * (988_048 // len(sentence) + 1))[:988_048]
    payload = _module("max(0, a - b)", [_atom(sentence.strip())] * 1_000, name="income")
    return payload, {UNIT: source}


@pytest.mark.parametrize("build", [_reviewer_selector_module, _reviewer_atoms_module])
def test_the_reviewer_slow_inputs_end_fast_with_a_timeout_entry(build):
    # Review r14 item B.
    import time as _time

    payload, texts = build()
    timeouts: list[str] = []
    started = _time.monotonic()
    issues = S.find_source_statement_issues(
        payload, source_texts=texts, timeouts=timeouts
    )
    assert _time.monotonic() - started < 2 * _CLOCK_SLACK
    assert issues == []
    assert len(timeouts) == 1
    assert timeouts[0].startswith(f"[{S.CHECK_TIMEOUT_CATEGORY}] Rule `")


def test_a_rule_timeout_lets_the_next_rule_be_checked():
    payload, texts = _reviewer_atoms_module()
    second = dict(payload["rules"][0], name="second")
    second["metadata"] = {"proof": {"atoms": [_atom(NEUTRAL_QUOTE)]}}
    payload["rules"].append(second)
    timeouts: list[str] = []
    issues = S.find_source_statement_issues(
        payload, source_texts={UNIT: NEUTRAL_QUOTE}, timeouts=timeouts
    )
    assert [t.split("`")[1] for t in timeouts] == ["income"]
    assert {i.subject.rule for i in issues} == {"second"}


def test_a_rule_timeout_is_a_report_entry_in_the_ci_step(monkeypatch, tmp_path):
    def one_timeout(content, source_texts, timeouts=None):
        timeouts.append(
            f"[{S.CHECK_TIMEOUT_CATEGORY}] Rule `rule_a` was not checked: x."
        )
        return []

    baseline = _ci(tmp_path / "a", monkeypatch, [])
    result = _ci(tmp_path / "b", monkeypatch, one_timeout)
    assert (result.passed, result.issues) == (baseline.passed, baseline.issues)
    (record,) = result.details["source_statement_report"]
    assert record["category"] == S.CHECK_TIMEOUT_CATEGORY


def test_the_evidence_work_per_rule_is_capped(monkeypatch):
    # Only the source characters scanned push the rule over its limit.
    monkeypatch.setattr(S, "MAX_RULE_EVIDENCE_WORK", 2 * len(STATED) + 50)
    timeouts: list[str] = []
    S.find_source_statement_issues(
        _module("max(0, a)", [_atom(STATED)]),
        source_texts={UNIT: STATED + " " + "x" * 200},
        timeouts=timeouts,
    )
    assert len(timeouts) == 1 and "evidence work budget" in timeouts[0]


def test_the_formula_work_per_rule_is_capped(monkeypatch):
    monkeypatch.setattr(S, "MAX_RULE_FORMULA_WORK", 10)
    timeouts: list[str] = []
    S.find_source_statement_issues(
        _module("max(0, a - b - c)", [_atom(STATED)]),
        source_texts=TEXTS,
        timeouts=timeouts,
    )
    assert len(timeouts) == 1 and "formula work budget" in timeouts[0]


def test_no_timeout_entry_when_every_check_is_off(monkeypatch):
    for name in (
        "EXCERPT_REQUIRED_MODE",
        "FLOOR_UNSTATED_MODE",
        "DEFAULT_UNSTATED_MODE",
    ):
        monkeypatch.setattr(S, name, S.MODE_OFF)
    payload, texts = _reviewer_atoms_module()
    timeouts: list[str] = []
    S.find_source_statement_issues(payload, source_texts=texts, timeouts=timeouts)
    assert timeouts == []


def test_many_distinct_atoms_against_a_large_source_end_with_a_timeout():
    import time as _time

    payload, texts = _reviewer_atoms_module()
    payload["rules"][0]["metadata"]["proof"]["atoms"] = [
        _atom(f"zz{i} is not printed in the source, quoted here.") for i in range(99)
    ]
    timeouts: list[str] = []
    started = _time.monotonic()
    S.find_source_statement_issues(payload, source_texts=texts, timeouts=timeouts)
    assert _time.monotonic() - started < 5 * _CLOCK_SLACK
    assert len(timeouts) == 1 and "evidence work budget" in timeouts[0]


def test_each_version_spends_formula_work(monkeypatch):
    # A too-large formula is not walked: only the per-version spending counts.
    monkeypatch.setattr(S, "MAX_RULE_FORMULA_WORK", 100)
    timeouts: list[str] = []
    S.find_source_statement_issues(
        _module("a + " * 6_000 + "a", [_atom(STATED)]),
        source_texts=TEXTS,
        timeouts=timeouts,
    )
    assert len(timeouts) == 1 and "formula work budget" in timeouts[0]


# --- Review round 15 -------------------------------------------------------


def _old_negated_before(clause, start):
    words = re.findall(r"[a-z']+", clause[:start])
    return any(
        word in S.NEGATORS or word.endswith("n't")
        for word in words[-S.NEGATION_WINDOW :]
    )


def test_the_linear_negation_lookup_equals_the_rescanning_one():
    import random

    rng = random.Random(15)
    vocabulary = ["not", "no", "isn't", "excess", "the", "may", "never", "a", "$5"]
    for _ in range(300):
        clause = " ".join(rng.choice(vocabulary) for _ in range(rng.randint(0, 12)))
        compiled = S._Clause(clause)
        for start in range(len(clause) + 1):
            assert compiled.negated_before(start) == _old_negated_before(clause, start)


def test_the_reviewer_wording_input_ends_fast_with_a_timeout():
    # Review r15: 198,029 characters of "not excess" ran 15.7 s.
    import time as _time

    text = "The allowance is " + "not excess " * 18000 + "in any case."
    payload = _module("max(0, x)", [_atom(text)], name="allowance")
    timeouts: list[str] = []
    started = _time.monotonic()
    S.find_source_statement_issues(
        payload, source_texts={UNIT: text}, timeouts=timeouts
    )
    assert _time.monotonic() - started < 1 * _CLOCK_SLACK
    assert len(timeouts) == 1 and "excerpt of 198,029 characters" in timeouts[0]


def test_a_maximal_admitted_negation_excerpt_is_fast():
    import time as _time

    text = ("The allowance is " + "not excess " * 18000)[: S.MAX_EXCERPT_CHARS]
    payload = _module("max(0, x)", [_atom(text)], name="allowance")
    timeouts: list[str] = []
    started = _time.monotonic()
    S.find_source_statement_issues(
        payload, source_texts={UNIT: text}, timeouts=timeouts
    )
    assert _time.monotonic() - started < 1 * _CLOCK_SLACK
    assert timeouts == []


def _trigger_phrases():
    """Every string of every module-level table of the checks: a new phrase
    list is picked up without a change here."""
    found: set[str] = set()

    def visit(value):
        if isinstance(value, str):
            found.add(value.lstrip("!"))
        elif isinstance(value, Mapping):
            for item in value.values():
                visit(item)
        elif isinstance(value, (tuple, list, set, frozenset)):
            for item in value:
                visit(item)

    for name, value in vars(S).items():
        if name.lstrip("_").isupper() and isinstance(
            value, (Mapping, tuple, list, set, frozenset)
        ):
            visit(value)
    return sorted(p for p in found if p.strip())


def _adversarial(size, *, negated):
    phrases = _trigger_phrases()
    base = " ".join(("not " + p) if negated else p for p in phrases)
    base += " $1,000 12.50 5 percent section 12 of this title 273.10 "
    return (base * (size // len(base) + 1))[:size]


def _rule_budget():
    budget = S.WorkBudget(None)
    budget.start_rule()
    return budget


def _text_function_cases():
    from fractions import Fraction as F

    cases = []
    for negated in (False, True):
        excerpt = _adversarial(S.MAX_EXCERPT_CHARS, negated=negated)
        source = _adversarial(S.MAX_ATOM_SOURCE_CHARS, negated=negated)
        formula = _adversarial(S.MAX_FORMULA_CHARS, negated=negated)
        tag = "negated" if negated else "plain"
        for construct in (*S.FLOOR_CONSTRUCTS, S.CONSTRUCT_FORM_NOT_RECOGNIZED):
            for bound in (None, F(1000), F(1, 20)):
                cases.append(
                    (
                        f"stating_phrase {construct} {bound} {tag}",
                        lambda e=excerpt, c=construct, b=bound: S.stating_phrase(
                            c, [e], bound=b
                        ),
                    )
                )
        for construct in (S.CONSTRUCT_ELSE_DEFAULT, S.CONSTRUCT_MATCH_DEFAULT):
            cases.append(
                (
                    f"default_is_stated {construct} {tag}",
                    lambda e=excerpt, c=construct: S.default_is_stated(
                        c, [e], frozenset(e.split())
                    ),
                )
            )
        cases += [
            (f"wording_clauses {tag}", lambda e=excerpt: S.wording_clauses([e])),
            (f"excerpt_fragments {tag}", lambda e=excerpt: S.excerpt_fragments(e)),
            (
                f"excerpt_is_long_enough {tag}",
                lambda e=excerpt: (
                    S.excerpt_is_long_enough(e),
                    S.excerpt_is_long_enough(e, contiguous=False),
                ),
            ),
            (
                f"excerpt_is_relevant {tag}",
                lambda e=excerpt, f=formula: S.excerpt_is_relevant(
                    e, name=e[:200], formula=f
                ),
            ),
            (f"_prints_number {tag}", lambda e=excerpt: S._prints_number(e, F(1, 3))),
            (f"_quote {tag}", lambda s=source: S._quote(s)),
            (
                f"excerpt_is_verbatim {tag}",
                lambda s=source, e=excerpt: S.excerpt_is_verbatim(
                    source_text=s,
                    excerpt=e.replace(" ", " ... "),
                    budget=_rule_budget(),
                ),
            ),
            (
                f"_text_cited_units {tag}",
                lambda s=source: (
                    S._text_cited_units("us/statute/26/1", s),
                    S._text_cited_units("us/regulation/7/273", s),
                ),
            ),
            (
                f"_condition_tokens {tag}",
                lambda f=formula: S._condition_tokens(f, {"not": f, "if": f}),
            ),
            (
                f"placeholder_prefix {tag}",
                lambda f=formula: S.placeholder_prefix(f, "x"),
            ),
            (f"formula_parts {tag}", lambda f=formula: S.formula_parts(f)),
        ]
    return cases


@pytest.mark.parametrize("case", _text_function_cases(), ids=lambda case: case[0])
def test_every_text_function_is_fast_on_its_own_trigger_words(case):
    # Review r15 item 5: maximal admitted size, built from the phrase tables.
    import time as _time

    _, run = case
    started = _time.monotonic()
    try:
        run()
    except S._RuleOverBudget:
        pass  # the function stopped on its budget, as designed
    assert _time.monotonic() - started < 1 * _CLOCK_SLACK


def test_the_trigger_phrases_come_from_every_table():
    phrases = set(_trigger_phrases())
    for table in S.STATING_PHRASES["en"].values():
        assert {p.lstrip("!") for p in table} <= phrases
    assert set(S._EN_OTHER_CASES) <= phrases and set(S.NEGATORS) <= phrases


def test_a_placeholder_prefix_run_is_found_in_one_pass():
    prefix = f"{S.INTERNAL_PREFIX}tree_"
    formula = prefix + "x_" * 5000 + " + " + prefix
    assert S.placeholder_prefix(formula, "tree") == prefix + "x_" * 5001
    assert S.placeholder_prefix("a + b", "tree") == prefix


def test_the_deadline_is_checked_when_a_rule_completes(monkeypatch):
    def over(self):
        raise S._OverBudget

    monkeypatch.setattr(S.WorkBudget, "check", over)
    with pytest.raises(S.SourceStatementTimeout):
        S.find_source_statement_issues(
            _module("a + b", [_atom(STATED)]), source_texts=TEXTS
        )


def test_the_cited_source_per_atom_is_capped(monkeypatch):
    monkeypatch.setattr(S, "MAX_ATOM_SOURCE_CHARS", len(STATED))
    other = UNIT + "/a"
    timeouts: list[str] = []
    S.find_source_statement_issues(
        _module("max(0, a)", [_atom(STATED, citation=other)]),
        source_texts={other: STATED + " more text"},
        timeouts=timeouts,
    )
    assert len(timeouts) == 1 and "cited source of" in timeouts[0]


def test_every_parser_call_goes_through_a_budget_wrapper():
    source = inspect.getsource(S)
    calls = re.findall(r"\bsc\.(\w+)\(", source)
    assert sorted(set(calls)) == sorted(
        {
            "_parse_formula_expression",
            "_first_formula_branch_node",
            "_formula_branch_spans_expression",
            "_source_gate_semantic_tokens",
        }
    )
    assert len(calls) == 4  # one call each, inside its wrapper


def test_parsing_spends_from_the_rule_budget(monkeypatch):
    monkeypatch.setattr(S, "MAX_RULE_FORMULA_WORK", 500)
    timeouts: list[str] = []
    S.find_source_statement_issues(
        _module("if a: " * 30 + "x" + " else: 0" * 30, [_atom(STATED)]),
        source_texts=TEXTS,
        timeouts=timeouts,
    )
    assert len(timeouts) == 1 and "formula work budget" in timeouts[0]


def test_a_module_unit_text_over_the_limit_ends_the_module(monkeypatch):
    monkeypatch.setattr(S, "MAX_ATOM_SOURCE_CHARS", 5)
    with pytest.raises(S.SourceStatementTimeout):
        S.find_source_statement_issues(
            _module("max(0, a)", [_atom(STATED)]), source_texts=TEXTS
        )


def test_the_admissibility_lookup_equals_the_scan_over_units():
    import random

    def scan(path, units, unit):
        path = path.strip().strip("/")
        if unit and (unit.strip("/") + "/").startswith(path + "/"):
            return True
        return any(path == o or path.startswith(o + "/") for o in units)

    rng = random.Random(15)
    segments = ["us", "statute", "7", "2014", "a", "1", ""]
    for _ in range(5000):

        def make():
            return "/".join(rng.choice(segments) for _ in range(rng.randint(0, 5)))

        units = frozenset(make() for _ in range(rng.randint(0, 4)))
        path, unit = rng.choice([make(), "/x/"]), rng.choice([None, make()])
        assert scan(path, units, unit) == S._admissible(path, units, unit)


def test_many_cited_units_do_not_slow_the_admissibility_check():
    class Units(Set):
        # Not a frozenset: a copy of one reads its units without __iter__.
        def __init__(self, units):
            self.units, self.visits = frozenset(units), 0

        def __iter__(self):
            for unit in self.units:
                self.visits += 1
                yield unit

        def __contains__(self, unit):
            self.visits += 1
            return unit in self.units

        def __len__(self):
            return len(self.units)

    path = "us/regulation/7/273/10/a"
    for size in (100, 400_000):
        units = Units(f"us/regulation/7/{i}/{i}" for i in range(size))
        assert not S._admissible(path, units, "us/regulation/7/273/10")
        assert units.visits <= len(path.split("/"))


def test_wording_spends_per_clause_scan_and_per_match():
    text = "The allowance is " + "not excess " * 40 + "in any case."
    clauses = S.wording_clauses([text])
    budget = _rule_budget()
    before = budget.evidence_left
    S.stating_phrase("zero-floor", [text], budget=budget, clauses=clauses)
    spent = before - budget.evidence_left
    scans = matches = 0
    for lists in S._PHRASE_PATTERNS.values():
        for _, _, pattern in lists.get("zero-floor", ()):
            for clause in clauses:
                scans += 1 + len(clause.text)
                matches += sum(1 for _ in pattern.finditer(clause.text))
    assert matches > 0
    assert spent == scans + matches


def test_a_repeated_parse_is_served_once_and_spent_once():
    budget = _rule_budget()
    token = S._ACTIVE_BUDGET.set(budget)
    try:
        before = budget.formula_left
        first = S._parse_expression("a + b * c")
        second = S._parse_expression("a + b * c")
    finally:
        S._ACTIVE_BUDGET.reset(token)
    assert first is second
    assert before - budget.formula_left == 1 + len("a + b * c")


def test_quote_reads_only_the_words_it_keeps():
    import time as _time

    text = "word " * 1_000_000
    started = _time.monotonic()
    quoted = S._quote(text)
    assert _time.monotonic() - started < 0.05 * _CLOCK_SLACK
    assert quoted == re.sub(r"\s+", " ", text).strip()[:159] + "…"
    assert S._quote("  a \n b  ") == "a b"


def test_a_bound_as_the_value_of_a_lookup_is_not_an_index_clamp():
    constructs = S.floor_constructs(S.formula_parts("max(a, b)[0]"), {})
    assert [c.kind for c in constructs] == ["greater-of"]


def test_the_folder_folds_each_node_once(monkeypatch):
    counted = []
    original = fn._fold_one
    monkeypatch.setattr(fn, "_fold_one", lambda n: counted.append(1) or original(n))
    formula = "(" * 120 + "x" + " if a < x else a)" * 120
    tree = S.formula_tree(formula)
    nodes = sum(1 for _ in fn.walk(tree))
    S.bound_like_nodes(tree)
    assert len(counted) <= 2 * nodes


def test_structural_keys_ignore_the_lexeme():
    folder = fn.Folder()
    assert folder.same(S.formula_tree("1.0"), S.formula_tree("1"))
    assert not folder.same(S.formula_tree("1"), S.formula_tree("2"))


# --- Review round 16 -------------------------------------------------------


def test_the_near_match_quote_authentication_is_fast():
    # Review r16 item 1: 150,000 rejected occurrences took about 20 s.
    import time as _time

    excerpt = "The allowance is payable"
    source = (excerpt + "x ") * 150_000
    payload = _module("max(0, income)", [_atom(excerpt)], name="allowance")
    timeouts: list[str] = []
    started = _time.monotonic()
    S.find_source_statement_issues(
        payload, source_texts={UNIT: source}, timeouts=timeouts
    )
    assert _time.monotonic() - started < 1 * _CLOCK_SLACK
    assert len(timeouts) == 1 and "allowance" in timeouts[0]


def test_quote_authentication_decides_as_the_proof_validator():
    import random

    from axiom_encode.harness.proof_validator import (
        PROOF_EVIDENCE_SEGMENT_SEPARATOR,
        _source_contains_proof_evidence,
    )

    rng = random.Random(16)
    pieces = [
        "The",
        "allowance",
        "is",
        "$",
        "1",
        "500",
        ",",
        ".",
        "(",
        ")",
        "-",
        "\u2212",
        " ",
        "  ",
        "\n",
        "\n\n",
        "x",
        "a1",
        "_",
        "%",
        "\u200e",
        "\u05d0",
        "\u05be",
        "\u05d1",
        "3",
        "+",
        "/",
        ":",
        PROOF_EVIDENCE_SEGMENT_SEPARATOR,
    ]
    for _ in range(4_000):
        source = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 30)))
        if rng.random() < 0.5 and source:
            start = rng.randrange(len(source))
            evidence = source[start : start + rng.randint(1, 12)]
        else:
            evidence = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 5)))
        assert S.evidence_in_source(
            source_text=source, evidence_text=evidence
        ) == _source_contains_proof_evidence(
            source_text=source, evidence_text=evidence
        ), (source, evidence)


def test_occurrences_examined_are_capped(monkeypatch):
    monkeypatch.setattr(S, "MAX_EVIDENCE_OCCURRENCES", 3)
    budget = _rule_budget()
    with pytest.raises(S._RuleOverBudget):
        S.evidence_in_source(source_text="ab" * 10, evidence_text="a", budget=budget)


def _with_operand(formula, operand):
    return re.sub(r"\b(x|a|b|n)\b", lambda _m: operand, formula)


_CONDITIONAL_OPERANDS = [
    "(if married: joint_income else: single_income)",
    "(match m:\n  true => joint_income\n  _ => single_income)",
]


def test_check_3_never_reads_the_fallback_of_an_elementary_bound():
    # Review r16 item 2: over the whole recognized matrix, also with
    # conditional- and match-valued operands.
    examined = 0
    for kind, forms in RECOGNIZED_FORMS.items():
        if kind == "zero-default":
            continue
        for form in forms:
            for formula in [
                form,
                *(_with_operand(form, op) for op in _CONDITIONAL_OPERANDS),
            ]:
                tree = S.formula_tree(formula)
                assert tree is not None, formula
                if (
                    not isinstance(tree, fn.If)
                    or S._tree_elementary_bound(tree) is None
                ):
                    continue
                examined += 1
                fallback = f"else: {S.tree_text(tree.orelse)}"
                assert fallback not in [
                    c.text for c in S.default_constructs(formula)
                ], formula
    assert examined >= 30


def test_a_conditional_zero_floor_is_not_also_a_default():
    formula = (
        "if (if married: joint_income else: single_income) > 0: "
        "(if married: joint_income else: single_income) else: 0"
    )
    q = "The allowance is the greater of zero and the applicable income."
    assert S.default_constructs(formula) == ()
    assert _checks(_module(formula, [_atom(q)]), _texts_with(q)) == []


def test_check_3_uses_no_placeholder():
    source = inspect.getsource(S._default_constructs) + inspect.getsource(
        S.default_constructs
    )
    for internal in (".branches", ".original(", ".placeholders", "formula_parts("):
        assert internal not in source


def test_parser_exhaustion_is_one_too_large_finding_and_the_next_rule_runs():
    # Review r16 item 3.
    formula = "max(0, " + "+" * 6000 + "income)"
    nxt = {**_module("max(0, a)", [_atom(NEUTRAL_QUOTE)])["rules"][0], "name": "next"}
    payload = _module(formula, [_atom(STATED)], extra_rules=[nxt])
    issues = S.find_source_statement_issues(payload, source_texts=TEXTS)
    floor = [i for i in issues if i.check == FLOOR]
    assert {i.subject.rule for i in floor} == {"rule_a", "next"}
    (too_large,) = [i for i in floor if i.subject.rule == "rule_a"]
    assert "formula too large" in too_large.found


def test_parser_exhaustion_in_refuse_mode_does_not_raise(monkeypatch):
    monkeypatch.setattr(S, "FLOOR_UNSTATED_MODE", S.MODE_REFUSE)
    formula = "max(0, " + "+" * 6000 + "income)"
    S.find_source_statement_issues(
        _module(formula, [_atom(STATED)]), source_texts=TEXTS
    )


def test_a_parser_failure_inside_the_parse_is_caught(monkeypatch):
    def overflow(_text):
        raise MemoryError("Parser stack overflowed")

    monkeypatch.setattr(S.sc, "_parse_formula_expression", overflow)
    S._unbudgeted_tree.cache_clear()
    constructs = S.floor_constructs("max(0, parser_failure_probe)", {})
    assert [(c.kind, c.origin) for c in constructs] == [(_FNR, "too-large")]


_PATHOLOGICAL = [
    "max(0, " + "+" * 6000 + "income)",
    "max(0, " + "-" * 19_000 + "x)",
    "max(0, " + "not " * 4000 + "x)",
    "max(0, " + "~" * 6000 + "x)",
    "max(0, " + "- " * 9000 + "x)",
    "(" * 5000 + "x" + ")" * 5000,
    "max(0, " + "(" * 199 + "x" + ")" * 199 + ")",
    "max(0, " + "[" * 3000 + "x" + "]" * 3000 + ")",
    "max(0, a" + ".b" * 9000 + ")",
    "max(0, a" + "[0]" * 4000 + ")",
    "max(0, a" + "(0)" * 4000 + ")",
    "max(0, " + "x ** " * 3000 + "x)",
    "max(0, " + "1" * 19_000 + ")",
    "max(0, 1e" + "9" * 5000 + ")",
    "max(0, " + " if c else ".join(["x"] * 1500) + ")",
    "max(0, " + "lambda: " * 2000 + "x)",
    "max(0, " + "x and " * 3000 + "x)",
    "max(0, " + "x < " * 4000 + "x)",
    "max(0, f" + "(" * 199 + ")" * 199 + ")",
    "if " * 3000 + "x",
    "max(0, x" + ", x" * 6000 + ")",
    "max(0, '" + "\\\\" * 5000 + "')",
    "max(0, " + "{" * 3000 + "}" * 3000 + ")",
]


@pytest.mark.parametrize("formula", _PATHOLOGICAL, ids=range(len(_PATHOLOGICAL)))
def test_pathological_formulas_never_raise_and_are_fast(formula):
    import time as _time

    assert len(formula) < S.MAX_FORMULA_CHARS
    payload = _module(formula, [_atom(STATED)])
    started = _time.monotonic()
    timeouts: list[str] = []
    S.find_source_statement_issues(payload, source_texts=TEXTS, timeouts=timeouts)
    S.floor_constructs(formula, {})
    S.default_constructs(formula)
    assert _time.monotonic() - started < 1 * _CLOCK_SLACK


def test_the_cached_segment_equals_get_source_segment():
    import random

    rng = random.Random(16)
    pieces = ["a", "b1", " + ", "(", ")", "\n", "é", "א", " * ", "2", "\t"]
    checked = 0
    for _ in range(2_000):
        source = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 20)))
        try:
            tree = ast.parse(source, mode="eval")
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.expr):
                checked += 1
                assert fn._segment(source, node) == ast.get_source_segment(source, node)
    assert checked > 100


def test_the_nesting_pre_check_limits():
    assert not S._too_deep("(" * S.MAX_BRACKET_DEPTH + "x" + ")" * S.MAX_BRACKET_DEPTH)
    assert S._too_deep("(" * (S.MAX_BRACKET_DEPTH + 1) + "x")
    assert not S._too_deep("-" * S.MAX_OPERATOR_RUN + "x")
    assert S._too_deep("- " * (S.MAX_OPERATOR_RUN + 1) + "x")
    assert S._too_deep("not " * (S.MAX_OPERATOR_RUN + 1) + "x")


def test_a_conditional_without_else_has_no_default():
    assert S.default_constructs("if a: 1 elif b: 2") == ()
    assert [c.kind for c in S.default_constructs("if a: 1 else: None")] == [
        "else-default"
    ]


def test_a_chain_default_names_every_test_of_the_chain():
    (construct,) = S.default_constructs("if a > 1: x elif b: y else: 0")
    assert construct.condition_text == "a > 1 b"


def test_a_negated_head_of_a_chain_is_a_default():
    formula = "if not covered: 0 else: if tier_one: a else: b"
    assert [c.text for c in S.default_constructs(formula)] == ["if not covered: 0"]


def test_an_unreadable_parameter_formula_computes():
    assert S._formula_computes("+" * 6000 + "x") is True


def test_the_maqaf_form_of_an_excerpt_is_authenticated():
    from axiom_encode.harness.proof_validator import _source_contains_proof_evidence

    source, evidence = "ל־ 1 שקל", "ל־1 שקל"
    assert _source_contains_proof_evidence(source_text=source, evidence_text=evidence)
    assert S.evidence_in_source(source_text=source, evidence_text=evidence)


@pytest.mark.parametrize(
    ("source", "evidence"),
    [
        ("The rate is 5 per cent of income", "The rate is 5"),
        ("The rate is 5 percentage points", "rate is 5"),
        ("Pay $" + "." * 300 + " 5 bps", "5"),
        ("total 12" + " " * 200 + "345 more", "12"),
        ("(" + " " * 90 + "$500" + " " * 90 + ")", "$500"),
        ("x 1" + "-" * 120 + "5 y", "5 y"),
        (
            "The 3 allowance is paid. 7 The allowance is paid monthly",
            "The allowance is paid monthly",
        ),
    ],
)
def test_the_context_window_keeps_long_suffixes_and_runs(source, evidence):
    from axiom_encode.harness.proof_validator import _source_contains_proof_evidence

    assert S.evidence_in_source(
        source_text=source, evidence_text=evidence
    ) == _source_contains_proof_evidence(source_text=source, evidence_text=evidence)


def test_a_long_context_run_ends_the_rule():
    with pytest.raises(S._RuleOverBudget):
        S.evidence_in_source(
            source_text="$" * (S.MAX_CONTEXT_RUN + 10) + "5 a",
            evidence_text="5 a",
            budget=_rule_budget(),
        )


def test_each_occurrence_spends_its_window(monkeypatch):
    monkeypatch.setattr(S, "MAX_RULE_EVIDENCE_WORK", 10_000)
    with pytest.raises(S._RuleOverBudget):
        S.evidence_in_source(
            source_text="ab " * 300, evidence_text="a", budget=_rule_budget()
        )


def test_the_tree_is_built_once_per_module_and_text():
    budget = _rule_budget()
    token = S._ACTIVE_BUDGET.set(budget)
    try:
        first = S.formula_tree("max(0, tree_once_probe)")
        spent = budget.formula_left
        second = S.formula_tree("max(0, tree_once_probe)")
    finally:
        S._ACTIVE_BUDGET.reset(token)
    assert first is second and budget.formula_left == spent


@pytest.mark.parametrize(
    "unit",
    ["א־ ", "אאא־", " א־א־", "־ "],
)
def test_maqaf_sources_of_maximal_size_are_fast(unit):
    import time as _time

    source = (unit * (S.MAX_ATOM_SOURCE_CHARS // len(unit) + 1))[
        : S.MAX_ATOM_SOURCE_CHARS
    ]
    started = _time.monotonic()
    try:
        S.evidence_in_source(
            source_text=source,
            evidence_text="ב־1 ג",
            budget=_rule_budget(),
        )
    except S._RuleOverBudget:
        pass
    assert _time.monotonic() - started < 1 * _CLOCK_SLACK


def test_a_branch_without_else_has_no_default():
    from types import SimpleNamespace

    branch = SimpleNamespace(kind="if", selectors=["eligible"], choices=["1"])
    tree = S._branch_tree(branch, S.placeholder_prefix("", "tree"), [0], 0)
    assert tree.orelse is S._NO_ELSE
    assert S._default_constructs(list(fn.walk(tree)), {}, None) == ()


def test_a_negated_inner_link_of_a_chain_is_a_default():
    formula = "if covered: amount else: if not eligible: 0 else: other"
    assert [c.text for c in S.default_constructs(formula)] == ["if not eligible: 0"]


def test_the_maqaf_pass_is_weighted_in_the_budget(monkeypatch):
    # Weighted: 3M (scan) + 12M (collapse) + 24M (maqaf) > 30M; unweighted
    # the three passes would spend 9M.
    monkeypatch.setattr(S, "MAX_RULE_EVIDENCE_WORK", 30_000_000)
    source = "א־ " * 1_000_000  # 3,000,000 characters
    with pytest.raises(S._RuleOverBudget):
        S.evidence_in_source(
            source_text=source, evidence_text="ב־1", budget=_rule_budget()
        )


def test_a_segment_is_normalised_once_and_spent_at_its_weight():
    source = "The allowance is paid monthly to the household. " * 2_000
    budget = _rule_budget()
    spent = []
    for _ in range(2):
        before = budget.evidence_left
        S.evidence_in_source(source_text=source, evidence_text="zz qq", budget=budget)
        spent.append(before - budget.evidence_left)
    weight = S.COLLAPSE_UNITS_PER_CHARACTER * len(source)
    assert spent[0] >= weight
    assert spent[0] - spent[1] == 1 + weight


def test_attribute_names_distinguish_operands():
    # Reviews r13-r15 suggestion: an erased attribute name must not make two
    # different attributes equal.
    constructs = S.floor_constructs("if item.income < 500: item.costs else: 500", {})
    assert [c.kind for c in constructs] == [_FNR]
    assert not fn.Folder().same(
        S.formula_tree("item.income"), S.formula_tree("item.costs")
    )
