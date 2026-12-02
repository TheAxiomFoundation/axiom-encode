"""The oracle gate's decision: a recorded finding explains a difference, or the landing is refused."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml

from axiom_encode import checks
from axiom_encode import oracle_findings as of
from axiom_encode.oracle_findings import (
    CandidateIdentity,
    Comparison,
    Explained,
    FindingOrigin,
    FindingsProvenance,
    ObservedDifference,
    PrivateDataError,
    Tolerance,
    Unexplained,
    counterpart_issue_draft,
    disposition,
    draft_finding_entry,
    finding_record,
    gate_issues,
    load_counterpart_registry,
    stale_findings,
)

FIXTURES = Path(__file__).parent / "fixtures" / "axiom_mappings"
REGISTRY = load_counterpart_registry()
VA = "us-va:statutes/58.1/58/1-339/8#federal_eitc_refundable_credit_rate"
VA_PATH = "gov.states.va.tax.income.credits.eitc.match.refundable"
PE_ISSUE = "https://github.com/PolicyEngine/policyengine-us/issues/1"
OUR_ISSUE = "https://github.com/TheAxiomFoundation/rulespec-us/issues/1396"


def diff(**overrides) -> ObservedDifference:
    values = dict(
        counterpart="policyengine-us",
        legal_id=VA,
        variable=VA_PATH,
        kind="parameter",
        period="2025",
        ours=0.15,
        theirs=0.2,
        counterpart_version="2.157.1",
        tolerance=Tolerance(absolute=1e-9),
        base_ours=0.15,
    )
    values.update(overrides)
    return ObservedDifference(**values)


def finding(**overrides) -> dict:
    entry = {
        "program": "us-va",
        "variable": VA_PATH,
        "counterpart": "policyengine",
        "cause": "counterpart-differs-from-law",
        "kind": "parameter",
        "issue": PE_ISSUE,
        "note": "n",
        "evidence": {
            "report": "r",
            "axiom_ids": [VA],
            "observed": {
                "axiom": 0.15,
                "counterpart": 0.2,
                "from": "2025-01-01",
                "to": None,
            },
        },
    }
    for key, value in overrides.items():
        if value is None:
            entry.pop(key, None)
        else:
            entry[key] = value
    return entry


def observed(**changes) -> dict:
    base = {"axiom": 0.15, "counterpart": 0.2, "from": "2025-01-01", "to": None}
    base.update(changes)
    return {"report": "r", "axiom_ids": [VA], "observed": base}


PIN = "a" * 40


def provenance_for(findings, *, author="finding-author", pin=PIN, on_main=True):
    return FindingsProvenance(
        pin=pin,
        pin_on_protected_main=on_main,
        origins={
            of.finding_key(entry): FindingOrigin("c" * 40, frozenset({author}))
            for entry in findings
        },
    )


CANDIDATE = CandidateIdentity(PIN, frozenset({"candidate-author"}))


def decide(difference=None, findings=None, **kwargs):
    findings = [finding()] if findings is None else findings
    kwargs.setdefault("provenance", provenance_for(findings))
    kwargs.setdefault("candidate", CANDIDATE)
    return disposition(
        difference or diff(),
        findings,
        counterpart_registry=REGISTRY,
        **kwargs,
    )


# ---------------------------------------------------------------- registry


def test_registry_is_closed_and_policyengine_us_files_upstream():
    assert REGISTRY["policyengine-us"].repository == "PolicyEngine/policyengine-us"
    assert REGISTRY["policyengine-us"].mappings_counterpart == "policyengine"
    assert REGISTRY["taxsim"].repository is None
    assert REGISTRY["taxsim"].mappings_counterpart == "taxsim"
    for key, counterpart in REGISTRY.items():
        assert counterpart.mappings_counterpart in {
            "policyengine",
            "taxsim",
            "other",
        }, key
        if counterpart.dashboard_ledger:
            assert counterpart.dashboard_ledger.startswith("axiom_oracles/data/")
    assert [k for k, c in REGISTRY.items() if c.encode_gate] == ["policyengine-us"]


# ---------------------------------------------------------------- decision table


def test_explained_counterpart_wrong_with_upstream_issue():
    decision = decide()
    assert isinstance(decision, Explained)


@pytest.mark.parametrize(
    ("difference", "findings", "kwargs", "reason"),
    [
        (diff(counterpart="nobody"), None, {}, "counterpart-unknown"),
        (None, [], {}, "no-finding"),
        (None, [finding(variable="gov.other")], {}, "no-finding"),
        (None, [finding(counterpart="taxsim")], {}, "no-finding"),
        (None, [finding(kind="variable")], {}, "no-finding"),
        (None, [finding(), finding(note="twice")], {}, "identity-ambiguous"),
        (None, [finding(cause="unclassified")], {}, "cause-unclassified"),
        (None, [finding(cause="")], {}, "cause-unclassified"),
        (None, [finding(cause="pe-is-wrong")], {}, "cause-unknown"),
        (
            None,
            [finding(cause="new-cause")],
            {"taxonomy_causes": {"new-cause"}},
            "cause-without-evidence-rule",
        ),
        (None, [finding(issue=None)], {}, "evidence-missing"),
        (
            None,
            [finding(issue="https://github.com/PolicyEngine/policyengine-uk/issues/9")],
            {},
            "evidence-wrong-repository",
        ),
        (
            None,
            [
                finding(
                    issue=None,
                    evidence={
                        **observed(),
                        "dashboard_record": "oracles-ledger:axiom_oracles/data/ghamod_issues.json#a-b",
                    },
                )
            ],
            {},
            "evidence-dashboard-not-allowed",
        ),
        (None, [finding(issue="see the PE repo")], {}, "evidence-unresolvable"),
        (None, None, {"issue_states": {PE_ISSUE: "missing"}}, "evidence-unresolvable"),
        (None, None, {"issue_states": {PE_ISSUE: "closed"}}, "finding-stale"),
        (
            None,
            [
                finding(
                    evidence={
                        "report": "r",
                        "axiom_ids": [VA],
                        "observed": {**observed()["observed"], "fixed_in": "2.157.0"},
                    }
                )
            ],
            {},
            "finding-stale",
        ),
        (
            None,
            [finding(evidence={"report": "r", "axiom_ids": [VA]})],
            {},
            "finding-unbounded",
        ),
        (diff(theirs=0.25), None, {}, "outside-values"),
        (diff(ours=0.1, base_ours=0.1), None, {}, "outside-values"),
        (diff(period="2024"), None, {}, "outside-period"),
        (None, [finding(evidence=observed(to="2025-06-30"))], {}, "outside-period"),
        (
            None,
            [
                finding(
                    evidence={
                        "report": "r",
                        "axiom_ids": [VA],
                        "observed": {
                            **observed()["observed"],
                            "counterpart_versions": {"from": "2.158.0"},
                        },
                    }
                )
            ],
            {},
            "outside-version-window",
        ),
        (
            diff(counterpart_version="main"),
            [
                finding(
                    evidence={
                        "report": "r",
                        "axiom_ids": [VA],
                        "observed": {**observed()["observed"], "fixed_in": "3.0.0"},
                    }
                )
            ],
            {},
            "counterpart-version-unknown",
        ),
    ],
)
def test_every_refusal_reason(difference, findings, kwargs, reason):
    decision = decide(difference, findings, **kwargs)
    assert isinstance(decision, Unexplained), decision
    assert decision.reason == reason, decision


def test_reason_list_is_closed_and_fully_exercised():
    with pytest.raises(ValueError):
        Unexplained("because")
    assert len(of.REASONS) == len(set(of.REASONS))


# ---------------------------------------------------------------- identity


def test_identity_by_legal_id_ignores_program():
    assert isinstance(decide(findings=[finding(program="snap")]), Explained)


def test_finding_with_legal_ids_does_not_explain_another_output():
    other = diff(
        legal_id="us-va:statutes/58.1/58/1-339/8#federal_eitc_nonrefundable_credit_rate"
    )
    assert decide(other).reason == "no-finding"


def test_identity_by_program_when_the_finding_names_no_legal_id():
    bare = finding(evidence={"report": "r", "observed": observed()["observed"]})
    assert isinstance(decide(diff(program="us-va"), [bare]), Explained)
    assert decide(diff(program=None), [bare]).reason == "no-finding"
    assert decide(diff(program="us-ri"), [bare]).reason == "no-finding"


def test_other_counterpart_needs_its_own_id():
    gha = diff(counterpart="ghamod", variable="tin_s", kind="variable")
    record = "oracles-ledger:axiom_oracles/data/ghamod_issues.json#ghamod-x"
    good = finding(
        counterpart="other",
        variable="tin_s",
        kind=None,
        issue=None,
        evidence={**observed(), "counterpart_id": "ghamod", "dashboard_record": record},
    )
    assert isinstance(decide(gha, [good]), Explained)
    wrong_id = finding(
        counterpart="other",
        variable="tin_s",
        kind=None,
        issue=None,
        evidence={**observed(), "counterpart_id": "etmod", "dashboard_record": record},
    )
    assert decide(gha, [wrong_id]).reason == "no-finding"


# ---------------------------------------------------------------- evidence per cause


def test_no_repository_counterpart_needs_a_ledger_record_of_its_own_ledger():
    gha = diff(counterpart="ghamod", variable="tin_s", kind="variable")
    base = dict(counterpart="other", variable="tin_s", kind=None)
    no_record = finding(
        **base, issue=None, evidence={**observed(), "counterpart_id": "ghamod"}
    )
    assert decide(gha, [no_record]).reason == "evidence-missing"
    other_ledger = finding(
        **base,
        issue=None,
        evidence={
            **observed(),
            "counterpart_id": "ghamod",
            "dashboard_record": "oracles-ledger:axiom_oracles/data/etmod_issues.json#x",
        },
    )
    assert decide(gha, [other_ledger]).reason == "evidence-dashboard-unknown-ledger"
    taxsim = diff(counterpart="taxsim", variable="siitax", kind="variable")
    no_ledger = finding(
        counterpart="taxsim",
        variable="siitax",
        kind=None,
        issue=None,
        evidence={
            **observed(),
            "dashboard_record": "oracles-ledger:axiom_oracles/data/taxsim_issues.json#x",
        },
    )
    assert decide(taxsim, [no_ledger]).reason == "evidence-dashboard-unknown-ledger"


def test_axiom_encoding_wrong_needs_our_rules_issue():
    ours = finding(cause="axiom-encoding-wrong", issue=OUR_ISSUE)
    assert isinstance(decide(findings=[ours]), Explained)
    state_repo = finding(
        cause="axiom-encoding-wrong",
        issue="https://github.com/TheAxiomFoundation/rulespec-us-va/issues/3",
    )
    assert isinstance(decide(findings=[state_repo]), Explained)
    other_state = finding(
        cause="axiom-encoding-wrong",
        issue="https://github.com/TheAxiomFoundation/rulespec-us-tn/issues/3",
    )
    assert decide(findings=[other_state]).reason == "evidence-wrong-repository"
    pe_link = finding(cause="axiom-encoding-wrong", issue=PE_ISSUE)
    assert decide(findings=[pe_link]).reason == "evidence-wrong-repository"


def test_mapping_wrong_needs_a_mappings_issue_and_convention_a_note():
    mapping = finding(
        cause="mapping-wrong",
        issue="https://github.com/TheAxiomFoundation/axiom-mappings/issues/2",
    )
    assert isinstance(decide(findings=[mapping]), Explained)
    assert (
        decide(findings=[finding(cause="mapping-wrong")]).reason
        == "evidence-wrong-repository"
    )
    assert isinstance(
        decide(findings=[finding(cause="convention", issue=None)]), Explained
    )
    assert (
        decide(findings=[finding(cause="convention", issue=None, note=" ")]).reason
        == "evidence-missing"
    )


def test_max_abs_diff_bounds_a_finding_without_values():
    bounded = finding(
        cause="convention",
        evidence={"report": "r", "axiom_ids": [VA], "max_abs_diff": 0.06},
    )
    assert isinstance(decide(findings=[bounded]), Explained)
    tight = finding(
        cause="convention",
        evidence={"report": "r", "axiom_ids": [VA], "max_abs_diff": 0.01},
    )
    assert decide(findings=[tight]).reason == "outside-values"


# ---------------------------------------------------------------- licence


def test_known_wrong_value_is_no_licence_to_land_more():
    wrong = [finding(cause="axiom-encoding-wrong", issue=OUR_ISSUE)]
    unchanged = decide(diff(base_ours=0.15), wrong)
    assert isinstance(unchanged, Explained) and "pre-existing" in unchanged.note
    introduced = decide(diff(base_has_output=False, base_ours=None), wrong)
    assert introduced.reason == "known-wrong-not-licence"
    assert "introduces" in introduced.detail
    changed = [
        finding(
            cause="axiom-encoding-wrong", issue=OUR_ISSUE, evidence=observed(axiom=0.17)
        )
    ]
    assert (
        decide(diff(ours=0.17, base_ours=0.15), changed).reason
        == "known-wrong-not-licence"
    )


def test_a_difference_must_differ():
    with pytest.raises(ValueError):
        diff(ours=0.2)
    with pytest.raises(ValueError):
        diff(legal_id=None, program=None)
    with pytest.raises(ValueError):
        diff(period="FY2025")


# ---------------------------------------------------------------- staleness ratchet


def _comparison(**overrides):
    values = dict(
        counterpart="policyengine-us",
        legal_id=VA,
        variable=VA_PATH,
        kind="parameter",
        period="2025",
        agreed=True,
        counterpart_version="2.160.0",
    )
    values.update(overrides)
    return Comparison(**values)


def test_stale_when_the_difference_disappears_or_the_issue_closes():
    found = [finding()]
    assert stale_findings(found, [_comparison()], counterpart_registry=REGISTRY)
    assert not stale_findings(
        found, [_comparison(agreed=False)], counterpart_registry=REGISTRY
    )
    assert not stale_findings(
        found, [_comparison(period="2024")], counterpart_registry=REGISTRY
    )
    assert stale_findings(
        found, [], counterpart_registry=REGISTRY, issue_states={PE_ISSUE: "closed"}
    )
    unclassified = [finding(cause="unclassified")]
    assert not stale_findings(
        unclassified, [_comparison()], counterpart_registry=REGISTRY
    )


# ---------------------------------------------------------------- typed checks


def test_checks_are_declared_with_the_intended_enforcement():
    registry = checks.load_checks()
    unexplained = registry["oracle:policyengine-us/unexplained-difference"]
    assert (unexplained.cause, unexplained.enforcement, unexplained.gate) == (
        "encoder_output",
        "blocking",
        "oracle",
    )
    runtime = registry["oracle:policyengine-us/runtime-unavailable"]
    assert (runtime.cause, runtime.enforcement) == ("infra", "blocking")
    # Specified, not declared: the registry pins exactly one advisory check.
    assert "oracle:policyengine-us/finding-stale" not in registry
    assert of.FINDING_STALE_SPEC["enforcement"] == "advisory"


def test_gate_issues_are_typed_and_explained_differences_emit_none():
    unexplained = (diff(theirs=0.25), decide(diff(theirs=0.25)))
    explained = (diff(), decide())
    issues = gate_issues(
        [unexplained, explained],
        unavailable=[("policyengine-us", VA, "runtime missing")],
    )
    assert [i.check for i in issues] == [
        "oracle:policyengine-us/unexplained-difference",
        "oracle:policyengine-us/runtime-unavailable",
    ]
    assert "outside-values" in issues[0]
    blocking, advisory = checks.partition_by_enforcement(issues)
    assert len(blocking) == 2 and advisory == []
    lines = of.stale_report_lines([("policyengine-us", finding(), "agrees for 2025")])
    assert lines and all(
        isinstance(line, str) and "finding-stale" in line for line in lines
    )


# ---------------------------------------------------------------- drafts and schema


SUPPORTED = {
    "$schema",
    "$id",
    "title",
    "description",
    "type",
    "required",
    "properties",
    "additionalProperties",
    "items",
    "enum",
}


def _validate(schema: dict, value, where: str = "$") -> list[str]:
    """The JSON Schema subset the axiom-mappings finding schemas use."""

    unknown = set(schema) - SUPPORTED
    assert not unknown, f"schema uses unsupported keywords {unknown} at {where}"
    errors = []
    kind = schema.get("type")
    types = {
        "object": dict,
        "array": list,
        "string": str,
        "integer": int,
        "number": (int, float),
    }
    if (
        kind
        and not isinstance(value, types[kind])
        or (kind in ("integer", "number") and isinstance(value, bool))
    ):
        return [f"{where}: not {kind}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{where}: {value!r} not in enum")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{where}: missing {key}")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            errors += [f"{where}: extra {k}" for k in value if k not in props]
        for key, sub in props.items():
            if key in value:
                errors += _validate(sub, value[key], f"{where}.{key}")
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            errors += _validate(schema["items"], item, f"{where}[{index}]")
    return errors


def _schemas():
    single = json.loads((FIXTURES / "finding.schema.json").read_text())
    file_schema = json.loads((FIXTURES / "findings.schema.json").read_text())
    return single, file_schema


def test_mini_validator_rejects_what_the_schema_rejects():
    single, file_schema = _schemas()
    assert _validate(file_schema, {"findings": [{"program": "p"}]})
    assert _validate(file_schema, {"findings": [{**finding(), "map_release": "x"}]})
    assert _validate(file_schema, {"findings": [{**finding(), "counterpart": "pe"}]})
    assert _validate(single, {"program": "p"})


@pytest.mark.parametrize(
    ("cause", "issue", "counterpart", "dashboard"),
    [
        ("axiom-encoding-wrong", OUR_ISSUE, "policyengine-us", None),
        ("counterpart-differs-from-law", PE_ISSUE, "policyengine-us", None),
        (
            "counterpart-differs-from-law",
            None,
            "ghamod",
            "oracles-ledger:axiom_oracles/data/ghamod_issues.json#ghamod-x",
        ),
    ],
)
def test_draft_finding_validates_and_explains_its_difference(
    cause, issue, counterpart, dashboard
):
    difference = (
        diff(counterpart=counterpart)
        if counterpart == "policyengine-us"
        else diff(counterpart=counterpart, variable="tin_s", kind="variable")
    )
    entry = draft_finding_entry(
        difference,
        cause=cause,
        note="what and why",
        report="oracle gate draft",
        counterpart_registry=REGISTRY,
        issue=issue,
        dashboard_record=dashboard,
    )
    single, file_schema = _schemas()
    assert _validate(file_schema, {"findings": [entry]}) == []
    assert _validate(single, finding_record(entry, map_release="us-4d7bb4bb11f0")) == []
    yaml.safe_load(yaml.safe_dump({"findings": [entry]}))
    taxonomy = yaml.safe_load((FIXTURES / "taxonomy.yaml").read_text())
    causes = {c["id"] for c in taxonomy["causes"]}
    assert causes == set(of.KNOWN_CAUSES)
    assert isinstance(
        disposition(
            difference,
            [entry],
            counterpart_registry=REGISTRY,
            provenance=provenance_for([entry]),
            candidate=CANDIDATE,
            taxonomy_causes=causes,
        ),
        Explained,
    )


@pytest.mark.skipif(
    not os.environ.get("AXIOM_MAPPINGS_ROOT"), reason="AXIOM_MAPPINGS_ROOT not set"
)
def test_vendored_schemas_equal_the_checkout():
    root = Path(os.environ["AXIOM_MAPPINGS_ROOT"]) / "axiom_mappings"
    for name, source in (
        ("finding.schema.json", "schema"),
        ("findings.schema.json", "schema"),
        ("taxonomy.yaml", "data"),
    ):
        assert (FIXTURES / name).read_bytes() == (root / source / name).read_bytes(), (
            name
        )


def _issue(**overrides):
    values = dict(
        citation="Va. Code § 58.1-339.8(B)(3)",
        law_summary="The refundable credit equals 20 percent of the federal credit for 2025 and 2026.",
        law_url="https://law.lis.virginia.gov/vacode/title58.1/chapter3/section58.1-339.8/",
        counterpart_registry=REGISTRY,
    )
    values.update(overrides)
    return counterpart_issue_draft(diff(ours=0.2, theirs=0.15, base_ours=0.2), **values)


def test_issue_draft_is_neutral_quantitative_and_reproducible():
    draft = _issue()
    assert draft.repository == "PolicyEngine/policyengine-us"
    assert "0.15" in draft.title and "0.2" in draft.title and "2025" in draft.title
    assert (
        'parameters.gov.states.va.tax.income.credits.eitc.match.refundable("2025-01-01")'
        in draft.body
    )
    assert "2.157.1" in draft.body and "Va. Code § 58.1-339.8(B)(3)" in draft.body
    for word in ("should", "must", "wrong", "bug", "unfortunately"):
        assert word not in draft.body.lower(), word
    assert (
        VA_PATH in draft.duplicate_search
        and "federal_eitc_refundable_credit_rate" in draft.duplicate_search
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"law_summary": "Seen in /Users/someone/rulespec-us/us-va/statutes.yaml"},
        {"law_summary": "Ask jane.doe@example.org"},
        {"law_url": "file:///home/someone/law.html"},
        {"law_summary": "row household_id 4411 of the CPS"},
    ],
)
def test_issue_draft_refuses_private_data(overrides):
    with pytest.raises(PrivateDataError):
        _issue(**overrides)


def test_variable_issue_needs_a_household_and_rejects_private_keys():
    variable = diff(
        variable="va_eitc", kind="variable", ours=10.0, theirs=12.0, base_ours=10.0
    )
    with pytest.raises(ValueError):
        counterpart_issue_draft(
            variable,
            citation="c",
            law_summary="s",
            law_url="https://x.gov",
            counterpart_registry=REGISTRY,
        )
    with pytest.raises(PrivateDataError):
        counterpart_issue_draft(
            variable,
            citation="c",
            law_summary="s",
            law_url="https://x.gov",
            counterpart_registry=REGISTRY,
            household={"people": {"person_id_77": {}}, "note": "/tmp/x"},
        )
    with pytest.raises(PrivateDataError):
        draft_finding_entry(
            diff(),
            cause="convention",
            note="from /Users/x/run.json",
            report="r",
            counterpart_registry=REGISTRY,
        )
    with pytest.raises(ValueError):
        counterpart_issue_draft(
            diff(counterpart="ghamod", variable="tin_s", kind="variable"),
            citation="c",
            law_summary="s",
            law_url="https://x.gov",
            counterpart_registry=REGISTRY,
            household={},
        )


def test_one_stated_value_is_checked_together_with_max_abs_diff():
    indexed = finding(
        cause="axiom-encoding-wrong",
        issue=OUR_ISSUE,
        evidence={
            "report": "r",
            "axiom_ids": [VA],
            "max_abs_diff": 0.1,
            "observed": {"axiom": 0.15, "from": "2025-01-01"},
        },
    )
    assert isinstance(decide(findings=[indexed]), Explained)
    assert decide(diff(ours=0.12, base_ours=0.12), [indexed]).reason == "outside-values"


# ---------------------------------------------------------------- B1: provenance


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        # The candidate's own pin bump brings the finding in.
        (
            {"candidate": CandidateIdentity("b" * 40, frozenset({"candidate-author"}))},
            "finding-not-merged-before-candidate",
        ),
        (
            {"candidate": CandidateIdentity(None, frozenset({"candidate-author"}))},
            "finding-not-merged-before-candidate",
        ),
        (
            {"provenance": provenance_for([finding()], on_main=False)},
            "finding-not-on-protected-main",
        ),
        (
            {"provenance": provenance_for([finding()], on_main=None)},
            "finding-not-on-protected-main",
        ),
        (
            {"provenance": FindingsProvenance(PIN, True, {})},
            "finding-provenance-unknown",
        ),
        (
            {"provenance": provenance_for([finding()], author="")},
            "finding-provenance-unknown",
        ),
        (
            {"candidate": CandidateIdentity(PIN, frozenset())},
            "candidate-author-unknown",
        ),
        (
            {"provenance": provenance_for([finding()], author="candidate-author")},
            "finding-same-author",
        ),
    ],
)
def test_finding_must_be_merged_before_and_by_another_author(kwargs, reason):
    decision = decide(**kwargs)
    assert isinstance(decision, Unexplained), decision
    assert decision.reason == reason, decision


def test_an_edited_finding_is_a_new_finding_of_its_editor():
    original = finding()
    widened = finding(evidence=observed(counterpart=0.25))
    provenance = provenance_for([original])
    assert of.finding_key(original) != of.finding_key(widened)
    decision = decide(
        diff(theirs=0.25), [widened], provenance=provenance, candidate=CANDIDATE
    )
    assert isinstance(decision, Unexplained)
    assert decision.reason == "finding-provenance-unknown"


def test_provenance_is_checked_before_the_cause():
    # An unclassified finding by the candidate's author is refused for the
    # author first; both refuse.
    entry = finding(cause="unclassified")
    decision = decide(
        findings=[entry],
        provenance=provenance_for([entry], author="candidate-author"),
    )
    assert decision.reason == "finding-same-author"


def test_disposition_requires_provenance_and_candidate():
    with pytest.raises(TypeError):
        disposition(diff(), [finding()], counterpart_registry=REGISTRY)


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        (" Someone@Example.Invalid ", "someone@example.invalid"),
        ("123+someone@users.noreply.github.com", "someone@users.noreply.github.com"),
        ("noreply@github.com", None),
        ("", None),
    ],
)
def test_identity_normalization(raw, normalized):
    assert of.normalize_identity(raw) == normalized


def test_finding_key_is_stable_across_date_parsing():
    as_text = finding(evidence=observed(**{"from": "2025-01-01"}))
    import datetime

    as_date = finding(evidence=observed(**{"from": datetime.date(2025, 1, 1)}))
    assert of.finding_key(as_text) == of.finding_key(as_date)


def _run_git(repo: Path, *args: str, author: str = "x") -> str:
    import subprocess

    env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": author,
        "GIT_AUTHOR_EMAIL": author,
        "GIT_COMMITTER_NAME": author,
        "GIT_COMMITTER_EMAIL": author,
    }
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        check=True,
        env=env,
        text=True,
    )
    return result.stdout.strip()


def _commit_findings(repo: Path, entries: list, author: str, message: str) -> str:
    path = repo / "data" / "us" / "findings.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"findings": entries}, sort_keys=False))
    _run_git(repo, "add", "-A", author=author)
    _run_git(repo, "commit", "-q", "-m", message, author=author)
    return _run_git(repo, "rev-parse", "HEAD")


@pytest.fixture
def git_env(monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def test_read_findings_provenance_from_a_local_clone(tmp_path, git_env):
    repo = tmp_path / "mappings"
    repo.mkdir()
    _run_git(repo, "init", "-q", "-b", "main")
    first = finding()
    second = finding(variable="gov.second", note="second")
    _commit_findings(repo, [first], "alice", "add first")
    # A branch by bob, merged by carol with a merge commit.
    _run_git(repo, "checkout", "-q", "-b", "topic")
    _commit_findings(repo, [first, second], "bob", "add second")
    _run_git(repo, "checkout", "-q", "main")
    _run_git(
        repo, "merge", "-q", "--no-ff", "-m", "merge topic", "topic", author="carol"
    )
    pin = _run_git(repo, "rev-parse", "HEAD")
    _run_git(repo, "update-ref", "refs/remotes/origin/main", pin)

    findings, provenance = of.read_findings_provenance(repo, pin)
    assert [f["variable"] for f in findings] == [VA_PATH, "gov.second"]
    assert provenance.pin == pin and provenance.pin_on_protected_main is True
    origin_first = provenance.origins[of.finding_key(first)]
    origin_second = provenance.origins[of.finding_key(second)]
    assert origin_first.identities == frozenset({"alice"})
    # The merger does not hide the author of the merged commit.
    assert origin_second.identities == frozenset({"bob", "carol"})
    assert origin_second.commit == pin

    # A finding on an unmerged branch is not on protected main.
    _run_git(repo, "checkout", "-q", "-b", "later")
    side = _commit_findings(repo, [first], "dave", "drop second")
    _, side_provenance = of.read_findings_provenance(repo, side)
    assert side_provenance.pin_on_protected_main is False
    # Removing and re-adding an entry restarts its origin.
    readded = _commit_findings(repo, [first, second], "erin", "re-add second")
    _, readded_provenance = of.read_findings_provenance(repo, readded)
    assert readded_provenance.origins[of.finding_key(second)].identities == (
        frozenset({"erin"})
    )
    with pytest.raises(ValueError):
        of.read_findings_provenance(repo, "f" * 40)


def test_candidate_identity_reads_the_base_pin_and_commit_authors(tmp_path, git_env):
    repo = tmp_path / "rules"
    repo.mkdir()
    _run_git(repo, "init", "-q", "-b", "main")
    pin_file = repo / ".axiom" / "oracle-findings.toml"
    pin_file.parent.mkdir()
    pin_file.write_text(f'axiom_mappings_commit = "{PIN}"\n')
    _run_git(repo, "add", "-A", author="maintainer")
    _run_git(repo, "commit", "-q", "-m", "pin", author="maintainer")
    base = _run_git(repo, "rev-parse", "HEAD")
    pin_file.write_text(f'axiom_mappings_commit = "{"b" * 40}"\n')
    (repo / "rule.yaml").write_text("x: 1\n")
    _run_git(repo, "add", "-A", author="encoder")
    _run_git(repo, "commit", "-q", "-m", "encode", author="encoder")
    head = _run_git(repo, "rev-parse", "HEAD")

    candidate = of.candidate_identity(repo, base, head, actors=["Run-Actor"])
    # The base pin, not the candidate's own bump.
    assert candidate.base_findings_pin == PIN
    assert candidate.identities == frozenset({"encoder", "run-actor"})
    assert of.findings_pin_at(repo, head) == "b" * 40
    pin_file.write_text("axiom_mappings_commit = 'short'\n")
    _run_git(repo, "commit", "-qam", "bad pin", author="encoder")
    assert of.findings_pin_at(repo, "HEAD") is None
    assert of.findings_pin_at(repo, f"{base}~0:missing") is None


# ---------------------------------------------------------------- B2: mode


def test_gate_ships_report_only_with_no_override():
    assert of.ORACLE_GATE_MODE == of.MODE_REPORT
    assert of.gate_mode() == "report"
    source = Path(of.__file__).read_text(encoding="utf-8")
    for forbidden in ("os.environ", "getenv", "argparse", "sys.argv"):
        assert forbidden not in source, forbidden


def _decisions():
    return [
        (diff(theirs=0.25), decide(diff(theirs=0.25))),
        (diff(), decide()),
    ]


def test_report_mode_blocks_nothing_and_reports_everything():
    unavailable = [("policyengine-us", VA, "runtime missing")]
    outcome = of.gate_outcome(_decisions(), unavailable=unavailable)
    assert outcome.mode == "report"
    assert outcome.blocking == ()
    assert [r["check"] for r in outcome.report] == [
        "oracle:policyengine-us/unexplained-difference",
        "oracle:policyengine-us/runtime-unavailable",
    ]
    assert outcome.truncated == {}
    # The decisions are the same in every mode.
    assert [i.check for i in gate_issues(_decisions(), unavailable=unavailable)] == [
        r["check"] for r in outcome.report
    ]


def test_refuse_and_off_modes(monkeypatch):
    monkeypatch.setattr(of, "ORACLE_GATE_MODE", of.MODE_REFUSE)
    outcome = of.gate_outcome(_decisions())
    assert [i.check for i in outcome.blocking] == [
        "oracle:policyengine-us/unexplained-difference"
    ]
    assert outcome.report == ()
    monkeypatch.setattr(of, "ORACLE_GATE_MODE", of.MODE_OFF)
    assert of.gate_outcome(_decisions()) == of.GateOutcome("off", (), (), {})
    monkeypatch.setattr(of, "ORACLE_GATE_MODE", "REPORT")
    with pytest.raises(ValueError):
        of.gate_outcome(_decisions())


def test_report_is_bounded(monkeypatch):
    many = [(diff(theirs=0.25), decide(diff(theirs=0.25)))] * (
        of.MAX_REPORT_RECORDS + 7
    )
    outcome = of.gate_outcome(many)
    assert len(outcome.report) == of.MAX_REPORT_RECORDS
    assert outcome.truncated == {"oracle:policyengine-us/unexplained-difference": 7}
    monkeypatch.setattr(of, "MAX_REPORT_BYTES", 600)
    outcome = of.gate_outcome(many)
    size = len(json.dumps(list(outcome.report), sort_keys=True).encode())
    assert size <= 600 and len(outcome.report) < 3
    monkeypatch.setattr(of, "MAX_REPORT_MESSAGE_CHARS", 40)
    monkeypatch.setattr(of, "MAX_REPORT_BYTES", 256 * 1024)
    outcome = of.gate_outcome(many[:1])
    assert len(outcome.report[0]["message"]) == 40


@pytest.mark.parametrize(
    "name", ["ORACLE_GATE_MODE", "AXIOM_ORACLE_GATE_MODE", "AXIOM_ENCODE_ORACLE_GATE"]
)
def test_environment_does_not_change_the_mode(monkeypatch, name):
    monkeypatch.setenv(name, "refuse")
    assert of.gate_mode() == "report"
    assert of.gate_outcome(_decisions()).blocking == ()
