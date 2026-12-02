"""Tests for the report-only oracle classification of RuleSpec outputs."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml
from axiom_oracles.bridges.registry import (
    PolicyEngineMapping,
    PolicyEngineOracleRegistry,
)

from axiom_encode import oracle_classification as oc


def _registry(*mappings: PolicyEngineMapping) -> PolicyEngineOracleRegistry:
    exact = {m.legal_id: m for m in mappings if m.match_type == "exact"}
    prefixes = tuple(
        sorted(
            (m for m in mappings if m.match_type == "prefix"),
            key=lambda m: len(m.legal_id),
            reverse=True,
        )
    )
    return PolicyEngineOracleRegistry(exact, prefixes)


EMPTY = _registry()


def _write(root: Path, relative: str, payload: object) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _leaf(values: dict[str, object], unit: str, **metadata: object) -> dict:
    return {"values": values, "metadata": {"unit": unit, **metadata}}


@pytest.fixture
def pe_tree(tmp_path: Path) -> Path:
    root = tmp_path / "parameters"
    _write(
        root,
        "gov/states/dc/dhs/snap/min_allotment/amount.yaml",
        _leaf({"2015-01-01": 30, "2027-01-01": 35}, "currency-USD"),
    )
    _write(
        root,
        "gov/states/dc/tax/credit/rate.yaml",
        _leaf({"0000-01-01": 0, "2020-01-01": 0.075}, "/1", uprating="x"),
    )
    # The same value on the same date in two leaves: ambiguous.
    _write(root, "gov/states/vt/a.yaml", _leaf({"2020-01-01": 125}, "currency-USD"))
    _write(root, "gov/states/vt/b.yaml", _leaf({"2020-01-01": 125}, "currency-USD"))
    # Breakdown, {value: x} entries and a bracket scale.
    _write(
        root,
        "gov/states/me/tax/threshold.yaml",
        {
            "metadata": {"unit": "currency-USD", "breakdown": ["filing_status"]},
            "SINGLE": {"2026-01-01": {"value": 1_000_000}},
            "JOINT": {"2026-01-01": 1_500_000},
        },
    )
    _write(
        root,
        "gov/states/me/tax/rates.yaml",
        {
            "metadata": {"threshold_unit": "currency-USD", "rate_unit": "/1"},
            "brackets": [
                {"threshold": {"2026-01-01": 0}, "rate": {"2026-01-01": 0.058}},
                {"threshold": {"2026-01-01": 26_800}, "rate": {"2026-01-01": 0.0675}},
            ],
        },
    )
    _write(
        root, "gov/irs/credits/x.yaml", _leaf({"2026-01-01": 12_200}, "currency-USD")
    )
    _write(
        root,
        "gov/contrib/states/dc/reform.yaml",
        _leaf({"2020-01-01": 0.0433}, "/1"),
    )
    _write(root, "gov/states/dc/days.yaml", _leaf({"2020-01-01": 10}, "day"))
    _write(root, "gov/states/dc/index.yaml", {"metadata": {"unit": "/1"}})
    return root


@pytest.fixture
def index(pe_tree: Path) -> oc.ParameterIndex:
    return oc.load_parameter_index(pe_tree)


def _module(*rules: dict) -> bytes:
    return yaml.safe_dump({"format": "rulespec/v1", "rules": list(rules)}).encode()


def _param(name: str, versions: list[tuple[str, object]], **extra: object) -> dict:
    return {
        "name": name,
        "kind": "parameter",
        **extra,
        "versions": [{"effective_from": d, "formula": str(v)} for d, v in versions],
    }


def _classify(
    module: str,
    payload: bytes,
    index: oc.ParameterIndex | None,
    registry=EMPTY,
    rule_index=None,
) -> dict[str, dict]:
    report = oc.classify_modules(
        {module: payload},
        registry=registry,
        rule_index=rule_index or {},
        parameter_index=index,
    )
    return {item["rule_name"]: item for item in report["items"]}


DC = "us-dc/statutes/4/4-261/04.yaml"


def test_parameter_tree_leaves(index: oc.ParameterIndex) -> None:
    leaves = {leaf.path: leaf for leaf in index.leaves}
    assert leaves["gov.states.dc.tax.credit.rate"].values == (
        ("0000-01-01", 0.0),
        ("2020-01-01", 0.075),
    )
    assert leaves["gov.states.dc.tax.credit.rate"].uprated
    assert leaves["gov.states.me.tax.threshold.SINGLE"].values == (
        ("2026-01-01", 1_000_000.0),
    )
    assert leaves["gov.states.me.tax.threshold.SINGLE"].unit == "currency-usd"
    assert leaves["gov.states.me.tax.rates[1].rate"].unit == "/1"
    assert leaves["gov.states.me.tax.rates[1].threshold"].unit == "currency-usd"
    assert not any(path.endswith("index") for path in leaves)
    assert len(index.content_sha256) == 64


def test_unique_exact_match_is_proposed_with_skew_flags(index) -> None:
    rows = _classify(
        DC,
        _module(_param("floor", [("2015-01-01", 30)], dtype="Money", unit="USD")),
        index,
    )
    row = rows["floor"]
    assert row["class"] == "proposed:parameter_value"
    assert row["target"] == "gov.states.dc.dhs.snap.min_allotment.amount"
    assert row["detail"]["pe_changes_after_last_version"] is True
    assert row["detail"]["pe_first_later_change"] == ["2027-01-01", 35.0]


def _ending(rule: dict, effective_to: str) -> dict:
    rule["versions"][-1]["effective_to"] = effective_to
    return rule


@pytest.mark.parametrize(
    ("effective_to", "skew", "first"),
    [
        # The rule ends before PolicyEngine changes: nothing to disagree with.
        ("2026-12-31", False, None),
        # The change falls on the last covered day: it counts.
        ("2027-01-01", True, ["2027-01-01", 35.0]),
        ("2027-06-30", True, ["2027-01-01", 35.0]),
    ],
)
def test_skew_flag_respects_effective_to(index, effective_to, skew, first) -> None:
    rule = _ending(
        _param("floor", [("2015-01-01", 30)], dtype="Money", unit="USD"),
        effective_to,
    )
    row = _classify(DC, _module(rule), index)["floor"]
    assert row["class"] == "proposed:parameter_value"
    assert row["detail"]["pe_changes_after_last_version"] is skew
    assert row["detail"]["pe_first_later_change"] == first
    assert row["detail"]["encoded_until"] == effective_to


def test_skew_flag_uses_the_latest_version_end_and_unquoted_dates(index) -> None:
    # Unquoted YAML dates and versions out of order: the latest
    # effective_from decides, and an earlier version's end does not.
    text = (
        "format: rulespec/v1\n"
        "rules:\n"
        "- name: floor\n"
        "  kind: parameter\n"
        "  dtype: Money\n"
        "  versions:\n"
        "  - effective_from: 2027-01-01\n"
        "    formula: '35'\n"
        "    effective_to: 2027-12-31\n"
        "  - effective_from: 2015-01-01\n"
        "    effective_to: 2026-12-31\n"
        "    formula: '30'\n"
    ).encode()
    row = _classify(DC, text, index)["floor"]
    assert row["class"] == "proposed:parameter_value"
    assert row["detail"]["encoded_until"] == "2027-12-31"
    assert row["detail"]["pe_changes_after_last_version"] is False


def test_encoded_until_without_dates() -> None:
    assert oc.encoded_until({}) is None
    assert oc.encoded_until({"versions": [{"formula": "1"}]}) is None
    assert oc.encoded_until({"versions": [{"effective_from": "2020-01-01"}]}) is None


def test_date_skew_is_not_proposed(index) -> None:
    rows = _classify(
        DC,
        _module(_param("floor", [("2016-01-01", 30)], dtype="Money")),
        index,
    )
    assert rows["floor"]["class"] == "unclassified"
    assert rows["floor"]["detail"]["in_effect_only_matches"] == 1
    assert rows["floor"]["detail"]["exact_leaf_matches"] == 0


def test_every_version_must_match(index) -> None:
    payload = _module(
        _param("floor", [("2015-01-01", 30), ("2027-01-01", 36)], dtype="Money")
    )
    assert _classify(DC, payload, index)["floor"]["class"] == "unclassified"
    payload = _module(
        _param("floor", [("2015-01-01", 30), ("2027-01-01", 35)], dtype="Money")
    )
    assert _classify(DC, payload, index)["floor"]["class"] == (
        "proposed:parameter_value"
    )


def test_exact_match_beside_an_in_effect_match_is_not_proposed(
    pe_tree: Path,
) -> None:
    # Another leaf already holds 0.075 on 2020-01-01 from an earlier date; it
    # could be the real counterpart, so the exact match is not unique.
    _write(pe_tree, "gov/states/dc/older.yaml", _leaf({"2019-01-01": 0.075}, "/1"))
    index = oc.load_parameter_index(pe_tree)
    rows = _classify(
        DC, _module(_param("rate", [("2020-01-01", 0.075)], dtype="Rate")), index
    )
    assert rows["rate"]["class"] == "unclassified"
    assert rows["rate"]["detail"]["exact_leaf_matches"] == 1
    assert rows["rate"]["detail"]["in_effect_only_matches"] == 1


def test_no_scope_reaches_contributed_reforms() -> None:
    scopes = [subtree for _root, row in oc.FEDERAL_PARAMETER_SCOPES for subtree in row]
    scopes += list(oc.parameter_scope("us-dc:x#y"))
    assert scopes and not any(scope.startswith("gov.contrib") for scope in scopes)
    assert all(scope.startswith("gov.") and scope.endswith(".") for scope in scopes)
    assert oc.parameter_scope("us:policies/cbp/x#y") == ()
    assert oc.parameter_scope("uk:x#y") == ()


def test_two_matching_leaves_are_ambiguous(index) -> None:
    rows = _classify(
        "us-vt/policies/x.yaml",
        _module(_param("limit", [("2020-01-01", 125)], dtype="Money")),
        index,
    )
    assert rows["limit"]["class"] == "unclassified"
    assert rows["limit"]["detail"]["exact_leaf_matches"] == 2


def test_unit_class_must_agree(index) -> None:
    # 30 as a rate, and 10 days without a stated unit, propose nothing.
    rows = _classify(
        DC,
        _module(
            _param("floor", [("2015-01-01", 30)], dtype="Rate"),
            _param("days_bare", [("2020-01-01", 10)], dtype="Integer"),
            _param("days", [("2020-01-01", 10)], dtype="Integer", unit="days"),
        ),
        index,
    )
    assert rows["floor"]["class"] == "unclassified"
    assert rows["days_bare"]["class"] == "unclassified"
    assert rows["days_bare"]["detail"] == {}
    assert rows["days"]["class"] == "proposed:parameter_value"
    assert rows["days"]["target"] == "gov.states.dc.days"


def test_percent_is_scaled_to_a_rate(index) -> None:
    rows = _classify(
        DC,
        _module(_param("rate", [("2020-01-01", 7.5)], dtype="Decimal", unit="percent")),
        index,
    )
    assert rows["rate"]["target"] == "gov.states.dc.tax.credit.rate"


def test_scope_excludes_other_states_contrib_and_unscoped_federal(index) -> None:
    other_state = _classify(
        "us-md/x.yaml",
        _module(_param("floor", [("2015-01-01", 30)], dtype="Money")),
        index,
    )
    assert other_state["floor"]["class"] == "unclassified"
    contrib = _classify(
        DC,
        _module(_param("reform", [("2020-01-01", 0.0433)], dtype="Rate")),
        index,
    )
    assert contrib["reform"]["class"] == "unclassified"
    federal = _module(_param("cap", [("2026-01-01", 12_200)], dtype="Money"))
    scoped = _classify("us/statutes/26/32.yaml", federal, index)
    assert scoped["cap"]["target"] == "gov.irs.credits.x"
    unscoped = _classify("us/policies/cbp/x.yaml", federal, index)
    assert unscoped["cap"]["class"] == "unclassified"
    state = _classify(
        "us-dc/x.yaml",
        federal,
        index,
    )
    assert state["cap"]["class"] == "unclassified"


def test_breakdown_and_bracket_leaves_match(index) -> None:
    rows = _classify(
        "us-me/policies/income_tax/p.yaml",
        _module(
            _param("single", [("2026-01-01", 1_000_000)], dtype="Money"),
            _param("second_rate", [("2026-01-01", 0.0675)], dtype="Rate"),
        ),
        index,
    )
    assert rows["single"]["target"] == "gov.states.me.tax.threshold.SINGLE"
    assert rows["second_rate"]["target"] == "gov.states.me.tax.rates[1].rate"


def test_expression_parameter_is_not_constant(index) -> None:
    rule = {
        "name": "floor",
        "kind": "parameter",
        "dtype": "Money",
        "versions": [{"effective_from": "2015-01-01", "formula": "15 * 2"}],
    }
    rows = _classify(DC, _module(rule), index)
    assert rows["floor"]["class"] == "unclassified"
    assert rows["floor"]["detail"] == {}


def test_registry_precedence() -> None:
    legal = "us-dc:statutes/4/4-261/04#"
    registry = _registry(
        PolicyEngineMapping(
            legal_id=legal + "benefit",
            country="us",
            mapping_type="direct_variable",
            policyengine_variable="dc_snap",
        ),
        PolicyEngineMapping(
            legal_id=legal + "notice",
            country="us",
            mapping_type="not_comparable",
        ),
        PolicyEngineMapping(
            legal_id="us-dc:",
            country="us",
            mapping_type="not_comparable",
            match_type="prefix",
        ),
        PolicyEngineMapping(
            legal_id="us-dc:statutes/4/4-261/",
            country="us",
            mapping_type="not_comparable",
            match_type="prefix",
        ),
    )
    payload = _module(
        {"name": "benefit", "kind": "derived", "dtype": "Money"},
        {"name": "notice", "kind": "derived", "dtype": "Judgment"},
        {"name": "other", "kind": "derived", "dtype": "Judgment"},
        {"name": "not_executable", "kind": "input", "dtype": "Money"},
    )
    rows = _classify(DC, payload, None, registry=registry)
    assert rows["benefit"]["class"] == "comparable:direct_variable"
    assert rows["benefit"]["target"] == "dc_snap"
    assert rows["notice"]["class"] == "not_comparable:registry_declared"
    assert rows["other"]["class"] == "not_comparable:no_counterpart_model"
    assert rows["other"]["detail"]["prefix"] == "us-dc:statutes/4/4-261/"
    assert "not_executable" not in rows
    blanket = _classify("us-dc/regulations/x.yaml", payload, None, registry=registry)
    assert blanket["other"]["class"] == "not_comparable:jurisdiction_blanket_prefix"


def test_proposal_wins_over_a_prefix_but_not_over_an_exact_mapping(index) -> None:
    payload = _module(_param("floor", [("2015-01-01", 30)], dtype="Money"))
    blanket = _registry(
        PolicyEngineMapping(
            legal_id="us-dc:",
            country="us",
            mapping_type="not_comparable",
            match_type="prefix",
        )
    )
    assert _classify(DC, payload, index, registry=blanket)["floor"]["class"] == (
        "proposed:parameter_value"
    )
    exact = _registry(
        PolicyEngineMapping(
            legal_id="us-dc:statutes/4/4-261/04#floor",
            country="us",
            mapping_type="not_comparable",
        )
    )
    assert _classify(DC, payload, index, registry=exact)["floor"]["class"] == (
        "not_comparable:registry_declared"
    )


def test_helper_date_and_adapter_classes() -> None:
    payload = _module(
        {
            "name": "tier_upper_bound",
            "kind": "parameter",
            "indexed_by": "size",
            "versions": [{"effective_from": "2020-01-01", "formula": "1"}],
        },
        {"name": "deadline", "kind": "derived", "dtype": "Date"},
        {"name": "snap_allotment", "kind": "derived", "dtype": "Money"},
    )
    rows = _classify("us/policies/x.yaml", payload, None, rule_index=None)
    assert rows["tier_upper_bound"]["class"] == "not_comparable:interval_bound_helper"
    assert rows["deadline"]["class"] == "not_comparable:date_valued"
    # Empty adapter index: no name proposal.
    assert rows["snap_allotment"]["class"] == "unclassified"
    named = oc.classify_modules({"us/policies/x.yaml": payload}, registry=EMPTY)
    by_name = {item["rule_name"]: item for item in named["items"]}
    assert by_name["snap_allotment"]["class"] == "proposed:direct_variable"
    assert by_name["snap_allotment"]["target"] == "snap_normal_allotment"


def test_without_parameter_tree_no_parameter_proposal() -> None:
    payload = _module(_param("floor", [("2015-01-01", 30)], dtype="Money"))
    report = oc.classify_modules({DC: payload}, registry=EMPTY, rule_index={})
    assert report["parameter_tree"] is None
    assert report["report_only"] is True
    assert report["comparison_executed"] is False
    assert report["items"][0]["class"] == "unclassified"


@pytest.mark.parametrize(
    ("module", "expected"),
    [
        ("us-dc/statutes/4/4-261/04.yaml", ("us-dc", "statutes/4/4-261/04")),
        ("us/policies/irs/x.yml", ("us", "policies/irs/x")),
    ],
)
def test_legal_id_paths(module: str, expected: tuple[str, str]) -> None:
    assert oc.legal_id_prefix_for_module(module) == expected
    assert oc.module_for_legal_id(f"{expected[0]}:{expected[1]}#r") == (
        f"{expected[0]}/{expected[1]}.yaml"
    )


@pytest.mark.parametrize(
    "module",
    ["/abs/us/x.yaml", "us/../x.yaml", "x.yaml", "us/x.test.yaml", "Docs/x.yaml"],
)
def test_bad_module_paths_are_refused(module: str) -> None:
    with pytest.raises(oc.OracleClassificationError):
        oc.legal_id_prefix_for_module(module)


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
        env={
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t",
            "PATH": "/usr/bin:/bin",
        },
    ).stdout.strip()


def test_cli_reads_the_git_revision_not_the_worktree(
    tmp_path: Path, pe_tree: Path, capsys
) -> None:
    repo = tmp_path / "rulespec-us"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / DC).parent.mkdir(parents=True)
    (repo / DC).write_bytes(
        _module(_param("floor", [("2015-01-01", 30)], dtype="Money"))
    )
    (repo / "oracle-coverage-pending.yaml").write_text(
        yaml.safe_dump(
            {"version": 1, "entries": [{"legal_id": "us-dc:statutes/4/4-261/04#floor"}]}
        )
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "c")
    head = _git(repo, "rev-parse", "HEAD")
    (repo / DC).write_bytes(_module(_param("changed", [("2015-01-01", 1)])))

    code = oc.main(
        [
            "--root",
            str(repo),
            "--rev",
            head,
            "--policyengine-parameters",
            str(pe_tree),
            "--json",
            DC,
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert code == 0
    assert [item["rule_name"] for item in report["items"]] == ["floor"]
    assert report["items"][0]["pending"] is True
    assert report["items"][0]["class"] == "proposed:parameter_value"

    ids = tmp_path / "ids.txt"
    ids.write_text("us-dc:statutes/4/4-261/04#floor\nus-dc:gone/x#y\n")
    code = oc.main(["--root", str(repo), "--rev", head, "--legal-ids-from", str(ids)])
    out = capsys.readouterr().out
    assert code == 0
    assert "Legal IDs not found: 1" in out
    assert "no parameter proposal was made" in out


def test_cli_refuses_bad_input(tmp_path: Path, capsys) -> None:
    assert oc.main(["--root", str(tmp_path), "us/missing.yaml"]) == 2
    assert "Module not found" in capsys.readouterr().err
    assert oc.main(["--root", str(tmp_path / "nope"), "us/x.yaml"]) == 2
    assert oc.main(["--root", str(tmp_path)]) == 2
    bad = tmp_path / "params"
    bad.mkdir()
    (tmp_path / "us").mkdir()
    (tmp_path / "us" / "x.yaml").write_bytes(_module())
    assert (
        oc.main(
            [
                "--root",
                str(tmp_path),
                "--policyengine-parameters",
                str(bad),
                "us/x.yaml",
            ]
        )
        == 2
    )
