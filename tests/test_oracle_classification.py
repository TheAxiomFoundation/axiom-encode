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


# A registry needs at least one entry for the country it classifies (an empty
# registry is refused); this one names no output of these tests.
SENTINEL = PolicyEngineMapping(
    legal_id="us:sentinel/none#none", country="us", mapping_type="not_comparable"
)
EMPTY = _registry(SENTINEL)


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
        SENTINEL,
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
    assert rows["benefit"]["decided"] is True
    assert rows["notice"]["class"] == "not_comparable:registry_declared"
    assert rows["notice"]["decided"] is True
    # A directory prefix is a blanket default, not a decision about the output.
    assert rows["other"]["class"] == "not_comparable:blanket_prefix"
    assert rows["other"]["decided"] is False
    assert rows["other"]["detail"]["prefix"] == "us-dc:statutes/4/4-261/"
    assert rows["other"]["detail"]["prefix_scope"] == "directory"
    assert rows["other"]["detail"]["prefix_depth"] == 3
    assert "not_executable" not in rows
    blanket = _classify("us-dc/regulations/x.yaml", payload, None, registry=registry)
    assert blanket["other"]["class"] == "not_comparable:jurisdiction_blanket_prefix"
    assert blanket["other"]["detail"]["prefix_scope"] == "jurisdiction"
    assert blanket["other"]["decided"] is False


def test_proposal_wins_over_a_prefix_but_not_over_an_exact_mapping(index) -> None:
    payload = _module(_param("floor", [("2015-01-01", 30)], dtype="Money"))
    blanket = _registry(
        SENTINEL,
        PolicyEngineMapping(
            legal_id="us-dc:",
            country="us",
            mapping_type="not_comparable",
            match_type="prefix",
        ),
    )
    assert _classify(DC, payload, index, registry=blanket)["floor"]["class"] == (
        "proposed:parameter_value"
    )
    exact = _registry(
        SENTINEL,
        PolicyEngineMapping(
            legal_id="us-dc:statutes/4/4-261/04#floor",
            country="us",
            mapping_type="not_comparable",
        ),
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
    # Name and shape heuristics are hints on an undecided class, never a class.
    assert rows["tier_upper_bound"]["class"] == "unclassified"
    assert rows["tier_upper_bound"]["detail"]["hint"] == "interval_bound_helper"
    assert rows["deadline"]["class"] == "unclassified"
    assert rows["deadline"]["detail"]["hint"] == "date_valued"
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


# --------------------------------------------------------------------------
# Review r1: undecided classes, registry identity, boundaries, strict YAML
# --------------------------------------------------------------------------


def _prefix(legal_id: str, **extra: object) -> PolicyEngineMapping:
    return PolicyEngineMapping(
        legal_id=legal_id,
        country=str(extra.pop("country", "us")),
        mapping_type="not_comparable",
        match_type="prefix",
        **extra,
    )


def _derived(name: str, dtype: str = "Money") -> dict:
    return {"name": name, "kind": "derived", "dtype": dtype}


def test_undecided_class_list_and_decision_rule() -> None:
    assert oc.UNDECIDED_CLASSES == (
        "unclassified",
        "proposed:parameter_value",
        "proposed:direct_variable",
        "not_comparable:synthetic_mapping",
        "not_comparable:blanket_prefix",
        "not_comparable:jurisdiction_blanket_prefix",
    )
    assert set(oc.UNDECIDED_CLASSES) <= set(oc.CLASS_ORDER)
    assert "no_counterpart_model" not in oc.NOT_COMPARABLE_REASONS
    assert "interval_bound_helper" not in oc.NOT_COMPARABLE_REASONS
    assert "date_valued" not in oc.NOT_COMPARABLE_REASONS
    assert oc.is_decision("comparable:direct_variable", {"match": "exact"})
    assert oc.is_decision("not_comparable:registry_declared", {"match": "exact"})
    assert not oc.is_decision("comparable:direct_variable", {"match": "synthetic"})
    assert not oc.is_decision("comparable:direct_variable", {"match": "prefix"})
    assert not oc.is_decision("not_comparable:blanket_prefix", {"match": "exact"})
    for name in oc.UNDECIDED_CLASSES:
        assert not oc.is_decision(name, {"match": "exact"}) or name.startswith(
            "comparable:"
        )


@pytest.mark.parametrize(
    ("module", "prefix", "scope", "depth"),
    [
        # Whole program manuals and regulation parts (reviewer's real cases).
        (
            "us-nc/policies/dhhs/fns/300/310.yaml",
            "us-nc:policies/dhhs/fns/",
            "directory",
            3,
        ),
        (
            "us/regulations/7-cfr/273/9.yaml",
            "us:regulations/7-cfr/273/",
            "directory",
            3,
        ),
        (
            "us-co/regulations/10-ccr-2506-1/4.yaml",
            "us-co:regulations/",
            "directory",
            1,
        ),
        # A statute range without a trailing delimiter.
        ("us/statutes/42/426/a.yaml", "us:statutes/42/426", "path_stem", 3),
        # A whole module.
        ("us-dc/statutes/4/4-205/49.yaml", "us-dc:statutes/4/4-205/49#", "module", 4),
        # A rule-name family.
        ("us/statutes/26/25B.yaml", "us:statutes/26/25B#nc_snap_", "rule_name", 3),
    ],
)
def test_every_non_exact_prefix_is_an_undecided_blanket(
    module: str, prefix: str, scope: str, depth: int
) -> None:
    registry = _registry(SENTINEL, _prefix(prefix))
    payload = _module(
        _param(
            "nc_snap_standard_utility_allowance",
            [("2026-10-01", 500)],
            dtype="Money",
        )
    )
    row = _classify(module, payload, None, registry=registry)[
        "nc_snap_standard_utility_allowance"
    ]
    assert row["class"] == "not_comparable:blanket_prefix"
    assert row["class"] in oc.UNDECIDED_CLASSES
    assert row["decided"] is False
    assert row["detail"]["prefix"] == prefix
    assert row["detail"]["prefix_scope"] == scope
    assert row["detail"]["prefix_depth"] == depth


def test_a_prefix_entry_naming_exactly_the_output_is_a_decision() -> None:
    legal_id = "us-nv:policies/dwss/a-600/page-38#nv_tanf"
    registry = _registry(SENTINEL, _prefix(legal_id))
    payload = _module(_derived("nv_tanf"), _derived("nv_tanf_amount"))
    rows = _classify("us-nv/policies/dwss/a-600/page-38.yaml", payload, None, registry)
    assert rows["nv_tanf"]["class"] == "not_comparable:registry_declared"
    assert rows["nv_tanf"]["detail"] == {"match": "exact", "entry": "prefix"}
    assert rows["nv_tanf"]["decided"] is True
    # The same text covers a longer rule name only as a rule-name blanket.
    assert rows["nv_tanf_amount"]["class"] == "not_comparable:blanket_prefix"
    assert rows["nv_tanf_amount"]["detail"]["prefix_scope"] == "rule_name"
    assert rows["nv_tanf_amount"]["decided"] is False


@pytest.mark.parametrize(
    ("module", "rule"),
    [
        # Reviewer's real hits: PolicyEngine models these bounds.
        (
            "us/statutes/26/36B/b/3/A.yaml",
            {
                "name": "applicable_percentage_tier_lower_bound",
                "kind": "parameter",
                "dtype": "Rate",
                "indexed_by": "tier",
                "versions": [{"effective_from": "2026-01-01", "formula": "0"}],
            },
        ),
        (
            "us/statutes/26/36B/b/3/A.yaml",
            {
                "name": "applicable_percentage_tier_upper_bound",
                "kind": "parameter",
                "dtype": "Rate",
                "indexed_by": "tier",
                "versions": [{"effective_from": "2026-01-01", "formula": "1.33"}],
            },
        ),
        (
            "us-hi/statutes/235-55/85.yaml",
            {
                "name": "single_return_food_excise_credit_band_upper_bound",
                "kind": "parameter",
                "dtype": "Money",
                "indexed_by": "band",
                "versions": [{"effective_from": "2026-01-01", "formula": "5000"}],
            },
        ),
        # Maine bracket thresholds (PE: gov.states.me.tax.income.rates[i]).
        (
            "us-me/statutes/36/5111.yaml",
            {
                "name": "income_tax_bracket_lower_bound",
                "kind": "parameter",
                "dtype": "Money",
                "indexed_by": "bracket",
                "versions": [
                    {
                        "effective_from": "2026-01-01",
                        "formula": {"table": {1: 0, 2: 26800}},
                    }
                ],
            },
        ),
    ],
)
def test_interval_bound_helpers_are_undecided_with_a_hint(
    module: str, rule: dict
) -> None:
    row = _classify(module, _module(rule), None)[rule["name"]]
    assert row["class"] == "unclassified"
    assert row["class"] in oc.UNDECIDED_CLASSES
    assert row["decided"] is False
    assert row["detail"]["hint"] == "interval_bound_helper"


def test_hint_survives_on_a_blanket_prefix_and_date_is_undecided() -> None:
    registry = _registry(SENTINEL, _prefix("us-me:statutes/"))
    payload = _module(
        {
            "name": "income_tax_bracket_lower_bound",
            "kind": "parameter",
            "indexed_by": "bracket",
            "versions": [{"effective_from": "2026-01-01", "formula": "0"}],
        },
        _derived("filing_deadline", dtype="Date"),
    )
    report = oc.classify_modules(
        {"us-me/statutes/36/5111.yaml": payload}, registry=registry, rule_index={}
    )
    rows = {item["rule_name"]: item for item in report["items"]}
    assert rows["income_tax_bracket_lower_bound"]["class"] == (
        "not_comparable:blanket_prefix"
    )
    assert rows["income_tax_bracket_lower_bound"]["detail"]["hint"] == (
        "interval_bound_helper"
    )
    assert rows["filing_deadline"]["detail"]["hint"] == "date_valued"
    assert report["undecided_hints"] == {
        "interval_bound_helper": 1,
        "date_valued": 1,
    }
    assert report["decided_count"] == 0
    assert report["undecided_count"] == 2


def test_synthetic_mappings_are_not_registry_declared() -> None:
    module = "us-ca/policies/cms/california-chip-eligibility.yaml"
    payload = _module(
        _derived("ca_separate_chip_child_eligibility_available", dtype="Boolean"),
        _derived("is_chip_eligible_child", dtype="Boolean"),
    )
    rows = _classify(module, payload, None)
    available = rows["ca_separate_chip_child_eligibility_available"]
    assert available["class"] == "not_comparable:synthetic_mapping"
    assert available["detail"] == {"match": "synthetic"}
    assert available["decided"] is False
    child = rows["is_chip_eligible_child"]
    assert child["class"] == "comparable:direct_variable"
    assert child["detail"] == {"match": "synthetic"}
    assert child["decided"] is False


def test_lookup_uses_the_output_country() -> None:
    # An entry of another country never decides a US output.
    legal_id = "us-dc:statutes/4/4-261/04#floor"
    registry = _registry(
        SENTINEL,
        PolicyEngineMapping(
            legal_id=legal_id, country="uk", mapping_type="not_comparable"
        ),
        _prefix("us-dc:statutes/", country="uk"),
    )
    payload = _module(_param("floor", [("2015-01-01", 30)], dtype="Money"))
    row = _classify(DC, payload, None, registry=registry)["floor"]
    assert row["class"] == "unclassified"
    assert oc.lookup_mapping(registry, legal_id, "us") == (None, None)
    assert oc.lookup_mapping(registry, legal_id, "uk")[1] == "exact"


def test_federal_scope_is_a_path_start_not_a_substring(index) -> None:
    assert oc.parameter_scope("us:policies/cbp/statutes/26/x#cap") == ()
    federal = _module(_param("cap", [("2026-01-01", 12_200)], dtype="Money"))
    row = _classify("us/policies/cbp/statutes/26/x.yaml", federal, index)["cap"]
    assert row["class"] == "unclassified"


@pytest.mark.parametrize(
    ("prefix", "legal_id", "covers"),
    [
        ("us:statutes/42/426", "us:statutes/42/426/a#x", True),
        ("us:statutes/42/426", "us:statutes/42/426#x", True),
        ("us:statutes/42/426", "us:statutes/42/4260/a#x", False),
        ("us:statutes/42/426", "us:statutes/42/426a#x", False),
        ("us:statutes/42/", "us:statutes/42/4260/a#x", True),
        ("us-dc:", "us-dc:statutes/x#y", True),
        ("us-dc:", "us-dcx:statutes/x#y", False),
        (
            "us:statutes/26/25B#savers_credit_",
            "us:statutes/26/25B#savers_credit_a",
            True,
        ),
        (
            "us:statutes/26/25B#savers_credit_",
            "us:statutes/26/25Bx#savers_credit_a",
            False,
        ),
    ],
)
def test_prefix_boundary(prefix: str, legal_id: str, covers: bool) -> None:
    assert oc.prefix_covers(prefix, legal_id) is covers


def test_prefix_without_delimiter_does_not_claim_a_sibling_path() -> None:
    registry = _registry(SENTINEL, _prefix("us:statutes/42/426"))
    payload = _module(_param("some_amount", [("2026-01-01", 100)], dtype="Money"))
    sibling = _classify("us/statutes/42/4260/a.yaml", payload, None, registry)
    assert sibling["some_amount"]["class"] == "unclassified"
    inside = _classify("us/statutes/42/426/a.yaml", payload, None, registry)
    assert inside["some_amount"]["class"] == "not_comparable:blanket_prefix"


def test_the_adapter_step_uses_the_injected_registry() -> None:
    # The packaged registry has no entry for this legal ID, so the adapter
    # proposes snap_normal_allotment. A registry that marks the PE variable
    # not comparable here must change that result end to end.
    module = "us/policies/x.yaml"
    payload = _module(_derived("snap_allotment"))
    packaged = oc.classify_modules({module: payload}, registry=EMPTY)
    assert packaged["items"][0]["class"] == "proposed:direct_variable"
    custom = _registry(
        SENTINEL,
        _prefix("us:policies/", policyengine_variable="snap_normal_allotment"),
    )
    report = oc.classify_modules({module: payload}, registry=custom)
    item = report["items"][0]
    assert item["class"] == "not_comparable:blanket_prefix"
    assert item["detail"]["prefix"] == "us:policies/"
    assert report["registry"]["source"] == "injected"
    assert report["registry"]["prefix_entries"] == 1


def test_the_report_names_the_registry() -> None:
    from axiom_oracles.bridges.registry import load_policyengine_registry

    binding = oc.load_registry_binding()
    packaged = load_policyengine_registry()
    assert binding.registry.mappings_by_legal_id == packaged.mappings_by_legal_id
    assert binding.registry.prefix_mappings == packaged.prefix_mappings
    report = oc.classify_modules(
        {DC: _module(_derived("x"))}, registry=binding, rule_index={}
    )
    named = report["registry"]
    assert named["source"] == "package:axiom_oracles/bridges/mappings"
    assert "us.yaml" in named["files"]
    assert len(named["files_sha256"]) == 64
    assert len(named["content_sha256"]) == 64
    assert named["entries_by_country"]["us"]["exact"] > 0
    assert named["exact_entries"] == len(packaged.mappings_by_legal_id)
    assert report["undecided_classes"] == list(oc.UNDECIDED_CLASSES)
    assert "exact" in report["decision_rule"]
    # The injected digest follows the content.
    one = oc.bind_registry(EMPTY).content_sha256()
    two = oc.bind_registry(_registry(SENTINEL, _prefix("us-dc:"))).content_sha256()
    assert one != two


def test_an_empty_registry_is_refused() -> None:
    with pytest.raises(oc.OracleClassificationError, match="no mappings"):
        oc.classify_modules(
            {DC: _module(_derived("x"))}, registry=_registry(), rule_index={}
        )
    uk_only = _registry(
        PolicyEngineMapping(
            legal_id="uk:x#y", country="uk", mapping_type="not_comparable"
        )
    )
    with pytest.raises(oc.OracleClassificationError, match="country 'us'"):
        oc.classify_modules(
            {DC: _module(_derived("x"))}, registry=uk_only, rule_index={}
        )


def _mapping_file(*legal_ids: str) -> str:
    return yaml.safe_dump(
        {
            "mappings": [
                {
                    "legal_id": legal_id,
                    "country": "us",
                    "mapping_type": "direct_variable",
                    "policyengine_variable": "snap",
                    "entity": "spm_unit",
                    "period": "month",
                    "unit": "USD",
                    "comparison": "money",
                }
                for legal_id in legal_ids
            ]
        }
    )


@pytest.mark.parametrize(
    ("files", "message"),
    [
        (None, "Registry directory missing"),
        ({}, "no mappings for country 'us'"),
        ({"uk.yaml": "mappings: []\n"}, "no mappings for country 'us'"),
        ({"us.yaml": ""}, "no mappings for country 'us'"),
        ({"us.yaml": "mappings: [\n"}, "Undecodable registry file us.yaml"),
        ({"us.yaml": "mappings: []\nmappings: []\n"}, "duplicate key"),
        ({"us.yaml": "- a\n"}, "not a mapping"),
    ],
)
def test_cli_refuses_a_missing_empty_or_undecodable_registry(
    tmp_path: Path, capsys, files: dict | None, message: str
) -> None:
    (tmp_path / DC).parent.mkdir(parents=True)
    (tmp_path / DC).write_bytes(_module(_derived("x")))
    mappings = tmp_path / "mappings"
    if files is not None:
        mappings.mkdir()
        for name, text in files.items():
            (mappings / name).write_text(text)
    code = oc.main(["--root", str(tmp_path), "--mappings-dir", str(mappings), DC])
    assert code == 2
    error = json.loads(capsys.readouterr().err)
    assert message in error["error"]
    assert error["schema"] == oc.SCHEMA


def test_cli_custom_registry_changes_the_result(tmp_path: Path, capsys) -> None:
    (tmp_path / DC).parent.mkdir(parents=True)
    (tmp_path / DC).write_bytes(_module(_derived("benefit")))
    mappings = tmp_path / "mappings"
    mappings.mkdir()
    (mappings / "us.yaml").write_text(
        _mapping_file("us-dc:statutes/4/4-261/04#benefit")
    )
    assert oc.main(["--root", str(tmp_path), "--json", DC]) == 0
    packaged = json.loads(capsys.readouterr().out)
    assert packaged["items"][0]["class"] != "comparable:direct_variable"
    assert packaged["registry"]["source"].startswith("package:")
    code = oc.main(
        ["--root", str(tmp_path), "--mappings-dir", str(mappings), "--json", DC]
    )
    custom = json.loads(capsys.readouterr().out)
    assert code == 0
    assert custom["items"][0]["class"] == "comparable:direct_variable"
    assert custom["items"][0]["decided"] is True
    assert custom["registry"]["source"] == "checkout:mappings"
    assert custom["registry"]["files"] == ["us.yaml"]
    assert custom["registry"]["exact_entries"] == 1
    assert custom["registry"]["revision"] is None
    assert str(tmp_path) not in json.dumps(custom)


def test_rulespec_yaml_is_strict_yaml_12() -> None:
    payload = oc.load_rulespec_yaml(
        b"a: yes\nb: 010\nc: 0o17\nd: 1_000\ne: 2026-01-01\nf: on\ng: true\n", "t"
    )
    assert payload == {
        "a": "yes",
        "b": 10,
        "c": 15,
        "d": "1_000",
        "e": "2026-01-01",
        "f": "on",
        "g": True,
    }
    for text in (
        b"a: 1\na: 2\n",
        b"x: &a {b: 1}\ny:\n  <<: *a\n",
        b"rules: [\n",
        b"\xff\xfe",
    ):
        with pytest.raises(oc.OracleClassificationError, match="Unreadable"):
            oc.load_rulespec_yaml(text, "t")


def test_module_decoding_refuses_duplicates_and_reads_names_as_text() -> None:
    duplicate = (
        b"rules:\n- name: amount_a\n  name: amount_b\n  kind: parameter\n"
        b"  dtype: Money\n  versions:\n  - effective_from: '2026-01-01'\n"
        b"    formula: '100'\n"
    )
    with pytest.raises(oc.OracleClassificationError, match="duplicate key"):
        oc.classify_modules({DC: duplicate}, registry=EMPTY, rule_index={})
    text = (
        b"rules:\n- name: yes\n  kind: derived\n  dtype: Money\n"
        b"- name: octal_amount\n  kind: parameter\n  dtype: Money\n  versions:\n"
        b"  - effective_from: 2026-01-01\n    formula: 010\n"
    )
    report = oc.classify_modules({DC: text}, registry=EMPTY, rule_index={})
    assert [item["rule_name"] for item in report["items"]] == ["yes", "octal_amount"]
    outputs = oc.module_outputs(DC, oc.load_rulespec_yaml(text, DC))
    assert oc.constant_versions(outputs[1].rule) == (("2026-01-01", 10.0),)
    with pytest.raises(oc.OracleClassificationError, match="not a string"):
        oc.classify_modules(
            {DC: b"rules:\n- name: true\n  kind: derived\n"},
            registry=EMPTY,
            rule_index={},
        )


def test_cli_refuses_a_revision_that_looks_like_an_option(
    tmp_path: Path, capsys
) -> None:
    target = tmp_path / "written"
    for rev in (f"--output={target}", "-p", "HEAD extra"):
        assert oc.main(["--root", str(tmp_path), f"--rev={rev}", DC]) == 2
        assert "Refused Git revision" in json.loads(capsys.readouterr().err)["error"]
    assert not target.exists()
    with pytest.raises(oc.OracleClassificationError):
        oc.read_module_bytes(tmp_path, DC, "--output=x")


def test_report_names_the_code_and_is_deterministic(tmp_path: Path, capsys) -> None:
    root = tmp_path / "rulespec"
    (root / DC).parent.mkdir(parents=True)
    (root / DC).write_bytes(_module(_derived("benefit")))
    out = tmp_path / "reports" / "classes.json"
    out.parent.mkdir()
    assert oc.main(["--root", str(root), "--output", str(out), DC]) == 0
    assert "Classifier code: sha256" in capsys.readouterr().out
    first = out.read_bytes()
    assert oc.main(["--root", str(root), "--json", DC]) == 0
    assert capsys.readouterr().out.encode() == first
    assert oc.main(["--root", str(root), "--output", str(out), DC]) == 0
    assert out.read_bytes() == first
    report = json.loads(first)
    assert first == oc.serialize_report(report)
    code = report["classifier_code"]
    assert set(code["files"]) == {
        "axiom_encode/oracle_classification.py",
        "axiom_encode/oracles/policyengine/classifier.py",
        "axiom_oracles/bridges/registry.py",
        "axiom_oracles/bridges/coverage.py",
        "axiom_oracles/bridges/adapters.py",
    }
    assert len(code["sha256"]) == 64
    assert str(tmp_path) not in first.decode()


def test_output_inside_the_checkout_is_refused(tmp_path: Path, capsys) -> None:
    (tmp_path / DC).parent.mkdir(parents=True)
    (tmp_path / DC).write_bytes(_module(_derived("benefit")))
    for target in (tmp_path / "report.json", tmp_path / "us-dc" / "x.json"):
        assert oc.main(["--root", str(tmp_path), "--output", str(target), DC]) == 2
        assert "outside" not in capsys.readouterr().out
        assert not target.exists()
    missing = tmp_path.parent / "no-such-dir" / "r.json"
    assert oc.main(["--root", str(tmp_path), "--output", str(missing), DC]) == 2
