"""Tests for ``axiom-encode programs assemble`` (dry run)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa

FEDERAL = "us/regulations/7-cfr/999/1.yaml"
STATE = "us-xx/policies/agency/manual"


def _rule(name, entity, dtype, formula, kind="derived", period="Month", unit=None):
    rule = {"name": name, "kind": kind, "dtype": dtype}
    if kind != "parameter":
        rule.update({"entity": entity, "period": period})
    if unit:
        rule["unit"] = unit
    rule["versions"] = [{"effective_from": "2026-01-01", "formula": formula}]
    return rule


def _module(citation, rules, kind=None, imports=None):
    module = {"source_verification": {"corpus_citation_path": citation}}
    if kind:
        module["kind"] = kind
    payload = {"format": "rulespec/v1", "module": module}
    if imports:
        payload["imports"] = imports
    payload["rules"] = rules
    return payload


def _write(root: Path, rel: str, payload) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _tree(root: Path, *, order=None) -> None:
    files = {
        # Federal rules: the benefit reads three slots.
        FEDERAL: _module(
            "us/regulation/7/999/1",
            [
                _rule("base_amount", None, "Money", "100", kind="parameter"),
                _rule(
                    "benefit",
                    "Household",
                    "Money",
                    "if eligible: base_amount + state_allowance else: 0",
                    unit="USD",
                ),
                _rule("eligible", "Household", "Judgment", "state_eligible"),
            ],
        ),
        # Defines the slot by its own name: a by-name fill.
        f"{STATE}/allowance.yaml": _module(
            "us-xx/manual/agency/allowance",
            [_rule("state_allowance", "Household", "Money", "rent_paid", unit="USD")],
        ),
        # Defines the eligibility test under another name: an alias candidate.
        f"{STATE}/eligibility.yaml": _module(
            "us-xx/manual/agency/eligibility",
            [_rule("xx_unit_passes_test", "Household", "Judgment", "income_low")],
        ),
        # Per payment amount: no output reads it.
        f"{STATE}/payments.yaml": _module(
            "us-xx/manual/agency/payments",
            [
                _rule(
                    "payment_allowed_amount", "Payment", "Money", "amount", unit="USD"
                ),
                _rule("xx_unit_rate", None, "Rate", "0.5", kind="parameter"),
            ],
        ),
        # The hand-written root composition that defines the outputs.
        f"{STATE}/root.yaml": _module(
            "us-xx/manual/agency/root",
            [_rule("program_benefit", "Household", "Money", "benefit", unit="USD")],
            kind="composition",
            imports=["us:regulations/7-cfr/999/1"],
        ),
    }
    for rel in order or sorted(files):
        _write(root, rel, files[rel])
    _write(
        root,
        "programs/us-xx/snap/fy-2026.yaml",
        {
            "program": "us-xx/snap",
            "period": "2026-01",
            "outputs": ["program_benefit"],
            "scope": {
                "federal": ["regulations/7-cfr/999/1"],
                "state": [
                    "policies/agency/manual/root",
                    "policies/agency/manual/allowance",
                    "policies/agency/manual/eligibility",
                    "policies/agency/manual/payments",
                ],
            },
            "transformations": [
                {
                    "pattern": "all_of",
                    "name": "state_eligible",
                    "effective_from": "2026-01-01",
                    "entity": "Household",
                    "dtype": "Judgment",
                    "period": "Month",
                    "source": "hand",
                    "conditions": ["xx_unit_passes_test", "resident"],
                }
            ],
        },
    )


def _slot_map(path: Path, fills=None, unfilled=None) -> Path:
    payload = {
        "schema": pa.SLOT_MAP_SCHEMA,
        "program": "us-xx/snap",
        "period": "2026-01",
        "program_file": "programs/us-xx/snap/fy-2026.yaml",
        "effective_from": "2026-01-01",
        "outputs": ["program_benefit"],
        "roots": ["us-xx:policies/agency/manual/root"],
        "pool": ["us-xx:policies/agency", "us:regulations/7-cfr"],
        "report_unread": ["us-xx:policies/agency"],
        "fills": fills
        if fills is not None
        else [
            {
                "slot": "state_eligible",
                "op": "alias",
                "from": "us-xx:policies/agency/manual/eligibility#xx_unit_passes_test",
                "stated_by": "us-xx/manual/agency/eligibility",
            }
        ],
    }
    if unfilled is not None:
        payload["unfilled"] = unfilled
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return path


def _assemble(root: Path, slot_map: Path) -> pa.Assembly:
    loaded = pa.load_slot_map(slot_map)
    prefixes = sorted({*loaded.pool, *loaded.roots, *loaded.report_unread})
    return pa.assemble(loaded, pa.index_modules(root, prefixes))


def _twins(root: Path) -> None:
    """Extra candidate sources that only the known-bad cases name."""
    untyped = _rule("xx_untyped_test", "Household", "Judgment", "income_low")
    del untyped["dtype"]
    relation = _rule("xx_members", "Household", "Judgment", "member_of")
    relation["kind"] = "data_relation"
    _write(
        root,
        f"{STATE}/twins.yaml",
        _module(
            "us-xx/manual/agency/twins",
            [
                _rule("xx_other_test", "Household", "Judgment", "income_low"),
                _rule(
                    "xx_daily_test", "Household", "Judgment", "income_low", period="Day"
                ),
                untyped,
                relation,
                _rule("xx_rent_a", "Household", "Money", "rent_a", unit="USD"),
                _rule("xx_rent_b", "Household", "Money", "rent_b", unit="USD"),
            ],
        ),
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "rulespec-us"
    _tree(root)
    return root


def test_by_name_fill_and_alias_make_modules_read(repo: Path, tmp_path: Path) -> None:
    result = _assemble(repo, _slot_map(tmp_path / "slots.yaml"))

    assert result.refusals == []
    report = result.report
    assert report["fills"]["by_name"] == {
        "state_allowance": "us-xx:policies/agency/manual/allowance"
    }
    assert report["fills"]["accepted"] == {
        "state_eligible": [
            "us-xx:policies/agency/manual/eligibility#xx_unit_passes_test"
        ]
    }
    assert report["scope"] == [
        "us-xx:policies/agency/manual/allowance",
        "us-xx:policies/agency/manual/eligibility",
        "us-xx:policies/agency/manual/root",
        "us:regulations/7-cfr/999/1",
    ]
    spec = result.spec
    assert spec["transformations"] == [
        {
            "pattern": "all_of",
            "name": "state_eligible",
            "effective_from": "2026-01-01",
            "entity": "Household",
            "dtype": "Judgment",
            "period": "Month",
            "source": (
                "axiom-encode programs assemble: alias state_eligible <- "
                "us-xx:policies/agency/manual/eligibility#xx_unit_passes_test "
                "(stated by us-xx/manual/agency/eligibility)"
            ),
            "conditions": ["xx_unit_passes_test"],
        }
    ]
    assert report["wiring_nodes"] == [
        {
            "slot": "state_eligible",
            "op": "alias",
            "rules": ["xx_unit_passes_test"],
            "cause": "name mismatch: us-xx:policies/agency/manual/eligibility"
            "#xx_unit_passes_test fills slot state_eligible",
            "removed_by": "re-encode of us-xx/manual/agency/eligibility naming the "
            "rule 'state_eligible' (entity Household, period Month)",
        }
    ]
    assert sorted(slot["slot"] for slot in report["unfilled_slots"]) == [
        "income_low",
        "rent_paid",
    ]


def test_an_unread_landed_module_is_reported(repo: Path, tmp_path: Path) -> None:
    result = _assemble(repo, _slot_map(tmp_path / "slots.yaml"))

    unread = result.report["unread_landed_modules"]
    assert [item["module"] for item in unread] == [
        "us-xx:policies/agency/manual/payments"
    ]
    assert unread[0]["entities"] == ["Payment"]
    assert unread[0]["in_scope"] is False


@pytest.mark.parametrize(
    ("fill", "reason"),
    [
        (
            {
                "slot": "state_eligible",
                "op": "all_of",
                "from": [
                    "us-xx:policies/agency/manual/eligibility#xx_unit_passes_test"
                ],
                "stated_by": "us-xx/manual/agency/eligibility",
            },
            "not in the closed set",
        ),
        (
            {
                "slot": "state_eligible",
                "op": "formula",
                "from": "us-xx:policies/agency/manual/eligibility#xx_unit_passes_test",
                "stated_by": "us-xx/manual/agency/eligibility",
            },
            "not in the closed set",
        ),
        (
            {
                "slot": "state_eligible",
                "op": "alias",
                "from": "us-xx:policies/agency/manual/payments#xx_unit_rate",
                "stated_by": "us-xx/manual/agency/payments",
            },
            "is a parameter",
        ),
        (
            {
                "slot": "state_eligible",
                "op": "alias",
                "from": "us-xx:policies/agency/manual/eligibility#xx_unit_passes_test",
            },
            "no stated_by",
        ),
        (
            {
                "slot": "state_eligible",
                "op": "alias",
                "from": "us-xx:policies/agency/manual/eligibility#xx_unit_passes_test",
                "stated_by": "us-xx/manual/agency/payments",
            },
            "neither the unit of a source module",
        ),
        (
            {
                "slot": "state_eligible",
                "op": "alias",
                "from": "us-xx:policies/agency/manual/payments#payment_allowed_amount",
                "stated_by": "us-xx/manual/agency/payments",
            },
            "a read across entities needs an encoded aggregation",
        ),
        (
            {
                "slot": "state_eligible",
                "op": "sum",
                "from": [
                    "us-xx:policies/agency/manual/eligibility#xx_unit_passes_test",
                    "us-xx:policies/agency/manual/allowance#state_allowance",
                ],
                "stated_by": "us-xx/manual/agency/eligibility",
            },
            "sum adds Money rules",
        ),
        (
            {
                "slot": "state_eligible",
                "op": "alias",
                "from": "us-xx:policies/agency/manual/root#program_benefit",
                "stated_by": "us-xx/manual/agency/root",
            },
            "has no provision home",
        ),
        (
            {
                "slot": "state_allowance",
                "op": "alias",
                "from": "us-xx:policies/agency/manual/eligibility#xx_unit_passes_test",
                "stated_by": "us-xx/manual/agency/eligibility",
            },
            "overriding a defined name is legal content",
        ),
        (
            {
                "slot": "state_eligible",
                "op": "sum",
                "from": [
                    "us-xx:policies/agency/manual/eligibility#xx_unit_passes_test",
                    "us-xx:policies/agency/manual/twins#xx_other_test",
                ],
                "stated_by": "us-xx/manual/agency/eligibility",
            },
            "sum adds Money rules",
        ),
        (
            {
                "slot": "state_eligible",
                "op": "sum",
                "from": [
                    "us-xx:policies/agency/manual/allowance#state_allowance",
                    "us-xx:policies/agency/manual/allowance#state_allowance",
                ],
                "stated_by": "us-xx/manual/agency/allowance",
            },
            "repeating a term is arithmetic",
        ),
        (
            {
                "slot": "state_eligible",
                "op": "alias",
                "from": "us-xx:policies/agency/manual/twins#xx_daily_test",
                "stated_by": "us-xx/manual/agency/twins",
            },
            "has period Day",
        ),
        (
            {
                "slot": "state_eligible",
                "op": "alias",
                "from": "us-xx:policies/agency/manual/twins#xx_untyped_test",
                "stated_by": "us-xx/manual/agency/twins",
            },
            "declares no dtype",
        ),
        (
            {
                "slot": "state_eligible",
                "op": "alias",
                "from": "us-xx:policies/agency/manual/twins#xx_members",
                "stated_by": "us-xx/manual/agency/twins",
            },
            "not a derived rule",
        ),
        (
            {
                "slot": "state_eligible",
                "op": "alias",
                "from": [
                    "us-xx:policies/agency/manual/eligibility#xx_unit_passes_test",
                    "us-xx:policies/agency/manual/twins#xx_other_test",
                ],
                "stated_by": "us-xx/manual/agency/eligibility",
            },
            "alias names exactly one source",
        ),
        (
            {
                "slot": "rent_paid",
                "op": "sum",
                "from": ["us-xx:policies/agency/manual/twins#xx_rent_a"],
                "stated_by": "us-xx/manual/agency/twins",
            },
            "sum names two or more sources",
        ),
        (
            {
                "slot": "state_eligible",
                "op": "select",
                "from": "us-xx:policies/agency/manual/eligibility#xx_unit_passes_test",
                "stated_by": "us-xx/manual/agency/eligibility",
            },
            "select names one source rule whose name is the slot name",
        ),
    ],
)
def test_a_transformation_with_legal_content_is_refused(
    repo: Path, tmp_path: Path, fill, reason: str
) -> None:
    _twins(repo)
    result = _assemble(repo, _slot_map(tmp_path / "slots.yaml", fills=[fill]))

    assert len(result.refusals) == 1
    assert reason in result.refusals[0].reason
    assert "transformations" not in result.spec


def test_output_is_byte_reproducible_across_runs_and_checkouts(
    tmp_path: Path,
) -> None:
    first_root = tmp_path / "a" / "rulespec-us"
    second_root = tmp_path / "b" / "rulespec-us"
    _tree(first_root)
    files = sorted(
        p.relative_to(first_root).as_posix()
        for p in first_root.rglob("*.yaml")
        if not p.as_posix().endswith("fy-2026.yaml")
    )
    _tree(second_root, order=list(reversed(files)))
    slots = _slot_map(tmp_path / "slots.yaml")

    one = _assemble(first_root, slots)
    two = _assemble(first_root, slots)
    three = _assemble(second_root, slots)

    assert one.text == two.text == three.text
    assert one.report["program_sha256"] == hashlib.sha256(one.text).hexdigest()
    assert one.text.startswith(b"# GENERATED by `axiom-encode programs assemble`")


def test_comparison_maps_each_removed_hand_node(repo: Path, tmp_path: Path) -> None:
    slots = _slot_map(
        tmp_path / "slots.yaml",
        fills=[],
        unfilled=[
            {"slot": "state_eligible", "unit": "us-xx/manual/agency/eligibility"}
        ],
    )
    loaded = pa.load_slot_map(slots)
    modules = pa.index_modules(
        repo, sorted({*loaded.pool, *loaded.roots, *loaded.report_unread})
    )
    result = pa.assemble(loaded, modules)
    comparison = pa.compare(
        loaded, modules, result, repo / "programs/us-xx/snap/fy-2026.yaml"
    )

    assert comparison["hand_written_transformations"] == [
        {
            "name": "state_eligible",
            "pattern": "all_of",
            "status": "removed",
            "replaced_by": "unfilled: unit us-xx/manual/agency/eligibility",
        }
    ]
    # Without the alias, the eligibility module is read by no output either.
    assert comparison["scope_removed"] == [
        "us-xx:policies/agency/manual/eligibility",
        "us-xx:policies/agency/manual/payments",
    ]
    assert comparison["reach_before"]["by_kind"] == {
        "hand-written composition": 1,
        "provision": 4,
        "wiring": 1,
    }
    assert "-  - xx_unit_passes_test" in comparison["diff"]


def test_ambiguous_by_name_is_not_filled_until_selected(
    repo: Path, tmp_path: Path
) -> None:
    _write(
        repo,
        f"{STATE}/allowance-twin.yaml",
        _module(
            "us-xx/manual/agency/allowance-twin",
            [_rule("state_allowance", "Household", "Money", "rent_owed", unit="USD")],
        ),
    )
    plain = _assemble(repo, _slot_map(tmp_path / "slots.yaml"))
    slot = next(
        item
        for item in plain.report["unfilled_slots"]
        if item["slot"] == "state_allowance"
    )
    assert slot["ambiguous_producers"] == [
        "us-xx:policies/agency/manual/allowance",
        "us-xx:policies/agency/manual/allowance-twin",
    ]

    fills = [
        {
            "slot": "state_allowance",
            "op": "select",
            "from": "us-xx:policies/agency/manual/allowance-twin#state_allowance",
            "stated_by": "us-xx/manual/agency/allowance-twin",
        }
    ]
    chosen = _assemble(repo, _slot_map(tmp_path / "slots2.yaml", fills=fills))
    assert chosen.refusals == []
    assert "us-xx:policies/agency/manual/allowance-twin" in chosen.report["scope"]
    assert "us-xx:policies/agency/manual/allowance" not in chosen.report["scope"]


def test_same_name_on_another_entity_is_reported_not_filled(
    repo: Path, tmp_path: Path
) -> None:
    _write(
        repo,
        f"{STATE}/allowance.yaml",
        _module(
            "us-xx/manual/agency/allowance",
            [_rule("state_allowance", "Payment", "Money", "rent_paid", unit="USD")],
        ),
    )
    result = _assemble(repo, _slot_map(tmp_path / "slots.yaml"))

    slot = next(
        item
        for item in result.report["unfilled_slots"]
        if item["slot"] == "state_allowance"
    )
    assert slot["same_name_other_entity"] == [
        "us-xx:policies/agency/manual/allowance (Payment)"
    ]
    assert result.report["fills"]["by_name"] == {}


def test_slot_map_schema_is_closed(tmp_path: Path) -> None:
    path = _slot_map(tmp_path / "slots.yaml")
    payload = yaml.safe_load(path.read_text())
    payload["transformations"] = []
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(pa.AssembleError, match="unknown keys: transformations"):
        pa.load_slot_map(path)


def test_cli_is_dry_run_only_and_never_writes_into_the_checkout(
    repo: Path, tmp_path: Path, capsys
) -> None:
    slots = _slot_map(tmp_path / "slots.yaml")
    before = {p: p.read_bytes() for p in sorted(repo.rglob("*")) if p.is_file()}
    base = ["assemble", "--root", str(repo), "--slot-map", str(slots)]

    assert pa.run_programs(base) == 2
    assert pa.run_programs([*base, "--dry-run", "--emit", str(repo / "x.yaml")]) == 2

    out = tmp_path / "generated.yaml"
    report = tmp_path / "report.json"
    assert (
        pa.run_programs([*base, "--dry-run", "--emit", str(out), "--json", str(report)])
        == 0
    )
    after = {p: p.read_bytes() for p in sorted(repo.rglob("*")) if p.is_file()}
    assert after == before
    payload = json.loads(report.read_text())
    assert payload["schema"] == pa.REPORT_SCHEMA
    assert payload["program_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert "comparison" in payload
    assert "landed modules that no output reads: 1" in capsys.readouterr().out


def test_cli_exits_1_on_a_refusal(repo: Path, tmp_path: Path) -> None:
    fills = [
        {
            "slot": "state_eligible",
            "op": "any_of",
            "from": ["us-xx:policies/agency/manual/eligibility#xx_unit_passes_test"],
            "stated_by": "us-xx/manual/agency/eligibility",
        }
    ]
    slots = _slot_map(tmp_path / "slots.yaml", fills=fills)
    assert (
        pa.run_programs(
            ["assemble", "--root", str(repo), "--slot-map", str(slots), "--dry-run"]
        )
        == 1
    )


def test_a_refused_fill_changes_nothing_in_the_output(
    repo: Path, tmp_path: Path
) -> None:
    _write(
        repo,
        f"{STATE}/allowance-twin.yaml",
        _module(
            "us-xx/manual/agency/allowance-twin",
            [_rule("state_allowance", "Household", "Money", "rent_owed", unit="USD")],
        ),
    )
    fills = [
        {
            # Refused (stated_by names no source or reader unit).
            "slot": "state_allowance",
            "op": "select",
            "from": "us-xx:policies/agency/manual/allowance-twin#state_allowance",
            "stated_by": "us-xx/manual/agency/payments",
        },
        {
            # Refused (not in the closed set); its module also defines
            # state_allowance, which must not bind through the refused fill.
            "slot": "state_eligible",
            "op": "formula",
            "from": "us-xx:policies/agency/manual/allowance-twin#state_allowance",
            "stated_by": "us-xx/manual/agency/allowance-twin",
        },
    ]
    result = _assemble(repo, _slot_map(tmp_path / "slots.yaml", fills=fills))

    assert [item.slot for item in result.refusals] == [
        "state_allowance",
        "state_eligible",
    ]
    for target in ("allowance", "allowance-twin"):
        assert f"us-xx:policies/agency/manual/{target}" not in result.report["scope"]
    assert "transformations" not in result.spec
    slot = next(
        item
        for item in result.report["unfilled_slots"]
        if item["slot"] == "state_allowance"
    )
    assert len(slot["ambiguous_producers"]) == 2


def test_a_select_across_entities_is_refused(repo: Path, tmp_path: Path) -> None:
    _write(
        repo,
        f"{STATE}/allowance.yaml",
        _module(
            "us-xx/manual/agency/allowance",
            [_rule("state_allowance", "Person", "Money", "rent_paid", unit="USD")],
        ),
    )
    fills = [
        {
            "slot": "state_allowance",
            "op": "select",
            "from": "us-xx:policies/agency/manual/allowance#state_allowance",
            "stated_by": "us-xx/manual/agency/allowance",
        }
    ]
    result = _assemble(repo, _slot_map(tmp_path / "slots.yaml", fills=fills))

    assert len(result.refusals) == 1
    assert "needs an encoded aggregation" in result.refusals[0].reason
    assert "us-xx:policies/agency/manual/allowance" not in result.report["scope"]


def test_a_slot_read_on_two_entities_is_not_filled_by_name(
    repo: Path, tmp_path: Path
) -> None:
    _write(
        repo,
        FEDERAL,
        _module(
            "us/regulation/7/999/1",
            [
                _rule("base_amount", None, "Money", "100", kind="parameter"),
                _rule(
                    "benefit",
                    "Household",
                    "Money",
                    "if eligible: base_amount + state_allowance + z_part else: 0",
                    unit="USD",
                ),
                _rule("eligible", "Household", "Judgment", "state_eligible"),
                _rule("z_part", "Person", "Money", "state_allowance", unit="USD"),
            ],
        ),
    )
    result = _assemble(repo, _slot_map(tmp_path / "slots.yaml"))

    # z_part sorts after the slot: the decision must wait for every reader.
    assert result.report["fills"]["by_name"] == {}
    assert "us-xx:policies/agency/manual/allowance" not in result.report["scope"]
    slot = next(
        item
        for item in result.report["unfilled_slots"]
        if item["slot"] == "state_allowance"
    )
    assert slot["read_on_entities"] == ["Household", "Person"]


def test_a_chained_fill_is_checked_once_its_readers_are_on_the_path(
    repo: Path, tmp_path: Path
) -> None:
    _write(
        repo,
        f"{STATE}/income.yaml",
        _module(
            "us-xx/manual/agency/income",
            [_rule("xx_income_is_low", "Household", "Judgment", "earned_income")],
        ),
    )
    fills = [
        {
            "slot": "state_eligible",
            "op": "alias",
            "from": "us-xx:policies/agency/manual/eligibility#xx_unit_passes_test",
            "stated_by": "us-xx/manual/agency/eligibility",
        },
        {
            # Read only by the source of the first fill.
            "slot": "income_low",
            "op": "alias",
            "from": "us-xx:policies/agency/manual/income#xx_income_is_low",
            "stated_by": "us-xx/manual/agency/income",
        },
    ]
    result = _assemble(repo, _slot_map(tmp_path / "slots.yaml", fills=fills))

    assert result.refusals == []
    assert result.report["unused_fills"] == []
    assert sorted(result.report["fills"]["accepted"]) == [
        "income_low",
        "state_eligible",
    ]
    assert "us-xx:policies/agency/manual/income" in result.report["scope"]


def test_a_name_defined_twice_in_the_program_is_refused(
    repo: Path, tmp_path: Path
) -> None:
    _write(
        repo,
        f"{STATE}/allowance.yaml",
        _module(
            "us-xx/manual/agency/allowance",
            [
                _rule("state_allowance", "Household", "Money", "rent_paid", unit="USD"),
                _rule("base_amount", None, "Money", "200", kind="parameter"),
            ],
        ),
    )
    result = _assemble(repo, _slot_map(tmp_path / "slots.yaml"))

    assert [(item.slot, item.op) for item in result.refusals] == [
        ("base_amount", "scope")
    ]


def test_cli_refuses_a_json_report_inside_the_checkout(
    repo: Path, tmp_path: Path
) -> None:
    slots = _slot_map(tmp_path / "slots.yaml")
    argv = ["assemble", "--root", str(repo), "--slot-map", str(slots), "--dry-run"]
    assert pa.run_programs([*argv, "--json", str(repo / "report.json")]) == 2
    assert not (repo / "report.json").exists()


def _probe_tree(root: Path, files: dict) -> None:
    for rel, payload in files.items():
        _write(root, rel, payload)


def _probe_slots(path: Path, fills) -> Path:
    path.write_text(
        yaml.safe_dump(
            {
                "schema": pa.SLOT_MAP_SCHEMA,
                "program": "us-xx/snap",
                "period": "2026-01",
                "program_file": "programs/us-xx/snap/fy-2026.yaml",
                "effective_from": "2026-01-01",
                "outputs": ["out"],
                "roots": ["us-xx:policies/agency/manual/root"],
                "pool": ["us-xx:policies/agency", "us:regulations/7-cfr"],
                "report_unread": ["us-xx:policies/agency"],
                "fills": fills,
            },
            sort_keys=False,
        )
    )
    return path


def _fill(slot, ref, unit, op="alias"):
    return {
        "slot": slot,
        "op": op,
        "from": f"us-xx:policies/agency/manual/{ref}",
        "stated_by": unit,
    }


def _money(name, entity, formula):
    return _rule(name, entity, "Money", formula, unit="USD")


def test_a_fill_refused_late_does_not_decide_other_fills(tmp_path: Path) -> None:
    # Fill x brings a Person reader of a_slot (a is refused); fill a would bring
    # a Person reader of b_slot. Once a is out, b has Household readers only.
    root = tmp_path / "rulespec-us"
    _probe_tree(
        root,
        {
            f"{STATE}/root.yaml": _module(
                "r",
                [_money("out", "Household", "a_slot + x_slot + b_slot")],
                kind="composition",
            ),
            f"{STATE}/mx.yaml": _module(
                "mx",
                [
                    _money("x_src", "Household", "p_helper"),
                    _money("p_helper", "Person", "a_slot"),
                ],
            ),
            f"{STATE}/ma.yaml": _module(
                "ma",
                [
                    _money("a_src", "Household", "q_helper"),
                    _money("q_helper", "Person", "b_slot"),
                ],
            ),
            f"{STATE}/mb.yaml": _module("mb", [_money("b_src", "Household", "w")]),
        },
    )
    fills = [
        _fill("x_slot", "mx#x_src", "mx"),
        _fill("a_slot", "ma#a_src", "ma"),
        _fill("b_slot", "mb#b_src", "mb"),
    ]
    result = _assemble(root, _probe_slots(tmp_path / "s.yaml", fills))

    assert [item.slot for item in result.refusals] == ["a_slot"]
    assert sorted(result.report["fills"]["accepted"]) == ["b_slot", "x_slot"]
    assert "us-xx:policies/agency/manual/ma" not in result.report["scope"]


def test_a_fill_whose_module_redefines_a_program_name_is_refused(
    tmp_path: Path,
) -> None:
    root = tmp_path / "rulespec-us"
    _probe_tree(
        root,
        {
            f"{STATE}/root.yaml": _module(
                "r",
                [
                    _money("out", "Household", "n_name + k"),
                    _money("n_name", "Household", "a_slot"),
                    _rule("k", None, "Money", "1", kind="parameter"),
                ],
                kind="composition",
            ),
            # Defines n_name too: accepting the fill would unbind n_name.
            f"{STATE}/ma.yaml": _module(
                "ma",
                [
                    _money("a_src", "Household", "w"),
                    _money("n_name", "Household", "z"),
                    _rule("k", None, "Money", "2", kind="parameter"),
                ],
            ),
        },
    )
    result = _assemble(
        root, _probe_slots(tmp_path / "s.yaml", [_fill("a_slot", "ma#a_src", "ma")])
    )

    assert len(result.refusals) == 1
    assert result.refusals[0].reason.endswith(
        "k (us-xx:policies/agency/manual/ma, "
        "us-xx:policies/agency/manual/root), n_name (us-xx:policies/agency/manual/ma, "
        "us-xx:policies/agency/manual/root)"
    )
    assert result.report["scope"] == ["us-xx:policies/agency/manual/root"]


def test_a_select_over_a_defined_name_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "rulespec-us"
    _probe_tree(
        root,
        {
            f"{STATE}/root.yaml": _module(
                "r",
                [
                    _money("out", "Household", "s_name"),
                    _money("s_name", "Household", "y"),
                ],
                kind="composition",
            ),
            f"{STATE}/ms.yaml": _module("ms", [_money("s_name", "Household", "z")]),
        },
    )
    fills = [_fill("s_name", "ms#s_name", "ms", op="select")]
    result = _assemble(root, _probe_slots(tmp_path / "s.yaml", fills))

    assert len(result.refusals) == 1
    assert "overriding a defined name" in result.refusals[0].reason
    assert result.report["scope"] == ["us-xx:policies/agency/manual/root"]


def test_formula_keywords_are_not_rule_names() -> None:
    formula = (
        "match filing_status:\n"
        "  case single: entity_total from period_start to period_end\n"
    )
    assert pa.formula_reads(formula) == {"filing_status", "single", "entity_total"}


def test_comparison_shows_refusal_reasons_and_dropped_settings(
    repo: Path, tmp_path: Path
) -> None:
    hand = repo / "programs/us-xx/snap/fy-2026.yaml"
    payload = yaml.safe_load(hand.read_text())
    payload["auto_gate_outputs"] = True
    hand.write_text(yaml.safe_dump(payload, sort_keys=False))
    fills = [
        {
            "slot": "state_eligible",
            "op": "any_of",
            "from": ["us-xx:policies/agency/manual/eligibility#xx_unit_passes_test"],
            "stated_by": "us-xx/manual/agency/eligibility",
        }
    ]
    loaded = pa.load_slot_map(_slot_map(tmp_path / "slots.yaml", fills=fills))
    modules = pa.index_modules(
        repo, sorted({*loaded.pool, *loaded.roots, *loaded.report_unread})
    )
    comparison = pa.compare(loaded, modules, pa.assemble(loaded, modules), hand)

    assert comparison["removed_settings"] == ["auto_gate_outputs"]
    [node] = comparison["hand_written_transformations"]
    assert node["replaced_by"].startswith("unfilled: fill refused (operation 'any_of'")


def test_a_sum_of_money_rules_is_accepted(repo: Path, tmp_path: Path) -> None:
    _twins(repo)
    fills = [
        {
            "slot": "rent_paid",
            "op": "sum",
            "from": [
                "us-xx:policies/agency/manual/twins#xx_rent_a",
                "us-xx:policies/agency/manual/twins#xx_rent_b",
            ],
            "stated_by": "us-xx/manual/agency/twins",
        }
    ]
    result = _assemble(repo, _slot_map(tmp_path / "slots.yaml", fills=fills))

    assert result.refusals == []
    [item] = result.spec["transformations"]
    assert item["pattern"] == "sum_terms"
    assert item["terms"] == ["xx_rent_a", "xx_rent_b"]
    assert item["unit"] == "USD"


def test_a_fill_that_removes_its_own_readers_is_refused(tmp_path: Path) -> None:
    # Accepting the fill brings a Person reader of its own slot, which refuses
    # it, which removes that reader again.
    root = tmp_path / "rulespec-us"
    _probe_tree(
        root,
        {
            f"{STATE}/root.yaml": _module(
                "r", [_money("out", "Household", "a_slot")], kind="composition"
            ),
            f"{STATE}/ma.yaml": _module(
                "ma",
                [
                    _money("a_src", "Household", "p_helper"),
                    _money("p_helper", "Person", "a_slot"),
                ],
            ),
        },
    )
    result = _assemble(
        root, _probe_slots(tmp_path / "s.yaml", [_fill("a_slot", "ma#a_src", "ma")])
    )

    assert len(result.refusals) == 1
    assert "no stable wiring" in result.refusals[0].reason
    assert result.report["scope"] == ["us-xx:policies/agency/manual/root"]


def test_two_fills_that_exclude_each_other_keep_the_first(tmp_path: Path) -> None:
    root = tmp_path / "rulespec-us"
    _probe_tree(
        root,
        {
            f"{STATE}/root.yaml": _module(
                "r", [_money("out", "Household", "a_slot + b_slot")], kind="composition"
            ),
            f"{STATE}/ma.yaml": _module(
                "ma", [_money("a_src", "Household", "h"), _money("h", "Household", "x")]
            ),
            f"{STATE}/mb.yaml": _module(
                "mb", [_money("b_src", "Household", "h"), _money("h", "Household", "y")]
            ),
        },
    )
    first = _fill("a_slot", "ma#a_src", "ma")
    second = _fill("b_slot", "mb#b_src", "mb")
    both = _assemble(root, _probe_slots(tmp_path / "both.yaml", [first, second]))
    alone = _assemble(root, _probe_slots(tmp_path / "alone.yaml", [first]))

    assert [item.slot for item in both.refusals] == ["b_slot"]
    assert (
        "h (us-xx:policies/agency/manual/ma, us-xx:policies/agency/manual/mb)"
        in both.refusals[0].reason
    )
    assert both.spec == alone.spec


def test_a_fill_importing_outside_the_pool_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "rulespec-us"
    _probe_tree(
        root,
        {
            f"{STATE}/root.yaml": _module(
                "r", [_money("out", "Household", "a_slot")], kind="composition"
            ),
            f"{STATE}/ma.yaml": _module(
                "ma",
                [_money("a_src", "Household", "x")],
                imports=["us:statutes/26/1/a"],
            ),
        },
    )
    result = _assemble(
        root, _probe_slots(tmp_path / "s.yaml", [_fill("a_slot", "ma#a_src", "ma")])
    )

    assert len(result.refusals) == 1
    assert "us:statutes/26/1/a" in result.refusals[0].reason


def test_the_footprint_includes_what_discovery_brings(tmp_path: Path) -> None:
    # Fill a's source reads x, which only mx defines (by name); mx also
    # defines h, which fill b's module defines. b comes first and is kept.
    root = tmp_path / "rulespec-us"
    _probe_tree(
        root,
        {
            f"{STATE}/root.yaml": _module(
                "r", [_money("out", "Household", "a_slot + b_slot")], kind="composition"
            ),
            f"{STATE}/ma.yaml": _module("ma", [_money("a_src", "Household", "x")]),
            f"{STATE}/mx.yaml": _module(
                "mx", [_money("x", "Household", "w"), _money("h", "Household", "w")]
            ),
            f"{STATE}/mb.yaml": _module(
                "mb", [_money("b_src", "Household", "w"), _money("h", "Household", "w")]
            ),
        },
    )
    first = _fill("b_slot", "mb#b_src", "mb")
    second = _fill("a_slot", "ma#a_src", "ma")
    both = _assemble(root, _probe_slots(tmp_path / "both.yaml", [first, second]))
    alone = _assemble(root, _probe_slots(tmp_path / "alone.yaml", [first]))

    assert [item.slot for item in both.refusals] == ["a_slot"]
    assert (
        "h (us-xx:policies/agency/manual/mb, us-xx:policies/agency/manual/mx)"
        in both.refusals[0].reason
    )
    assert both.spec == alone.spec


def test_a_fill_clashing_with_the_program_without_fills_is_refused(
    tmp_path: Path,
) -> None:
    # md is in the program without fills (by name, for the root) and defines
    # h; fill b's module defines h too. Fill a imports md and stays valid.
    root = tmp_path / "rulespec-us"
    _probe_tree(
        root,
        {
            f"{STATE}/root.yaml": _module(
                "r",
                [_money("out", "Household", "a_slot + b_slot + d_name")],
                kind="composition",
            ),
            f"{STATE}/md.yaml": _module(
                "md",
                [_money("d_name", "Household", "w"), _money("h", "Household", "w")],
            ),
            f"{STATE}/ma.yaml": _module(
                "ma",
                [_money("a_src", "Household", "d_name")],
                imports=["us-xx:policies/agency/manual/md"],
            ),
            f"{STATE}/mb.yaml": _module(
                "mb", [_money("b_src", "Household", "w"), _money("h", "Household", "w")]
            ),
        },
    )
    fills = [_fill("b_slot", "mb#b_src", "mb"), _fill("a_slot", "ma#a_src", "ma")]
    both = _assemble(root, _probe_slots(tmp_path / "both.yaml", fills))
    alone = _assemble(root, _probe_slots(tmp_path / "alone.yaml", fills[1:]))

    assert [item.slot for item in both.refusals] == ["b_slot"]
    assert (
        "h (us-xx:policies/agency/manual/mb, us-xx:policies/agency/manual/md)"
        in both.refusals[0].reason
    )
    assert both.spec == alone.spec


def test_a_module_defining_an_earlier_fill_name_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "rulespec-us"
    _probe_tree(
        root,
        {
            f"{STATE}/root.yaml": _module(
                "r", [_money("out", "Household", "a_slot + b_slot")], kind="composition"
            ),
            f"{STATE}/ma.yaml": _module("ma", [_money("a_src", "Household", "w")]),
            f"{STATE}/mb.yaml": _module(
                "mb",
                # Person: never found by name for the Household slot.
                [_money("b_src", "Household", "w"), _money("a_slot", "Person", "v")],
            ),
        },
    )
    fills = [_fill("a_slot", "ma#a_src", "ma"), _fill("b_slot", "mb#b_src", "mb")]
    result = _assemble(root, _probe_slots(tmp_path / "s.yaml", fills))

    assert [item.slot for item in result.refusals] == ["b_slot"]
    assert "a_slot (fill a_slot, us-xx:policies/agency/manual/mb)" in (
        result.refusals[0].reason
    )


def test_the_report_lists_imports_outside_the_pool(tmp_path: Path) -> None:
    root = tmp_path / "rulespec-us"
    _probe_tree(
        root,
        {
            f"{STATE}/root.yaml": _module(
                "r",
                [_money("out", "Household", "w")],
                kind="composition",
                imports=["us:statutes/26/1/a"],
            ),
        },
    )
    result = _assemble(root, _probe_slots(tmp_path / "s.yaml", []))

    assert result.report["imports_outside_pool"] == ["us:statutes/26/1/a"]


@pytest.mark.parametrize("via", ["discovery", "import"])
def test_a_fill_that_brings_a_duplicate_with_it_is_refused(
    tmp_path: Path, via: str
) -> None:
    # ma defines h; the module it brings (by name, or by import) defines h too.
    root = tmp_path / "rulespec-us"
    files = {
        f"{STATE}/root.yaml": _module(
            "r", [_money("out", "Household", "a_slot")], kind="composition"
        ),
        f"{STATE}/md.yaml": _module(
            "md", [_money("d_name", "Household", "w"), _money("h", "Household", "w")]
        ),
        f"{STATE}/ma.yaml": _module(
            "ma",
            [_money("a_src", "Household", "d_name"), _money("h", "Household", "v")],
            imports=["us-xx:policies/agency/manual/md"] if via == "import" else None,
        ),
    }
    _probe_tree(root, files)
    result = _assemble(
        root, _probe_slots(tmp_path / "s.yaml", [_fill("a_slot", "ma#a_src", "ma")])
    )

    assert [(item.slot, item.op) for item in result.refusals] == [("a_slot", "alias")]
    assert "h (us-xx:policies/agency/manual/ma, us-xx:policies/agency/manual/md)" in (
        result.refusals[0].reason
    )
    assert result.report["scope"] == ["us-xx:policies/agency/manual/root"]


def test_a_sum_wiring_node_names_the_missing_total(repo: Path, tmp_path: Path) -> None:
    _twins(repo)
    fills = [
        {
            "slot": "rent_paid",
            "op": "sum",
            "from": [
                "us-xx:policies/agency/manual/twins#xx_rent_a",
                "us-xx:policies/agency/manual/twins#xx_rent_b",
            ],
            # A reader unit states the fill; the remedy still names the source.
            "stated_by": "us-xx/manual/agency/allowance",
        }
    ]
    result = _assemble(repo, _slot_map(tmp_path / "slots.yaml", fills=fills))

    [node] = result.report["wiring_nodes"]
    assert node["cause"] == "no unit states the total; terms xx_rent_a, xx_rent_b"


@pytest.mark.parametrize("via", ["own", "import"])
def test_a_fill_whose_footprint_defines_the_slot_is_refused(
    tmp_path: Path, via: str
) -> None:
    # The source module (or a module it imports) defines a parameter with the
    # slot name: the slot would bind to it, not to the fill.
    root = tmp_path / "rulespec-us"
    slot_param = _rule("a_slot", None, "Money", "5", kind="parameter")
    files = {
        f"{STATE}/root.yaml": _module(
            "r", [_money("out", "Household", "a_slot")], kind="composition"
        ),
        f"{STATE}/ma.yaml": _module(
            "ma",
            [
                _money("a_src", "Household", "w"),
                *([slot_param] if via == "own" else []),
            ],
            imports=["us-xx:policies/agency/manual/mp"] if via == "import" else None,
        ),
    }
    if via == "import":
        files[f"{STATE}/mp.yaml"] = _module("mp", [slot_param])
    _probe_tree(root, files)
    result = _assemble(
        root, _probe_slots(tmp_path / "s.yaml", [_fill("a_slot", "ma#a_src", "ma")])
    )

    assert [item.slot for item in result.refusals] == ["a_slot"]
    assert "a_slot (" in result.refusals[0].reason
    assert "transformations" not in result.spec
    assert result.report["wiring_nodes"] == []


@pytest.mark.parametrize("reader_first", [True, False])
def test_a_chained_fill_is_accepted_in_either_order(
    repo: Path, tmp_path: Path, reader_first: bool
) -> None:
    _write(
        repo,
        f"{STATE}/income.yaml",
        _module(
            "us-xx/manual/agency/income",
            [_rule("xx_income_is_low", "Household", "Judgment", "earned_income")],
        ),
    )
    reader = {
        "slot": "state_eligible",
        "op": "alias",
        "from": "us-xx:policies/agency/manual/eligibility#xx_unit_passes_test",
        "stated_by": "us-xx/manual/agency/eligibility",
    }
    chained = {
        "slot": "income_low",
        "op": "alias",
        "from": "us-xx:policies/agency/manual/income#xx_income_is_low",
        "stated_by": "us-xx/manual/agency/income",
    }
    fills = [reader, chained] if reader_first else [chained, reader]
    result = _assemble(repo, _slot_map(tmp_path / "slots.yaml", fills=fills))

    assert result.refusals == []
    assert sorted(result.report["fills"]["accepted"]) == [
        "income_low",
        "state_eligible",
    ]


def test_an_unbound_fill_on_the_final_walk_is_refused_without_effect(
    repo: Path, tmp_path: Path, monkeypatch
) -> None:
    _twins(repo)
    sum_fill = {
        "slot": "rent_paid",
        "op": "sum",
        "from": [
            "us-xx:policies/agency/manual/twins#xx_rent_a",
            "us-xx:policies/agency/manual/twins#xx_rent_b",
        ],
        "stated_by": "us-xx/manual/agency/twins",
    }
    real = pa._unbound_fills
    calls = []

    def once(slot_map, result, accepted):
        calls.append(1)
        if len(calls) == 1:
            return [fill for fill in slot_map.fills if fill.slot == "rent_paid"]
        return real(slot_map, result, accepted)

    monkeypatch.setattr(pa, "_unbound_fills", once)
    forced = _assemble(repo, _slot_map(tmp_path / "a.yaml", fills=[sum_fill]))
    monkeypatch.setattr(pa, "_unbound_fills", real)
    without = _assemble(repo, _slot_map(tmp_path / "b.yaml", fills=[]))

    [refusal] = forced.refusals
    assert refusal.reason.startswith("the slot does not bind to the fill")
    assert forced.spec == without.spec
