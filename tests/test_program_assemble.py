"""Tests for ``axiom-encode programs assemble`` (dry run)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode.program_facts import FACTS_FILE, FACTS_SCHEMA
from tests.program_stand_in import TOOLS, without_the_tools  # noqa: F401

FEDERAL = "us/regulations/7-cfr/999/1.yaml"
STATE = "us-xx/policies/agency/manual"
#: What the made-up program asks the household for.
FACTS = {
    "income_low": ("Household", "yes or no"),
    "rent_owed": ("Household", "amount"),
    "rent_paid": ("Household", "amount"),
}
#: The page of the federal rules.
PAGE = "us/regulation/7/999/1"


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
        # Defines the slot by its own name, on the reader's page: a by-name fill.
        f"{STATE}/allowance.yaml": _module(
            PAGE,
            [_rule("state_allowance", "Household", "Money", "rent_paid", unit="USD")],
        ),
        f"{STATE}/eligibility.yaml": _module(
            PAGE, [_rule("state_eligible", "Household", "Judgment", "income_low")]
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
        # The page that defines the outputs.
        f"{STATE}/root.yaml": _module(
            "us-xx/manual/agency/root",
            [_rule("program_benefit", "Household", "Money", "benefit", unit="USD")],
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
                    "name": "income_low",
                    "effective_from": "2026-01-01",
                    "entity": "Household",
                    "dtype": "Judgment",
                    "period": "Month",
                    "source": "hand",
                    "conditions": ["earns_little", "resident"],
                }
            ],
        },
    )


def write_facts(
    root: Path,
    facts: dict[str, tuple[str, str]],
    lists: list[dict] | None = None,
    fills: dict[str, list[str] | None] | None = None,
) -> None:
    """The facts: each name with whom it is about and its kind.

    Without ``lists`` the ones that the file has stay in it. The fact that nobody
    is on a list is added to the facts. A name in several files fills all of them,
    unless ``fills`` says something else about it (``None``: nothing).
    """

    path = root.joinpath(*FACTS_FILE)
    if lists is None:
        lists = json.loads(path.read_text())["lists"] if path.exists() else []
    nobody = {
        item["nobody"]: (item["about"], "yes or no")
        for item in lists
        if "nobody" in item
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, (about, kind) in {**nobody, **facts}.items():
        entry = {"name": name, "about": about, "kind": kind}
        inputs = [
            f"{file.parts[0]}:{file.relative_to(file.parts[0]).with_suffix('')}"
            f"#input.{name}"
            for file in sorted(
                file.relative_to(root) for file in root.glob("us*/**/*.yaml")
            )
            if re.search(rf"\b{name}\b", (root / file).read_text())
        ]
        said = (fills or {}).get(name, inputs if len(inputs) > 1 else None)
        entries.append(entry if said is None else {**entry, "fills": said})
    path.write_text(
        json.dumps({"schema": FACTS_SCHEMA, "facts": entries, "lists": lists})
    )


def _slot_map(path: Path, unfilled=None) -> Path:
    payload = {
        "schema": pa.SLOT_MAP_SCHEMA,
        "program": "us-xx/snap",
        "period": "2026-01",
        "until": "2026-12-31",
        "program_file": "programs/us-xx/snap/fy-2026.yaml",
        "outputs": ["program_benefit"],
        "roots": ["us-xx:policies/agency/manual/root"],
        "pool": ["us-xx:policies/agency", "us:regulations/7-cfr"],
        "report_unread": ["us-xx:policies/agency"],
    }
    if unfilled is not None:
        payload["unfilled"] = unfilled
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return path


def _assemble(root: Path, slot_map: Path) -> pa.Assembly:
    loaded = pa.load_slot_map(slot_map)
    return pa.assemble(loaded, *pa._load_inputs(root, loaded))


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "rulespec-us"
    _tree(root)
    return root


def test_by_name_fills_make_modules_read(repo: Path, tmp_path: Path) -> None:
    write_facts(repo, FACTS)
    result = _assemble(repo, _slot_map(tmp_path / "slots.yaml"))

    assert result.refusals == []
    report = result.report
    assert report["fills"] == {
        "by_name": {
            "state_allowance": "us-xx:policies/agency/manual/allowance",
            "state_eligible": "us-xx:policies/agency/manual/eligibility",
        }
    }
    assert report["scope"] == [
        "us-xx:policies/agency/manual/allowance",
        "us-xx:policies/agency/manual/eligibility",
        "us-xx:policies/agency/manual/root",
        "us:regulations/7-cfr/999/1",
    ]
    # Nobody's members are counted, so the answer has no stop.
    assert result.spec["outputs"] == ["answer_program_benefit"]
    [entry] = result.spec["transformations"]
    assert entry["name"] == "answer_program_benefit"
    assert entry["formula"] == "program_benefit"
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


def _compare(root: Path, slots: Path) -> dict:
    loaded = pa.load_slot_map(slots)
    modules, *listed, years = pa._load_inputs(root, loaded)
    result = pa.assemble(loaded, modules, *listed, years)
    return pa.compare(loaded, modules, result, root / loaded.program_file, years)


def test_comparison_maps_each_removed_hand_node(repo: Path, tmp_path: Path) -> None:
    unit = "us-xx/manual/agency/income"
    comparison = _compare(
        repo,
        _slot_map(
            tmp_path / "slots.yaml", unfilled=[{"slot": "income_low", "unit": unit}]
        ),
    )

    assert comparison["hand_written_transformations"] == [
        {
            "name": "income_low",
            "pattern": "all_of",
            "replaced_by": f"unfilled: unit {unit}",
        }
    ]
    assert comparison["scope_removed"] == ["us-xx:policies/agency/manual/payments"]
    assert comparison["reach_before"]["by_kind"] == {
        "provision": 5,
        "wiring": 1,
    }
    assert "-  - earns_little" in comparison["diff"]


def test_ambiguous_by_name_is_not_filled(repo: Path, tmp_path: Path) -> None:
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
    assert "state_allowance" not in result.report["fills"]["by_name"]


def test_slot_map_schema_is_closed(tmp_path: Path) -> None:
    path = _slot_map(tmp_path / "slots.yaml")
    payload = yaml.safe_load(path.read_text())
    payload["transformations"] = []
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(pa.AssembleError, match="unknown keys: transformations"):
        pa.load_slot_map(path)


@pytest.mark.parametrize("note", [["a"], {"a": "b"}, 7, None, " "])
def test_a_note_is_a_text(tmp_path: Path, note) -> None:
    unfilled = {"slot": "rent", "unit": "us-xx/manual/rent"}
    path = _slot_map(tmp_path / "slots.yaml", [{**unfilled, "note": note}])
    with pytest.raises(pa.AssembleError, match=r"unfilled\[0\]\.note must be"):
        pa.load_slot_map(path)
    path = _slot_map(
        tmp_path / "slots.yaml", [{**unfilled, "note": "a page"}, unfilled]
    )
    assert [item.note for item in pa.load_slot_map(path).unfilled] == ["a page", ""]


def test_cli_is_dry_run_only_and_never_writes_into_the_checkout(
    repo: Path, tmp_path: Path, capsys
) -> None:
    write_facts(repo, FACTS)
    slots = _slot_map(tmp_path / "slots.yaml")
    before = {p: p.read_bytes() for p in sorted(repo.rglob("*")) if p.is_file()}
    base = ["assemble", *TOOLS, "--root", str(repo), "--slot-map", str(slots)]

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


def _second_base_amount(root: Path) -> None:
    """A state file that defines a name of the federal one again."""

    _write(
        root,
        f"{STATE}/allowance.yaml",
        _module(
            PAGE,
            [
                _rule("state_allowance", "Household", "Money", "rent_paid", unit="USD"),
                _rule("base_amount", None, "Money", "200", kind="parameter"),
            ],
        ),
    )


def test_cli_exits_1_on_an_open_name(repo: Path, tmp_path: Path, capsys) -> None:
    slots, out = _slot_map(tmp_path / "slots.yaml"), tmp_path / "generated.yaml"
    argv = [
        "assemble",
        *TOOLS,
        "--root",
        str(repo),
        "--slot-map",
        str(slots),
        "--dry-run",
    ]
    assert pa.run_programs([*argv, "--emit", str(out)]) == 1
    assert "REFUSED open rent_paid: read by" in capsys.readouterr().out
    write_facts(repo, FACTS)
    assert pa.run_programs(argv) == 0


def test_cli_exits_1_on_a_refusal(repo: Path, tmp_path: Path) -> None:
    _second_base_amount(repo)
    slots = _slot_map(tmp_path / "slots.yaml")
    argv = [
        "assemble",
        *TOOLS,
        "--root",
        str(repo),
        "--slot-map",
        str(slots),
        "--dry-run",
    ]
    assert pa.run_programs(argv) == 1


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
    assert "state_allowance" not in result.report["fills"]["by_name"]
    assert "us-xx:policies/agency/manual/allowance" not in result.report["scope"]
    slot = next(
        item
        for item in result.report["unfilled_slots"]
        if item["slot"] == "state_allowance"
    )
    assert slot["read_on_entities"] == ["Household", "Person"]


def test_a_name_defined_twice_in_the_program_is_refused(
    repo: Path, tmp_path: Path
) -> None:
    write_facts(repo, FACTS)
    _second_base_amount(repo)
    result = _assemble(repo, _slot_map(tmp_path / "slots.yaml"))

    assert [(item.slot, item.op) for item in result.refusals] == [
        ("base_amount", "scope")
    ]


def test_cli_refuses_a_json_report_inside_the_checkout(
    repo: Path, tmp_path: Path
) -> None:
    slots = _slot_map(tmp_path / "slots.yaml")
    argv = [
        "assemble",
        *TOOLS,
        "--root",
        str(repo),
        "--slot-map",
        str(slots),
        "--dry-run",
    ]
    assert pa.run_programs([*argv, "--json", str(repo / "report.json")]) == 2
    assert not (repo / "report.json").exists()


def _probe_tree(root: Path, files: dict) -> None:
    for rel, payload in files.items():
        _write(root, rel, payload)


def _probe_slots(path: Path) -> Path:
    path.write_text(
        yaml.safe_dump(
            {
                "schema": pa.SLOT_MAP_SCHEMA,
                "program": "us-xx/snap",
                "period": "2026-01",
                "until": "2026-12-31",
                "program_file": "programs/us-xx/snap/fy-2026.yaml",
                "outputs": ["out"],
                "roots": ["us-xx:policies/agency/manual/root"],
                "pool": ["us-xx:policies/agency", "us:regulations/7-cfr"],
                "report_unread": ["us-xx:policies/agency"],
            },
            sort_keys=False,
        )
    )
    return path


def _money(name, entity, formula):
    return _rule(name, entity, "Money", formula, unit="USD")


def test_formula_keywords_are_not_rule_names() -> None:
    formula = (
        "match filing_status:\n"
        "  case single: entity_total from period_start to period_end\n"
    )
    assert pa.formula_reads(formula) == {"filing_status", "single", "entity_total"}


def test_comparison_shows_dropped_settings(repo: Path, tmp_path: Path) -> None:
    hand = repo / "programs/us-xx/snap/fy-2026.yaml"
    payload = yaml.safe_load(hand.read_text())
    payload["auto_gate_outputs"] = True
    hand.write_text(yaml.safe_dump(payload, sort_keys=False))
    comparison = _compare(repo, _slot_map(tmp_path / "slots.yaml"))

    assert comparison["removed_settings"] == ["auto_gate_outputs"]
    [node] = comparison["hand_written_transformations"]
    assert node["replaced_by"] == "unfilled"


def test_an_import_outside_the_pool_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "rulespec-us"
    _probe_tree(
        root,
        {
            f"{STATE}/root.yaml": _module(
                "r",
                [_money("out", "Household", "w")],
                imports=["us:statutes/26/1/a"],
            ),
        },
    )
    result = _assemble(root, _probe_slots(tmp_path / "s.yaml"))

    assert result.report["imports_outside_pool"] == ["us:statutes/26/1/a"]
    [outside] = [item for item in result.refusals if item.op == "form"]
    assert outside.slot == "us:statutes/26/1/a"
    assert "an import outside the request's pool" in outside.reason
