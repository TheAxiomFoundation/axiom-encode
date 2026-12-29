"""Federal slots of a program: derivation, prompt selection, validator rule."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from axiom_encode import program_slots as ps
from axiom_encode.harness.evals import (
    _build_eval_prompt,
    parse_runner_spec,
    prepare_eval_workspace,
)
from axiom_encode.harness.validator_pipeline import find_program_slot_fill_issues
from axiom_encode.program_assemble import run_programs
from tests.test_evals import _canonical_rulespec_content_root

STATE_DIR = "policies/agency/manual"
SECTION = "Federal slots that this source unit may fill"


def _rule(name, entity, dtype, formula, kind="derived", unit=None):
    rule = {"name": name, "kind": kind, "dtype": dtype}
    if kind != "parameter":
        rule.update({"entity": entity, "period": "Month"})
    if unit:
        rule["unit"] = unit
    rule["versions"] = [{"effective_from": "2026-01-01", "formula": formula}]
    return rule


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _checkout(base: Path) -> Path:
    """A rulespec-us checkout with one federal module, one composition and a program."""

    content = _canonical_rulespec_content_root(base, "us-xx")
    root = content.parent
    _write(
        root / "us/regulations/7-cfr/999/1.yaml",
        {
            "format": "rulespec/v1",
            "module": {
                "source_verification": {"corpus_citation_path": "us/regulation/7/999/1"}
            },
            "rules": [
                _rule("base_amount", None, "Money", "100", kind="parameter"),
                _rule(
                    "benefit",
                    "Household",
                    "Money",
                    "if eligible: base_amount + snap_total_medical_expenses"
                    " - max(0, snap_total_shelter_costs) else: 0",
                    unit="USD",
                ),
                _rule(
                    "eligible",
                    "Household",
                    "Judgment",
                    "household_meets_income_test and "
                    "count_where(member_of_household, member_is_elderly) >= 0",
                ),
                _rule(
                    "allotment_table_value",
                    "Household",
                    "Money",
                    "allotment_table[household_size]",
                    unit="USD",
                ),
            ],
        },
    )
    _write(
        root / "us/policies/usda/snap/composition.yaml",
        {
            "format": "rulespec/v1",
            "module": {"kind": "composition"},
            "imports": ["us:regulations/7-cfr/999/1"],
            "rules": [
                _rule(
                    "program_benefit",
                    "Household",
                    "Money",
                    "benefit + allotment_table_value + initial_month_amount",
                    unit="USD",
                )
            ],
        },
    )
    _write(
        content / STATE_DIR / "block-1.yaml",
        {
            "format": "rulespec/v1",
            "rules": [_rule("state_rule", "Household", "Judgment", "x")],
        },
    )
    _write(
        root / "programs/us-xx/snap/fy-2026.yaml",
        {
            "program": "us-xx/snap",
            "period": "2026-01",
            "outputs": ["program_benefit"],
            "scope": {
                "federal": [
                    "policies/usda/snap/composition",
                    "regulations/7-cfr/999/1",
                ],
                "state": [f"{STATE_DIR}/block-1"],
            },
        },
    )
    return root


def _by_name(slot_list):
    return {slot.name: slot for slot in slot_list.slots}


def test_slots_are_the_federal_reads_that_nothing_federal_defines(tmp_path):
    root = _checkout(tmp_path)

    slot_list = ps.derive_slots(root, "us-xx/snap")

    slots = _by_name(slot_list)
    assert sorted(slots) == [
        "allotment_table",
        "household_meets_income_test",
        "household_size",
        "initial_month_amount",
        "member_is_elderly",
        "member_of_household",
        "snap_total_medical_expenses",
        "snap_total_shelter_costs",
    ]
    medical = slots["snap_total_medical_expenses"]
    assert medical.entities == ("Household",)
    assert medical.periods == ("Month",)
    assert (medical.dtype_hint, medical.unit_hint) == ("Money", "USD")
    assert medical.readers[0].citation == "us/regulation/7/999/1"
    assert slots["household_meets_income_test"].dtype_hint == "Judgment"
    assert slots["household_size"].dtype_hint == "Count"
    assert slots["household_size"].unit_hint is None
    # Read on the members of a relation: the entity is the member entity.
    assert slots["member_is_elderly"].entities == ("member of member_of_household",)
    # Read only by the hand-written composition: marked.
    assert slots["initial_month_amount"].to_dict()[
        "read_only_by_hand_written_composition"
    ]
    assert slot_list.compositions == ("us:policies/usda/snap/composition",)


def test_slot_list_is_deterministic(tmp_path):
    root = _checkout(tmp_path)
    one = ps.derive_slots(root, "us-xx/snap").to_dict()
    two = ps.derive_slots(root, "us-xx/snap").to_dict()
    assert json.dumps(one, sort_keys=True) == json.dumps(two, sort_keys=True)


def test_programs_match_a_target_by_directory(tmp_path):
    root = _checkout(tmp_path)

    assert ps.programs_for_target(root, Path(f"us-xx/{STATE_DIR}/block-9.yaml")) == (
        "us-xx/snap",
    )
    assert (
        ps.programs_for_target(root, Path("us-xx/policies/agency/other/b.yaml")) == ()
    )
    assert ps.programs_for_target(root, Path("us/regulations/7-cfr/999/2.yaml")) == ()


def test_selection_keeps_slots_whose_words_the_text_states(tmp_path):
    root = _checkout(tmp_path)
    slots = ps.derive_slots(root, "us-xx/snap").slots

    chosen = ps.select_slots(
        slots, "Allowable medical expenses are totaled for the household."
    )
    assert [slot.name for slot in chosen] == ["snap_total_medical_expenses"]
    # One shared content word is not enough; weak words do not count.
    assert ps.select_slots(slots, "The household reports shelter.") == []
    assert len(ps.select_slots(slots, " ".join(s.name for s in slots), limit=2)) == 2


def test_prompt_lists_the_slots_of_the_unit(tmp_path):
    root = _checkout(tmp_path)
    content = root / "us-xx"
    citation = "us-xx/manual/agency/manual/block-2"
    workspace = prepare_eval_workspace(
        citation=citation,
        runner=parse_runner_spec("openai:gpt-5.5"),
        output_root=tmp_path / "out",
        source_text="Total medical expenses of the household are the allowable costs.",
        axiom_rules_path=content,
        mode="repo-augmented",
        extra_context_paths=[],
        target_relative_output=Path(STATE_DIR) / "block-2.yaml",
    )
    prompt = _build_eval_prompt(
        citation,
        "repo-augmented",
        workspace,
        workspace.context_files,
        target_file_name="block-2.yaml",
        target_ref_prefix=f"us-xx:{STATE_DIR}/block-2",
        include_tests=True,
        runner_backend="openai",
    )

    assert prompt.count(SECTION) == 1
    section = prompt.split(SECTION, 1)[1].split("\n\n", 1)[0]
    assert (
        "  - `snap_total_medical_expenses` (program `us-xx/snap`): entity "
        "Household, period Month, Money (USD); read by `benefit` "
        "(us/regulation/7/999/1)"
    ) in section
    assert "`snap_total_shelter_costs`" not in section
    assert "do\n  not use the slot name" in section


def test_prompt_has_no_slot_section_outside_a_program(tmp_path):
    root = _checkout(tmp_path)
    content = root / "us-xx"
    citation = "us-xx/manual/agency/other/block-2"
    workspace = prepare_eval_workspace(
        citation=citation,
        runner=parse_runner_spec("openai:gpt-5.5"),
        output_root=tmp_path / "out",
        source_text="Total medical expenses of the household are the allowable costs.",
        axiom_rules_path=content,
        mode="repo-augmented",
        extra_context_paths=[],
        target_relative_output=Path("policies/agency/other/block-2.yaml"),
    )
    assert workspace.program_slots == ()


def test_prompt_version_is_bumped_for_the_slot_section():
    from axiom_encode.prompts import encoder

    assert encoder.__version__ >= 9


def _state_module(name, entity, period="Month"):
    rule = _rule(name, entity, "Money", "1", unit="USD")
    rule["period"] = period
    return yaml.safe_dump({"format": "rulespec/v1", "rules": [rule]})


def test_validator_refuses_a_slot_name_on_another_entity(tmp_path):
    root = _checkout(tmp_path)
    target = root / "us-xx" / STATE_DIR / "block-2.yaml"

    issues = find_program_slot_fill_issues(
        _state_module("snap_total_medical_expenses", "Person"), target, root / "us-xx"
    )

    assert len(issues) == 1
    assert issues[0].startswith(
        "Federal slot fill mismatch: rule `snap_total_medical_expenses` takes the "
        "name of federal slot `snap_total_medical_expenses` of program `us-xx/snap`"
    )
    assert "entity Person (slot: Household)" in issues[0]


def test_validator_refuses_another_period_and_accepts_a_correct_fill(tmp_path):
    root = _checkout(tmp_path)
    target = root / "us-xx" / STATE_DIR / "block-2.yaml"

    wrong = find_program_slot_fill_issues(
        _state_module("snap_total_medical_expenses", "Household", "Day"), target, root
    )
    assert len(wrong) == 1 and "period Day (slot: Month)" in wrong[0]
    for content in (
        _state_module("snap_total_medical_expenses", "Household"),
        _state_module("medical_expense_part", "Person"),
        # A member-of slot has no single entity to check against.
        _state_module("member_is_elderly", "Person"),
    ):
        assert find_program_slot_fill_issues(content, target, root) == []


def test_validator_skips_a_directory_no_program_scopes(tmp_path):
    root = _checkout(tmp_path)
    target = root / "us-xx" / "policies/agency/other/block-2.yaml"
    content = _state_module("snap_total_medical_expenses", "Person")
    assert find_program_slot_fill_issues(content, target, root) == []


def test_validator_locates_a_candidate_outside_the_checkout(tmp_path):
    root = _checkout(tmp_path)
    candidate = tmp_path / "eval" / "us-xx" / STATE_DIR / "block-2.yaml"
    content = _state_module("snap_total_medical_expenses", "Person")
    assert len(find_program_slot_fill_issues(content, candidate, root)) == 1


def test_cli_prints_and_writes_the_slot_list(tmp_path, capsys):
    root = _checkout(tmp_path)
    out = tmp_path / "slots.json"

    argv = ["slots", "--root", str(root), "--program", "us-xx/snap"]
    assert run_programs([*argv, "--json", str(out)]) == 0
    payload = json.loads(out.read_text())
    assert payload["schema"] == ps.SLOTS_SCHEMA
    assert len(payload["slots"]) == 8
    assert "program us-xx/snap: 8 slots" in capsys.readouterr().out
    assert run_programs([*argv, "--json", str(root / "slots.json")]) == 2
    assert not (root / "slots.json").exists()
    assert run_programs(["slots", "--root", str(root), "--program", "us-xx/none"]) == 2


def test_the_slot_list_goes_to_no_page(tmp_path, capsys):
    root = _checkout(tmp_path)
    argv = ["slots", "--root", str(root), "--program", "us-xx/snap", "--json"]
    page = next(path for path in sorted(root.rglob("*.yaml")))
    before = page.read_bytes()
    (tmp_path / "link").hardlink_to(page)
    (tmp_path / "loop").symlink_to(tmp_path / "loop")
    places = {
        root.parent / root.name.upper() / "none.json": "must be outside --root",
        tmp_path / "link": "has a second name on the disk",
        tmp_path / "none" / "slots.json": "can't be written",
        tmp_path / "loop": "can't be written",
    }
    if not (root.parent / root.name.upper()).exists():
        del places[root.parent / root.name.upper() / "none.json"]
    for place, why in places.items():
        assert run_programs([*argv, str(place)]) == 2
        assert why in capsys.readouterr().err
    assert page.read_bytes() == before


def test_relation_aggregates_set_the_member_entity_and_min_max_do_not():
    formula = (
        "floor(min(claimed_amount, member_amount) + 0.5)"
        " + sum_where(member_of_household, member_income, member_is_adult)"
        " + count_where(member_of_household, max(member_age, 0) >= 60)"
        " + sum(member_of_household.member_wages)"
    )
    assert ps._member_relations("member_amount", formula) == set()
    for name in ("member_income", "member_is_adult", "member_age", "member_wages"):
        assert ps._member_relations(name, formula) == {"member_of_household"}, name
    assert ps._member_relations("member_of_household", formula) == set()


def test_a_broken_program_file_does_not_stop_the_others(tmp_path):
    root = _checkout(tmp_path)
    for name, payload in (
        ("broken", {"program": "x", "outputs": ["a"], "scope": {"state": ["us-xx:"]}}),
        ("numbers", {"program": "y", "outputs": ["a"], "scope": {"state": [5]}}),
    ):
        _write(root / f"programs/us-xx/{name}/fy-2026.yaml", payload)
    (root / "programs/us-xx/unreadable").mkdir()
    (root / "programs/us-xx/unreadable/fy-2026.yaml").write_text("outputs: [\n")
    target = root / "us-xx" / STATE_DIR / "block-2.yaml"

    assert ps.programs_for_target(root, target.relative_to(root)) == ("us-xx/snap",)
    content = _state_module("snap_total_medical_expenses", "Person")
    assert len(find_program_slot_fill_issues(content, target, root)) == 1


def test_a_broken_federal_module_fails_open(tmp_path):
    root = _checkout(tmp_path)
    (root / "us/regulations/7-cfr/999/1.yaml").write_text("rules: 5\n")
    ps._CACHE.clear()
    target = root / "us-xx" / STATE_DIR / "block-2.yaml"
    content = _state_module("snap_total_medical_expenses", "Person")
    assert find_program_slot_fill_issues(content, target, root) == []


def test_two_programs_scoping_one_directory_are_both_checked(tmp_path):
    root = _checkout(tmp_path)
    spec = yaml.safe_load((root / "programs/us-xx/snap/fy-2026.yaml").read_text())
    spec["program"] = "us-xx/snap-pilot"
    _write(root / "programs/us-xx/snap-pilot/fy-2026.yaml", spec)
    target = root / "us-xx" / STATE_DIR / "block-2.yaml"

    issues = find_program_slot_fill_issues(
        _state_module("snap_total_medical_expenses", "Person"), target, root
    )
    assert [issue.split("of program `")[1].split("`")[0] for issue in issues] == [
        "us-xx/snap",
        "us-xx/snap-pilot",
    ]
    # The prompt names a slot once, under the first program.
    pairs = ps.slots_for_prompt(
        root,
        target.relative_to(root),
        "Total medical expenses of the household are the allowable costs.",
    )
    assert [(program, slot.name) for program, slot in pairs] == [
        ("us-xx/snap", "snap_total_medical_expenses")
    ]


def test_a_program_scoping_a_neighbouring_directory_does_not_leak(tmp_path):
    root = _checkout(tmp_path)
    other_dir = "policies/agency/other"
    _write(
        root / "us-xx" / other_dir / "block-1.yaml",
        {
            "format": "rulespec/v1",
            "rules": [_rule("other_rule", "Household", "Judgment", "x")],
        },
    )
    spec = yaml.safe_load((root / "programs/us-xx/snap/fy-2026.yaml").read_text())
    spec["program"] = "us-xx/tanf"
    spec["scope"]["state"] = [f"{other_dir}/block-1"]
    _write(root / "programs/us-xx/tanf/fy-2026.yaml", spec)
    text = "Total medical expenses of the household are the allowable costs."

    snap_target = Path(f"us-xx/{STATE_DIR}/block-2.yaml")
    tanf_target = Path(f"us-xx/{other_dir}/block-2.yaml")
    assert ps.programs_for_target(root, snap_target) == ("us-xx/snap",)
    assert ps.programs_for_target(root, tanf_target) == ("us-xx/tanf",)
    assert {p for p, _ in ps.slots_for_prompt(root, snap_target, text)} == {
        "us-xx/snap"
    }
    assert {p for p, _ in ps.slots_for_prompt(root, tanf_target, text)} == {
        "us-xx/tanf"
    }
    issues = find_program_slot_fill_issues(
        _state_module("snap_total_medical_expenses", "Person"),
        root / snap_target,
        root,
    )
    assert issues and all("of program `us-xx/snap`" in issue for issue in issues)


def test_prompt_leaves_out_a_slot_the_state_scope_already_fills(tmp_path):
    root = _checkout(tmp_path)
    _write(
        root / "us-xx" / STATE_DIR / "block-1.yaml",
        {
            "format": "rulespec/v1",
            "rules": [_rule("snap_total_medical_expenses", "Household", "Money", "1")],
        },
    )
    text = "Total medical expenses of the household are the allowable costs."
    other = Path("us-xx") / STATE_DIR / "block-2.yaml"
    definer = Path("us-xx") / STATE_DIR / "block-1.yaml"

    assert ps.slots_for_prompt(root, other, text) == ()
    # The module that defines it still sees it (a re-encode keeps the name).
    assert [s.name for _, s in ps.slots_for_prompt(root, definer, text)] == [
        "snap_total_medical_expenses"
    ]


def test_cache_follows_file_content_not_location(tmp_path):
    root = _checkout(tmp_path / "one")
    first = ps.program_slots(root, "us-xx/snap")
    copy = _checkout(tmp_path / "two")
    assert ps.program_slots(copy, "us-xx/snap") is first
    federal = copy / "us/regulations/7-cfr/999/1.yaml"
    federal.write_text(
        federal.read_text().replace("snap_total_medical_expenses", "medical_slot")
    )
    names = {slot.name for slot in ps.cached_slots(copy, "us-xx/snap").slots}
    assert "medical_slot" in names and "snap_total_medical_expenses" not in names


def test_validator_pipeline_registers_the_slot_check():
    import inspect

    from axiom_encode.harness import validator_pipeline as vp

    source = inspect.getsource(vp)
    call = (
        "find_program_slot_fill_issues(\n"
        "                content, rules_file, policy_repo_path=self.policy_repo_path\n"
        "            )"
    )
    assert source.count(call) == 1
    # Next to the sibling-name check, in the same issue list.
    assert source.index(
        "find_sibling_rule_name_collision_issues(content, rules_file)"
    ) < (source.index(call))


def test_issue_is_typed_with_the_declared_check(tmp_path):
    root = _checkout(tmp_path)
    target = root / "us-xx" / STATE_DIR / "block-2.yaml"
    (issue,) = find_program_slot_fill_issues(
        _state_module("snap_total_medical_expenses", "Person"), target, root
    )
    assert issue.check == ps.CHECK_SLOT_FILL_MISMATCH.id


def test_prompt_and_validator_handle_a_member_slot(tmp_path):
    root = _checkout(tmp_path)
    target = root / "us-xx" / STATE_DIR / "block-2.yaml"
    from axiom_encode.harness.evals import _format_program_slot_section

    slots = _by_name(ps.derive_slots(root, "us-xx/snap"))
    section = _format_program_slot_section([("us-xx/snap", slots["member_is_elderly"])])
    assert "entity the member entity of relation `member_of_household`" in section
    assert (
        find_program_slot_fill_issues(
            _state_module("member_is_elderly", "Person"), target, root
        )
        == []
    )
    (issue,) = find_program_slot_fill_issues(
        _state_module("member_is_elderly", "Person", "Year"), target, root
    )
    assert "period Year (slot: Month)" in issue


def test_cache_sees_a_new_state_module_and_a_new_import(tmp_path):
    root = _checkout(tmp_path)
    spec_path = root / "programs/us-xx/snap/fy-2026.yaml"
    spec = yaml.safe_load(spec_path.read_text())
    spec["scope"]["state"].append(f"{STATE_DIR}/block-3")
    _write(spec_path, spec)
    composition = root / "us/policies/usda/snap/composition.yaml"
    data = yaml.safe_load(composition.read_text())
    data["imports"].append("us:regulations/7-cfr/999/2")
    _write(composition, data)
    text = "Total medical expenses of the household are the allowable costs."
    unit = Path("us-xx") / STATE_DIR / "block-2.yaml"
    assert [s.name for _, s in ps.slots_for_prompt(root, unit, text)] == [
        "snap_total_medical_expenses"
    ]

    # A scoped state module that did not exist now defines the slot.
    _write(
        root / "us-xx" / STATE_DIR / "block-3.yaml",
        {
            "format": "rulespec/v1",
            "rules": [_rule("snap_total_medical_expenses", "Household", "Money", "1")],
        },
    )
    assert ps.slots_for_prompt(root, unit, text) == ()

    # An import that did not exist now defines a slot federally.
    _write(
        root / "us/regulations/7-cfr/999/2.yaml",
        {
            "format": "rulespec/v1",
            "rules": [_rule("snap_total_shelter_costs", "Household", "Money", "1")],
        },
    )
    names = {slot.name for slot in ps.cached_slots(root, "us-xx/snap").slots}
    assert "snap_total_shelter_costs" not in names


def test_a_slot_the_program_file_wires_by_hand_is_not_offered(tmp_path):
    root = _checkout(tmp_path)
    spec_path = root / "programs/us-xx/snap/fy-2026.yaml"
    spec = yaml.safe_load(spec_path.read_text())
    spec["transformations"] = [
        {
            "pattern": "sum",
            "name": "snap_total_medical_expenses",
            "entity": "Household",
            "period": "Month",
            "terms": ["a", "b"],
        }
    ]
    _write(spec_path, spec)
    text = "Total medical expenses of the household are the allowable costs."
    unit = Path("us-xx") / STATE_DIR / "block-2.yaml"
    # While the hand-written transformation is served, a rule of its name
    # would break the program's compile: not offered, also to a scoped unit.
    assert ps.slots_for_prompt(root, unit, text) == ()
    scoped = Path("us-xx") / STATE_DIR / "block-1.yaml"
    assert ps.slots_for_prompt(root, scoped, text) == ()
    # A generated program file has no transformations: the slot opens.
    del spec["transformations"]
    _write(spec_path, spec)
    assert [s.name for _, s in ps.slots_for_prompt(root, unit, text)] == [
        "snap_total_medical_expenses"
    ]


def test_a_checkout_relative_path_with_a_content_root(tmp_path):
    root = _checkout(tmp_path)
    module = root / "us-xx" / STATE_DIR / "block-1.yaml"
    assert ps.checkout_and_target(
        root / "us-xx", Path("us-xx") / STATE_DIR / "block-1.yaml"
    ) == (root, module.relative_to(root))
    assert ps.checkout_and_target(
        root / "us-xx", Path("us-xx") / STATE_DIR / "not-yet.yaml"
    ) == (root, Path("us-xx") / STATE_DIR / "not-yet.yaml")
    assert ps.checkout_and_target(root / "us-xx", Path(STATE_DIR) / "new.yaml") == (
        root,
        Path("us-xx") / STATE_DIR / "new.yaml",
    )


def test_a_slot_two_scoped_modules_define_is_not_offered_to_either(tmp_path):
    root = _checkout(tmp_path)
    spec_path = root / "programs/us-xx/snap/fy-2026.yaml"
    spec = yaml.safe_load(spec_path.read_text())
    spec["scope"]["state"].append(f"{STATE_DIR}/block-2")
    _write(spec_path, spec)
    for block in ("block-1", "block-2"):
        _write(
            root / "us-xx" / STATE_DIR / f"{block}.yaml",
            {
                "format": "rulespec/v1",
                "rules": [
                    _rule("snap_total_medical_expenses", "Household", "Money", "1")
                ],
            },
        )
    text = "Total medical expenses of the household are the allowable costs."
    for block in ("block-1", "block-2"):
        unit = Path("us-xx") / STATE_DIR / f"{block}.yaml"
        assert ps.slots_for_prompt(root, unit, text) == (), block


def test_a_name_one_matching_program_defines_is_closed_in_all(tmp_path):
    root = _checkout(tmp_path)
    spec = yaml.safe_load((root / "programs/us-xx/snap/fy-2026.yaml").read_text())
    spec["program"] = "us-xx/tanf"
    spec["transformations"] = [
        {"pattern": "sum", "name": "snap_total_medical_expenses", "terms": ["a"]}
    ]
    _write(root / "programs/us-xx/tanf/fy-2026.yaml", spec)
    unit = Path("us-xx") / STATE_DIR / "block-2.yaml"
    text = "Total medical expenses of the household are the allowable costs."
    assert ps.slots_for_prompt(root, unit, text) == ()
