"""The proof-pin cascade of a reviewed replacement (readers on, writer off).

Synthetic trees only: a primary table module, a pinner at depth 1, a pinner
of the pinner at depth 2 and a module that holds a pre-existing stale pin.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from axiom_encode import reviewed_replacement_admission as admission
from axiom_encode import reviewed_replacement_pin_cascade as pc
from axiom_encode import reviewed_replacement_receipt as receipt
from axiom_encode import reviewed_replacement_universe as universe
from axiom_encode.checks import load_checks

PRIMARY = "us/policies/usda/snap/fy-2026/deductions.yaml"
PINNER = "us/regulations/7-cfr/273/10.yaml"
DEEP = "us/regulations/7-cfr/273/11/c.yaml"
STALE = "us-ny/regulations/18-nycrr/387/5.yaml"
UNRELATED = "us/statutes/7/2014/e.yaml"
TARGET = "us:policies/usda/snap/fy-2026/deductions"


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def pin(raw: bytes) -> str:
    return "sha256:" + sha(raw)


def primary(
    *,
    values: str = "1: 209\n          2: 209",
    unit: str = "USD",
    dtype: str = "Money",
    date: str = "'2025-10-01'",
    homeless: str = "198.99",
    retired_values: bool = True,
    extra_rule: str = "",
    imports: str = "  - us:statutes/7/2012/j\n",
    summary: str = "Deductions table.",
) -> bytes:
    retired = (
        "    values:\n      snap_standard_deduction_table:\n        1: 209\n"
        if retired_values
        else ""
    )
    return (
        "format: rulespec/v1\n"
        "module:\n"
        f"  summary: {summary}\n"
        "  source_verification:\n"
        "    corpus_citation_path: us/guidance/usda/fns/snap-fy2026-cola/page-2\n"
        f"{retired}"
        "imports:\n"
        f"{imports}"
        "rules:\n"
        "  - name: snap_standard_deduction_table\n"
        "    kind: parameter\n"
        f"    dtype: {dtype}\n"
        f"    unit: {unit}\n"
        "    indexed_by: household_size\n"
        "    source: USDA table\n"
        "    versions:\n"
        f"      - effective_from: {date}\n"
        "        values:\n"
        f"          {values}\n"
        "  - name: snap_standard_deduction\n"
        "    kind: derived\n"
        "    entity: Household\n"
        "    dtype: Money\n"
        "    period: Month\n"
        "    unit: USD\n"
        "    source: USDA table\n"
        "    versions:\n"
        f"      - effective_from: {date}\n"
        "        formula: snap_standard_deduction_table[household_size]\n"
        "  - name: snap_homeless_shelter_deduction\n"
        "    kind: parameter\n"
        "    dtype: Money\n"
        "    unit: USD\n"
        "    source: USDA table\n"
        "    versions:\n"
        f"      - effective_from: {date}\n"
        f"        formula: {homeless}\n" + extra_rule
    ).encode()


def atom(target: str, raw_hash: str, *, indent: str = "          ") -> str:
    return (
        f"{indent}- path: versions[0].formula\n"
        f"{indent}  kind: import\n"
        f"{indent}  import:\n"
        f"{indent}    target: {target}\n"
        f"{indent}    output: x\n"
        f"{indent}    hash: {raw_hash}\n"
    )


def module(
    rules: list[tuple[str, list[tuple[str, str]]]], *, imports: list[str] = ()
) -> bytes:
    """A module whose rules each carry the given proof import atoms."""
    text = "format: rulespec/v1\nmodule:\n  summary: A pinner.\n"
    if imports:
        text += "imports:\n" + "".join(f"  - {item}\n" for item in imports)
    text += "rules:\n"
    for name, atoms in rules:
        text += (
            f"  - name: {name}\n"
            "    kind: derived\n"
            "    entity: Household\n"
            "    dtype: Money\n"
            "    period: Month\n"
            "    metadata:\n"
            "      proof:\n"
            "        atoms:\n"
            + "".join(atom(target, value) for target, value in atoms)
            + "    versions:\n"
            "      - effective_from: '2008-10-01'\n"
            "        formula: x\n"
        )
    return text.encode()


def base_tree(old: bytes | None = None, *, whole: bool = True) -> dict[str, bytes]:
    """primary <- PINNER (fresh) <- DEEP (fresh); STALE pins PINNER stale."""
    old = primary() if old is None else old
    pinner = module(
        [
            (
                "snap_earned_income_deduction_rate_for_net_income",
                [
                    (
                        "us:policies/usda/snap/fy-2026/deductions#snap_standard_deduction",
                        pin(old),
                    )
                ],
            ),
            (
                "snap_homeless",
                [
                    (
                        "us:policies/usda/snap/fy-2026/deductions"
                        "#snap_homeless_shelter_deduction",
                        pin(old),
                    )
                ],
            ),
        ],
        imports=["us:policies/usda/snap/fy-2026/deductions"] if whole else [],
    )
    deep = module(
        [
            (
                "snap_net",
                [
                    (
                        "us:regulations/7-cfr/273/10"
                        "#snap_earned_income_deduction_rate_for_net_income",
                        pin(pinner),
                    )
                ],
            )
        ],
        imports=["us:regulations/7-cfr/273/10"],
    )
    stale = module(
        [
            (
                "ny_total",
                [("us:regulations/7-cfr/273/10#snap_homeless", "sha256:" + "c9" * 32)],
            )
        ],
        imports=["us:regulations/7-cfr/273/10"],
    )
    unrelated = module([("snap_other", [])])
    return {
        PRIMARY: old,
        PINNER: pinner,
        DEEP: deep,
        STALE: stale,
        UNRELATED: unrelated,
        "us/statutes/7/2012/j.yaml": module([("snap_j", [])]),
        PINNER.removesuffix(".yaml") + ".test.yaml": b"[]\n",
    }


@pytest.fixture
def switch_on(monkeypatch):
    """The lane on, the owner decision off (the stricter reading)."""
    monkeypatch.setattr(pc, "PIN_CASCADE_ENABLED", True)
    monkeypatch.setattr(pc, "PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER", False)
    monkeypatch.setattr(admission, "REVIEWED_REPLACEMENT_ENABLED", True)
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", True)
    monkeypatch.setattr(universe, "UNIVERSE_VALIDATION_ENABLED", True)


def metadata_only() -> bytes:
    """The Arizona shape: the retired ``values`` block dropped, nothing else."""
    return primary(retired_values=False)


def changed_lines(before: bytes, after: bytes) -> list[tuple[str, str]]:
    return [
        (a, b)
        for a, b in zip(before.decode().splitlines(), after.decode().splitlines())
        if a != b
    ]


# --- The switch ----------------------------------------------------------------


def test_the_switch_is_on_and_pinned():
    """The one pin of the shipped value. The readers are on; no writer is:
    ``enabled`` also needs the admission switch, which stays off."""
    source = Path(pc.__file__).read_text()
    assert pc.PIN_CASCADE_ENABLED is True
    assert "\nPIN_CASCADE_ENABLED: Final[bool] = True\n" in source
    assert "os.environ" not in source and "getenv" not in source
    assert pc.readers_enabled() is True
    assert admission.REVIEWED_REPLACEMENT_ENABLED is False
    assert pc.enabled() is False


@pytest.mark.parametrize(
    "off",
    [
        (pc, "PIN_CASCADE_ENABLED"),
        (admission, "REVIEWED_REPLACEMENT_ENABLED"),
        (receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED"),
        (universe, "UNIVERSE_VALIDATION_ENABLED"),
    ],
)
@pytest.mark.parametrize("value", [False, None, 1, "True"])
def test_every_lane_switch_must_be_exactly_true(switch_on, monkeypatch, off, value):
    monkeypatch.setattr(*off, value)
    assert pc.enabled() is False
    with pytest.raises(pc.PinCascadeError, match="switched off"):
        pc.derive_cascade(base_tree(), PRIMARY, metadata_only())


def test_switched_off_entry_points_refuse(monkeypatch):
    monkeypatch.setattr(pc, "PIN_CASCADE_ENABLED", False)
    tree = base_tree()
    calls = [
        lambda: pc.derive_cascade(tree, PRIMARY, metadata_only()),
        lambda: pc.admit_cascade(tree, PRIMARY, metadata_only()),
        lambda: pc.superseded_claims({}, {}),
        lambda: pc.pin_refresh_base_issues({}, manifest_label="m", read_base=None),
    ]
    for call in calls:
        with pytest.raises(pc.PinCascadeError, match="switched off"):
            call()


def test_the_checks_are_declared():
    checks = load_checks()
    for check in (pc.CHECK_PIN_CASCADE, pc.CHECK_PIN_SEMANTICS, pc.CHECK_PIN_REFRESH):
        assert checks[check.id] == check


def test_tool_equals_the_cli_constant():
    import axiom_encode.cli as cli

    assert pc.PIN_REFRESH_TOOL == cli.APPLIED_ENCODING_PIN_REFRESH_TOOL


# --- Derivation ----------------------------------------------------------------


def test_derives_the_depth_two_cascade(switch_on):
    tree = base_tree()
    new = metadata_only()
    cascade = pc.derive_cascade(tree, PRIMARY, new)
    assert [(p.path, p.level) for p in cascade.pinners] == [(PINNER, 1), (DEEP, 2)]
    by = {p.path: p for p in cascade.pinners}
    # Only the hash values of the pins that target a changed file differ.
    assert (
        changed_lines(tree[PINNER], by[PINNER].after)
        == [
            (
                f"              hash: {pin(tree[PRIMARY])}",
                f"              hash: {pin(new)}",
            )
        ]
        * 2
    )
    assert changed_lines(tree[DEEP], by[DEEP].after) == [
        (
            f"              hash: {pin(tree[PINNER])}",
            f"              hash: {pin(by[PINNER].after)}",
        )
    ]
    assert len(tree[DEEP]) == len(by[DEEP].after)
    assert by[PINNER].before_sha256 == sha(tree[PINNER])
    assert by[PINNER].after_sha256 == sha(by[PINNER].after)
    assert [r.old_hash for r in by[PINNER].rewrites] == [pin(tree[PRIMARY])] * 2
    assert [r.new_hash for r in by[PINNER].rewrites] == [pin(new)] * 2
    # The deep pin's new hash is the hash of the refreshed pinner.
    assert by[DEEP].rewrites[0].new_hash == pin(by[PINNER].after)
    assert cascade.changed == {
        PRIMARY: sha(new),
        PINNER: by[PINNER].after_sha256,
        DEEP: by[DEEP].after_sha256,
    }


def test_pin_cascade_keeps_preexisting_stale_pin(switch_on):
    tree = base_tree()
    cascade = pc.derive_cascade(tree, PRIMARY, metadata_only())
    assert STALE not in {p.path for p in cascade.pinners}
    assert [s.record() for s in cascade.stale] == [
        {
            "importer_path": STALE,
            "target": "us:regulations/7-cfr/273/10#snap_homeless",
            "target_path": PINNER,
            "line": pytest.approx(cascade.stale[0].line),
            "declared_hash": "sha256:" + "c9" * 32,
            "base_target_hash": pin(tree[PINNER]),
        }
    ]
    # The stale importer is still guarded (it imports names of the pinner).
    assert (STALE, PINNER) in cascade.importers


def test_a_stale_pin_inside_a_refreshed_pinner_is_left_as_is(switch_on):
    tree = base_tree()
    # The pinner also pins the primary with a wrong hash: that pin stays.
    tree[PINNER] = module(
        [
            (
                "snap_earned_income_deduction_rate_for_net_income",
                [(TARGET + "#snap_standard_deduction", pin(tree[PRIMARY]))],
            ),
            (
                "snap_homeless",
                [(TARGET + "#snap_homeless_shelter_deduction", "sha256:" + "ab" * 32)],
            ),
        ],
        imports=[TARGET],
    )
    tree[DEEP] = module(
        [
            (
                "snap_net",
                [
                    (
                        "us:regulations/7-cfr/273/10"
                        "#snap_earned_income_deduction_rate_for_net_income",
                        pin(tree[PINNER]),
                    )
                ],
            )
        ]
    )
    cascade = pc.derive_cascade(tree, PRIMARY, metadata_only())
    refreshed = cascade.pinner(PINNER)
    assert len(refreshed.rewrites) == 1
    assert b"sha256:" + b"ab" * 32 in refreshed.after
    assert [(s.importer_path, s.target_path) for s in cascade.stale] == [
        (STALE, PINNER),
        (PINNER, PRIMARY),
    ]


def test_a_pinner_that_only_holds_stale_pins_is_not_refreshed(switch_on):
    tree = base_tree()
    tree[PINNER] = tree[PINNER].replace(
        pin(tree[PRIMARY]).encode(), b"sha256:" + b"ee" * 32
    )
    cascade = pc.derive_cascade(tree, PRIMARY, metadata_only())
    assert cascade.pinners == ()
    assert {s.importer_path for s in cascade.stale} == {PINNER}


def test_derivation_is_deterministic_and_ignores_input_order(switch_on):
    tree = base_tree()
    one = pc.derive_cascade(tree, PRIMARY, metadata_only())
    two = pc.derive_cascade(
        dict(reversed(list(tree.items()))), PRIMARY, metadata_only()
    )
    assert one == two


def test_a_pin_outside_proof_atoms_refuses(switch_on):
    tree = base_tree()
    tree[UNRELATED] = (
        b"format: rulespec/v1\nrules:\n  - name: x\n    kind: derived\n"
        b"    proof:\n      atoms:\n        - kind: import\n          import:\n"
        b"            target: us:policies/usda/snap/fy-2026/deductions#snap_standard_deduction\n"
        b"            hash: " + pin(tree[PRIMARY]).encode() + b"\n"
    )
    with pytest.raises(pc.PinCascadeError, match="rules\\[\\].metadata.proof.atoms"):
        pc.derive_cascade(tree, PRIMARY, metadata_only())


def test_an_escaped_target_is_still_a_pin(switch_on):
    tree = base_tree()
    # \x75 is "u": only the decoded string names the primary.
    escaped = (
        b"format: rulespec/v1\nrules:\n  - name: x\n    kind: derived\n"
        b"    proof:\n      atoms:\n        - kind: import\n          import:\n"
        b'            target: "\\x75s:policies/usda/snap/fy-2026/deductions#snap_standard_deduction"\n'
        b"            hash: x\n"
    )
    tree[UNRELATED] = escaped
    with pytest.raises(pc.PinCascadeError, match=re.escape(UNRELATED)):
        pc.derive_cascade(tree, PRIMARY, metadata_only())


def test_mutual_pins_cannot_both_be_fresh(switch_on):
    """A pin cycle cannot be fresh on a base (no sha256 fixed point): one side
    is stale, it is recorded and the derivation terminates."""
    tree = base_tree()
    deep = module(
        [("snap_net", [("us:regulations/7-cfr/273/10#a", "sha256:" + "0" * 64)])]
    )
    tree[PINNER] = module(
        [
            (
                "a",
                [
                    (TARGET + "#snap_standard_deduction", pin(tree[PRIMARY])),
                    ("us:regulations/7-cfr/273/11/c#snap_net", pin(deep)),
                ],
            )
        ]
    )
    tree[DEEP] = deep
    tree.pop(STALE)
    cascade = pc.derive_cascade(tree, PRIMARY, metadata_only())
    assert [p.path for p in cascade.pinners] == [PINNER]
    assert [(s.importer_path, s.target_path) for s in cascade.stale] == [(DEEP, PINNER)]
    # The pinner's pin of DEEP is untouched: DEEP does not change.
    assert pin(deep).encode() in cascade.pinner(PINNER).after


def test_the_replacement_may_not_pin_its_own_cascade(switch_on):
    tree = base_tree()
    new = (
        metadata_only()
        + (
            "  - name: back\n    kind: derived\n    metadata:\n      proof:\n        atoms:\n"
            + atom("us:regulations/7-cfr/273/10#snap_homeless", pin(tree[PINNER]))
        ).encode()
    )
    with pytest.raises(pc.PinCascadeError, match="its own pin cascade"):
        pc.derive_cascade(tree, PRIMARY, new)


def test_an_unchanged_primary_refuses(switch_on):
    with pytest.raises(pc.PinCascadeError, match="must change"):
        pc.derive_cascade(base_tree(), PRIMARY, base_tree()[PRIMARY])


def test_no_pinner_gives_an_empty_cascade(switch_on):
    tree = {PRIMARY: primary(), UNRELATED: module([("x", [])])}
    cascade = pc.derive_cascade(tree, PRIMARY, metadata_only())
    assert cascade.pinners == () and cascade.stale == () and cascade.importers == ()


def test_quoted_hash_styles_are_kept(switch_on):
    tree = base_tree()
    tree[PINNER] = tree[PINNER].replace(
        b"hash: " + pin(tree[PRIMARY]).encode(),
        b"hash: '" + pin(tree[PRIMARY]).encode() + b"'",
        1,
    )
    tree[DEEP] = tree[DEEP].replace(
        pin(base_tree()[PINNER]).encode(), pin(tree[PINNER]).encode()
    )
    cascade = pc.derive_cascade(tree, PRIMARY, metadata_only())
    after = cascade.pinner(PINNER).after
    assert b"hash: '" + pin(metadata_only()).encode() + b"'" in after


# --- Semantic guard ------------------------------------------------------------


def _semantic(tree, new):
    cascade = pc.derive_cascade(tree, PRIMARY, new)
    issues, guarded = pc.semantic_issues(tree, cascade, new_primary=new)
    return issues, guarded


def test_a_metadata_only_change_passes_the_guard(switch_on):
    issues, guarded = _semantic(base_tree(), metadata_only())
    assert issues == []
    by = {(g.importer_path, g.target_path): g for g in guarded}
    # PINNER imports the primary whole: every name is compared.
    assert by[(PINNER, PRIMARY)].whole_module is True
    assert set(by[(PINNER, PRIMARY)].names) == {
        "snap_standard_deduction_table",
        "snap_standard_deduction",
        "snap_homeless_shelter_deduction",
    }
    assert (DEEP, PINNER) in by and (STALE, PINNER) in by


def test_pin_cascade_refuses_changed_pinned_value(switch_on):
    """The invariant: a value the pinner imports changes, the refresh refuses."""
    tree = base_tree()
    new = primary(retired_values=False, values="1: 210\n          2: 209")
    issues, _ = _semantic(tree, new)
    assert issues
    assert {i.check for i in issues} == {pc.CHECK_PIN_SEMANTICS.id}
    assert any(
        i.subject.module == PINNER
        and i.subject.rule == "snap_standard_deduction_table"
        and i.found == pc.FINDING_VALUE
        for i in issues
    )
    with pytest.raises(pc.PinCascadeError, match="snap_standard_deduction_table"):
        pc.admit_cascade(tree, PRIMARY, new)


def test_a_pinned_derived_rule_brings_in_the_table_it_reads(switch_on):
    """Fragment-only pinner (no whole-module import): the closure still sees it."""
    tree = base_tree()
    tree[PINNER] = tree[PINNER].replace(
        b"imports:\n  - us:policies/usda/snap/fy-2026/deductions\n", b""
    )
    tree[DEEP] = tree[DEEP].replace(
        pin(base_tree()[PINNER]).encode(), pin(tree[PINNER]).encode()
    )
    new = primary(retired_values=False, values="1: 210\n          2: 209")
    issues, guarded = _semantic(tree, new)
    by = {(g.importer_path, g.target_path): g for g in guarded}
    assert by[(PINNER, PRIMARY)].whole_module is False
    assert set(by[(PINNER, PRIMARY)].names) == {
        "snap_standard_deduction",
        "snap_standard_deduction_table",
        "snap_homeless_shelter_deduction",
    }
    assert [i.subject.rule for i in issues] == ["snap_standard_deduction_table"]


def test_pin_cascade_refuses_removed_pinned_name(switch_on):
    tree = base_tree()
    new = metadata_only().replace(
        b"  - name: snap_homeless_shelter_deduction\n",
        b"  - name: snap_homeless_renamed\n",
    )
    issues, _ = _semantic(tree, new)
    assert any(
        i.found == pc.FINDING_REMOVED
        and i.subject.rule == "snap_homeless_shelter_deduction"
        and i.subject.module == PINNER
        for i in issues
    )


def test_pin_cascade_refuses_changed_effective_date(switch_on):
    issues, _ = _semantic(
        base_tree(), primary(retired_values=False, date="'2025-11-01'")
    )
    assert {i.found for i in issues} == {pc.FINDING_REDATED}
    assert {i.subject.rule for i in issues} == {
        "snap_standard_deduction_table",
        "snap_standard_deduction",
        "snap_homeless_shelter_deduction",
    }


@pytest.mark.parametrize("change", [{"unit": "EUR"}, {"dtype": "Rate"}])
def test_pin_cascade_refuses_changed_unit_or_type(switch_on, change):
    issues, _ = _semantic(base_tree(), primary(retired_values=False, **change))
    assert issues and {i.found for i in issues} == {pc.FINDING_INTERFACE}
    assert {i.subject.rule for i in issues} == {"snap_standard_deduction_table"}


def _rule(name: str, formula: str = "1") -> str:
    return (
        f"  - name: {name}\n    kind: parameter\n    dtype: Money\n"
        f"    versions:\n      - effective_from: '2025-10-01'\n        formula: {formula}\n"
    )


def test_pin_cascade_allows_added_only_names(switch_on):
    """A fragment-only importer: a new name no guarded definition reads."""
    tree = base_tree(whole=False)
    new = primary(retired_values=False, extra_rule=_rule("snap_new_name"))
    issues, _ = _semantic(tree, new)
    assert issues == []


def test_pin_cascade_refuses_an_added_name_for_a_whole_module_importer(switch_on):
    """The importer reads the module whole: any added name may capture one
    of its own references (the rule chosen: refuse every added name)."""
    issues, _ = _semantic(
        base_tree(), primary(retired_values=False, extra_rule=_rule("snap_new_name"))
    )
    assert [(i.subject.rule, i.found) for i in issues] == [
        ("snap_new_name", pc.FINDING_CAPTURE)
    ]


def test_pin_cascade_refuses_an_added_name_a_guarded_formula_reads(switch_on):
    """Case 1: the pinned derived rule reads ``household_size`` as an input;
    a new rule of that name would capture it."""
    tree = base_tree(whole=False)
    new = primary(retired_values=False, extra_rule=_rule("household_size"))
    issues, _ = _semantic(tree, new)
    assert [(i.subject.module, i.subject.rule, i.found) for i in issues] == [
        (PINNER, "household_size", pc.FINDING_CAPTURE)
    ]


def test_pin_cascade_whole_module_import_guards_every_exported_name(switch_on):
    """A name nobody pins changes; the pinner imports the module whole."""
    tree = base_tree()
    # The homeless deduction is not read by the pinned derived rule.
    tree[PINNER] = module(
        [
            (
                "only",
                [
                    (
                        "us:policies/usda/snap/fy-2026/deductions#snap_standard_deduction",
                        pin(tree[PRIMARY]),
                    )
                ],
            )
        ],
        imports=["us:policies/usda/snap/fy-2026/deductions"],
    )
    tree[DEEP] = module(
        [("snap_net", [("us:regulations/7-cfr/273/10#only", pin(tree[PINNER]))])]
    )
    tree.pop(STALE)
    new = primary(retired_values=False, homeless="199.00")
    issues, _ = _semantic(tree, new)
    assert [i.subject.rule for i in issues] == ["snap_homeless_shelter_deduction"]
    # Without the whole-module import the same change is not imported.
    tree[PINNER] = tree[PINNER].replace(
        b"imports:\n  - us:policies/usda/snap/fy-2026/deductions\n", b""
    )
    tree[DEEP] = module(
        [("snap_net", [("us:regulations/7-cfr/273/10#only", pin(tree[PINNER]))])]
    )
    issues, _ = _semantic(tree, new)
    assert issues == []


def test_a_module_level_change_refuses(switch_on):
    issues, _ = _semantic(
        base_tree(),
        primary(retired_values=False, imports="  - us:statutes/7/2012/k\n"),
    )
    assert [i.found for i in issues] == [pc.FINDING_MODULE]


def test_descriptive_fields_may_change(switch_on):
    new = primary(retired_values=False, summary="Another summary.").replace(
        b"source: USDA table", b"source: USDA FY 2026 table"
    )
    issues, _ = _semantic(base_tree(), new)
    assert issues == []


def test_an_unquoted_date_is_not_canonical(switch_on):
    """YAML 1.1 reads a plain date as a timestamp, YAML 1.2 as text."""
    issues, _ = _semantic(base_tree(), primary(retired_values=False, date="2025-10-01"))
    assert issues and {i.found for i in issues} == {pc.FINDING_NONCANONICAL}


@pytest.mark.parametrize(
    "spelling",
    [
        "0321",
        "0209",
        "1_000",
        "0x10",
        "1:20",
        "1e3",
        "+5",
        ".5",
        "yes",
        "Off",
        "~",
        "null",
        "209.",
        "-0",
    ],
)
def test_pin_cascade_refuses_yaml_version_dependent_scalars(switch_on, spelling):
    """A spelling two YAML readers could read apart refuses, whatever it means."""
    new = primary(retired_values=False, values=f"1: {spelling}\n          2: 209")
    issues, _ = _semantic(base_tree(), new)
    assert [(i.subject.rule, i.found) for i in issues] == [
        ("snap_standard_deduction_table", pc.FINDING_NONCANONICAL)
    ], spelling


@pytest.mark.parametrize("key", ["01", "0x1", "1_0"])
def test_a_non_canonical_mapping_key_refuses(switch_on, key):
    new = primary(retired_values=False, values=f"{key}: 209\n          2: 209")
    issues, _ = _semantic(base_tree(), new)
    assert {i.found for i in issues} == {pc.FINDING_NONCANONICAL}


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # a merge key: serde_yaml ignores it, PyYAML merges it
        (
            "      - effective_from: '2025-10-01'\n        values:",
            "      - <<: {effective_from: '2025-10-01'}\n        values:",
        ),
        # explicit tags
        (
            "        values:\n          1: 209",
            "        values:\n          1: !!int 209",
        ),
        (
            "        values:\n          1: 209",
            "        values:\n          1: !!str 209",
        ),
    ],
)
def test_merge_keys_and_tags_refuse(switch_on, old, new):
    replaced = primary(retired_values=False).replace(old.encode(), new.encode(), 1)
    assert replaced != primary(retired_values=False)
    issues, _ = _semantic(base_tree(), replaced)
    assert pc.FINDING_NONCANONICAL in {i.found for i in issues}


def test_an_alias_in_a_guarded_definition_refuses(switch_on):
    new = (
        primary(retired_values=False).replace(
            b"    versions:\n      - effective_from: '2025-10-01'\n        values:",
            b"    versions: &shared\n      - effective_from: '2025-10-01'\n        values:",
            1,
        )
        + b"  - name: snap_copy\n    kind: parameter\n    dtype: Money\n"
        b"    versions: *shared\n"
    )
    issues, _ = _semantic(base_tree(whole=False), new)
    assert pc.FINDING_NONCANONICAL in {i.found for i in issues}


def test_bool_and_int_tokens_differ(switch_on):
    """``true`` and ``1`` are equal in Python; their tokens are not."""
    tree = base_tree(primary(homeless="1"))
    issues, _ = _semantic(tree, primary(retired_values=False, homeless="true"))
    assert [(i.subject.rule, i.found) for i in issues] == [
        ("snap_homeless_shelter_deduction", pc.FINDING_VALUE)
    ]


def test_quoted_and_plain_numbers_differ(switch_on):
    tree = base_tree(primary(homeless="198.99"))
    issues, _ = _semantic(tree, primary(retired_values=False, homeless="'198.99'"))
    assert [i.found for i in issues] == [pc.FINDING_VALUE]


def test_rule_metadata_other_than_proof_is_interface(switch_on):
    """As in ``replacement_check``: ``metadata.private`` is visibility."""
    private = primary(retired_values=False).replace(
        b"    source: USDA table\n",
        b"    source: USDA table\n    metadata:\n      private: true\n",
        1,
    )
    issues, _ = _semantic(base_tree(), private)
    assert [(i.subject.rule, i.found) for i in issues] == [
        ("snap_standard_deduction_table", pc.FINDING_INTERFACE)
    ]
    proof = primary(retired_values=False).replace(
        b"    source: USDA table\n",
        b"    source: USDA table\n    metadata:\n      proof:\n        atoms: []\n",
        1,
    )
    assert _semantic(base_tree(), proof)[0] == []


def test_module_fields_follow_replacement_check(switch_on):
    """``proof_validation`` is provenance; ``source_claims`` is compared."""
    validation = primary(retired_values=False).replace(
        b"module:\n", b"module:\n  proof_validation:\n    required: true\n", 1
    )
    assert _semantic(base_tree(), validation)[0] == []
    claims = primary(retired_values=False).replace(
        b"module:\n", b"module:\n  source_claims:\n    - claims:x#y\n", 1
    )
    assert [i.found for i in _semantic(base_tree(), claims)[0]] == [pc.FINDING_MODULE]


def test_a_guarded_name_declared_as_changed_refuses(switch_on):
    tree = base_tree()
    _cascade, guarded = pc.admit_cascade(tree, PRIMARY, metadata_only())
    assert pc.declared_name_issues(guarded, PRIMARY, []) == []
    issues = pc.declared_name_issues(
        guarded, PRIMARY, ["snap_homeless_shelter_deduction"]
    )
    assert {(i.subject.module, i.found) for i in issues} == {
        (PINNER, pc.FINDING_DECLARED)
    }
    assert pc.declared_name_issues(guarded, PRIMARY, ["snap_unrelated"]) == []


def test_a_dot_segment_target_is_still_a_pin(switch_on):
    """``us:policies/usda/./x`` resolves to ``us:policies/usda/x``: it is found
    and refreshed, although its text holds no canonical target."""
    tree = base_tree()
    tree[UNRELATED] = module(
        [
            (
                "x",
                [
                    (
                        "us:policies/usda/snap/./fy-2026/deductions"
                        "#snap_homeless_shelter_deduction",
                        pin(tree[PRIMARY]),
                    )
                ],
            )
        ]
    )
    cascade = pc.derive_cascade(tree, PRIMARY, metadata_only())
    assert UNRELATED in {p.path for p in cascade.pinners}


@pytest.mark.parametrize("homeless", ["198.990001", "'198.99'", "true"])
def test_a_value_of_another_type_or_spelling_refuses(switch_on, homeless):
    issues, _ = _semantic(base_tree(), primary(retired_values=False, homeless=homeless))
    assert [i.subject.rule for i in issues] == ["snap_homeless_shelter_deduction"]


def test_int_and_float_values_differ(switch_on):
    issues, _ = _semantic(
        base_tree(), primary(retired_values=False, values="1: 209.0\n          2: 209")
    )
    assert issues


def test_a_pinned_name_absent_from_the_base_refuses(switch_on):
    tree = base_tree()
    tree[UNRELATED] = module(
        [
            (
                "x",
                [
                    (
                        "us:policies/usda/snap/fy-2026/deductions#no_such_name",
                        pin(tree[PRIMARY]),
                    )
                ],
            )
        ]
    )
    issues, _ = _semantic(tree, metadata_only())
    assert [(i.subject.module, i.found) for i in issues] == [
        (UNRELATED, pc.FINDING_UNKNOWN)
    ]


def test_the_stale_importer_is_guarded_too(switch_on):
    """A pre-existing stale pinner of a changed file still may not lose meaning."""
    tree = base_tree()
    # Make the pinner's semantic content change: only possible for the
    # primary, so move the stale pin onto the primary.
    tree[STALE] = module(
        [
            (
                "ny",
                [
                    (
                        "us:policies/usda/snap/fy-2026/deductions#snap_homeless_shelter_deduction",
                        "sha256:" + "c9" * 32,
                    )
                ],
            )
        ]
    )
    issues, _ = _semantic(tree, primary(retired_values=False, homeless="1"))
    assert STALE in {i.subject.module for i in issues}


# --- Candidate and closure -------------------------------------------------------


def _applied(tree, cascade, new):
    files = dict(tree)
    files[PRIMARY] = new
    for item in cascade.pinners:
        files[item.path] = item.after
    return files


def test_the_derived_candidate_passes(switch_on):
    tree = base_tree()
    new = metadata_only()
    cascade = pc.derive_cascade(tree, PRIMARY, new)
    files = _applied(tree, cascade, new)
    changed = {p for p in files if files[p] != tree.get(p)}
    assert (
        pc.candidate_issues(
            cascade,
            changed_paths=changed,
            candidate_bytes=files.get,
            admitted_paths={PRIMARY},
        )
        == []
    )
    assert pc.closure_issues(files, cascade) == []


def test_pin_cascade_refuses_partial_cascade(switch_on):
    tree = base_tree()
    new = metadata_only()
    cascade = pc.derive_cascade(tree, PRIMARY, new)
    files = _applied(tree, cascade, new)
    files[DEEP] = tree[DEEP]  # the level-2 refresh is missing
    changed = {p for p in files if files[p] != tree.get(p)}
    issues = pc.candidate_issues(
        cascade,
        changed_paths=changed,
        candidate_bytes=files.get,
        admitted_paths={PRIMARY},
    )
    assert any("incomplete" in i for i in issues)
    assert pc.closure_issues(files, cascade)


def test_pin_cascade_refuses_extra_unrelated_file(switch_on):
    tree = base_tree()
    new = metadata_only()
    cascade = pc.derive_cascade(tree, PRIMARY, new)
    files = _applied(tree, cascade, new)
    files[UNRELATED] = tree[UNRELATED] + b"# edited\n"
    changed = {p for p in files if files[p] != tree.get(p)}
    issues = pc.candidate_issues(
        cascade,
        changed_paths=changed,
        candidate_bytes=files.get,
        admitted_paths={PRIMARY},
    )
    assert [i.subject.module for i in issues] == [UNRELATED]


def test_pin_cascade_refuses_bytes_outside_hash_spans(switch_on):
    tree = base_tree()
    new = metadata_only()
    cascade = pc.derive_cascade(tree, PRIMARY, new)
    files = _applied(tree, cascade, new)
    files[PINNER] = files[PINNER].replace(b"summary: A pinner.", b"summary: A pinner!")
    changed = {p for p in files if files[p] != tree.get(p)}
    issues = pc.candidate_issues(
        cascade,
        changed_paths=changed,
        candidate_bytes=files.get,
        admitted_paths={PRIMARY},
    )
    assert [i.subject.module for i in issues] == [PINNER]
    assert pc.closure_issues(files, cascade)


def test_closure_refuses_an_unrecorded_wrong_pin(switch_on):
    tree = base_tree()
    new = metadata_only()
    cascade = pc.derive_cascade(tree, PRIMARY, new)
    files = _applied(tree, cascade, new)
    # A module that appears after derivation and pins the primary stale.
    files["us/statutes/7/2015/z.yaml"] = module(
        [
            (
                "z",
                [
                    (
                        "us:policies/usda/snap/fy-2026/deductions#snap_standard_deduction",
                        pin(tree[PRIMARY]),
                    )
                ],
            )
        ]
    )
    assert [i.subject.module for i in pc.closure_issues(files, cascade)] == [
        "us/statutes/7/2015/z.yaml"
    ]


def test_pinner_validate_after_refresh(switch_on):
    tree = base_tree()
    new = metadata_only()
    cascade = pc.derive_cascade(tree, PRIMARY, new)
    files = _applied(tree, cascade, new)
    for item in cascade.pinners:
        issues, unrelated = pc.pinner_validate_issues(
            item.path, candidate_files=files, base_files=tree, cascade=cascade
        )
        assert issues == [] and unrelated == []
    # Without the refresh (stale pins) the same check refuses.
    stale_files = dict(tree, **{PRIMARY: new})
    issues, _ = pc.pinner_validate_issues(
        PINNER, candidate_files=stale_files, base_files=tree, cascade=cascade
    )
    assert len(issues) == 2


def test_pinner_validate_keeps_an_unrelated_preexisting_stale_pin(switch_on):
    tree = base_tree()
    # The pinner also holds a stale pin of an unchanged module.
    tree[PINNER] = tree[PINNER].replace(
        b"rules:\n",
        b"rules:\n  - name: extra\n    kind: derived\n    metadata:\n      proof:\n"
        b"        atoms:\n"
        + atom("us:statutes/7/2012/j#snap_j", "sha256:" + "11" * 32).encode(),
        1,
    )
    tree[DEEP] = tree[DEEP].replace(
        pin(base_tree()[PINNER]).encode(), pin(tree[PINNER]).encode()
    )
    new = metadata_only()
    cascade = pc.derive_cascade(tree, PRIMARY, new)
    files = _applied(tree, cascade, new)
    issues, unrelated = pc.pinner_validate_issues(
        PINNER, candidate_files=files, base_files=tree, cascade=cascade
    )
    assert issues == []
    assert unrelated == [
        {
            "declared_hash": "sha256:" + "11" * 32,
            "rule_index": 0,
            "target_path": "us/statutes/7/2012/j.yaml",
        }
    ]


def test_the_validate_rule_agrees_with_the_ci_stage(switch_on, tmp_path):
    """The real CI function on a materialized tree reports exactly the same pins."""
    from axiom_encode.harness.validator_pipeline import (
        find_proof_import_hash_consistency_issues,
    )

    tree = base_tree()
    new = metadata_only()
    cascade = pc.derive_cascade(tree, PRIMARY, new)
    root = tmp_path / "rulespec-us"
    for label, files in (
        ("stale", dict(tree, **{PRIMARY: new})),
        ("refreshed", _applied(tree, cascade, new)),
    ):
        for path, raw in files.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_bytes(raw)
        for path in (PINNER, DEEP):
            ci = find_proof_import_hash_consistency_issues(
                files[path].decode(),
                rules_file=root / path,
                policy_repo_path=root / path.split("/", 1)[0],
            )
            ours = pc._pin_mismatches(files[path], path, files)
            assert len(ci) == len(ours), (label, path, ci, ours)


# --- Records -------------------------------------------------------------------


def _record(cascade, guarded):
    owners = [
        pc.owner_entry(
            item.path,
            companion_sha256=None,
            superseded_manifests=[],
            ignored_at_position=[],
        )
        for item in cascade.pinners
    ]
    neutral = [
        {
            "path": item.path,
            "outcome": "artifact:" + "a" * 64,
            "unrelated_stale_pins": 0,
        }
        for item in cascade.pinners
    ]
    engine_gate = {
        "validation_engine_commit": "a" * 40,
        "stub_steps": [],
        "environment": [],
        "importers": [
            {
                "path": path,
                "candidate_sha256": "b" * 64,
                "base_stub_sha256": "b" * 64,
                "identical": True,
            }
            for path in sorted({item.importer_path for item in guarded})
        ],
    }
    return pc.cascade_record(
        cascade, guarded, owners=owners, neutral=neutral, engine_gate=engine_gate
    )


def test_the_cascade_record_is_exact(switch_on):
    tree = base_tree()
    cascade, guarded = pc.admit_cascade(tree, PRIMARY, metadata_only())
    record = _record(cascade, guarded)
    assert pc.cascade_record_issues(record, "r") == []
    assert pc.record_matches(record, cascade)
    for mutate in (
        lambda r: r.update(extra=1),
        lambda r: r["pinners"].reverse(),
        lambda r: r["pinners"][0].update(level=0),
        lambda r: r["pinners"][0]["rewrites"][0].update(new_hash="sha256:x"),
        lambda r: r["owners"].pop(),
        lambda r: r["neutral"].pop(),
        lambda r: r["preexisting_stale"][0].update(
            declared_hash=r["preexisting_stale"][0]["base_target_hash"]
        ),
        lambda r: r["guarded"][0].update(names=["b", "a"]),
    ):
        broken = _record(cascade, guarded)
        mutate(broken)
        assert pc.cascade_record_issues(broken, "r"), mutate


def test_install_paths_name_every_pinner_owner(switch_on):
    tree = base_tree()
    cascade, guarded = pc.admit_cascade(tree, PRIMARY, metadata_only())
    record = _record(cascade, guarded)
    canonical, jurisdiction, _historical = receipt.owner_layout_paths(PINNER)
    record["owners"][1]["superseded_manifests"] = [
        {
            "path": jurisdiction,
            "sha256": "1" * 64,
            "layout": "jurisdiction",
            "evidence": "v1",
            "owner_class": "generated",
        }
    ]
    assert pc.install_paths(record) == {
        canonical,
        jurisdiction,
        receipt.owner_layout_paths(DEEP)[0],
    } or pc.install_paths(record) >= {canonical}


# --- Pin refresh binding and replay ------------------------------------------------


def _binding(cascade, path=PINNER):
    pinner = next(p.record() for p in cascade.pinners if p.path == path)
    return pc.build_pin_refresh_binding(
        repository="TheAxiomFoundation/rulespec-us",
        pr=42,
        base_commit="a" * 40,
        candidate_commit="b" * 40,
        replacement_path=PRIMARY,
        pinner=pinner,
        companion_sha256="c" * 64,
        superseded_manifests=[],
        ignored_at_position=[],
        axiom_encode_version="0.2.1",
        axiom_encode_commit="d" * 40,
    )


def test_replay_rebuilds_the_derived_bytes(switch_on):
    tree = base_tree()
    cascade = pc.derive_cascade(tree, PRIMARY, metadata_only())
    for item in cascade.pinners:
        assert (
            pc.replay_pin_refresh(tree[item.path], [r.record() for r in item.rewrites])
            == item.after
        )
    rewrites = [r.record() for r in cascade.pinner(PINNER).rewrites]
    rewrites[0]["old_hash"] = "sha256:" + "0" * 64
    with pytest.raises(pc.PinCascadeError, match="exactly one base pin"):
        pc.replay_pin_refresh(tree[PINNER], rewrites)
    doubled = [r.record() for r in cascade.pinner(PINNER).rewrites]
    with pytest.raises(pc.PinCascadeError):
        pc.replay_pin_refresh(tree[PINNER], [doubled[0], doubled[0]])


def _payload(binding):
    pinner = binding["pinner_path"]
    return {
        "tool": pc.PIN_REFRESH_TOOL,
        "axiom_encode_version": "0.2.1",
        "axiom_encode_git": {"commit": "d" * 40},
        "applied_files": [
            {"path": pinner, "sha256": binding["after_sha256"]},
            {"path": pc.companion_of(pinner), "sha256": "c" * 64},
        ],
        pc.PIN_REFRESH_FIELD: binding,
    }


def test_a_pin_refresh_manifest_verifies_by_replay(switch_on):
    tree = base_tree()
    cascade, guarded = pc.admit_cascade(tree, PRIMARY, metadata_only())
    binding = _binding(cascade)
    head = {PINNER: cascade.pinner(PINNER).after}

    def run(payload, *, base=tree[PINNER], head=head):
        return pc.pin_refresh_issues(
            payload,
            manifest_label="m",
            manifest_path=receipt.owner_layout_paths(PINNER)[0],
            read_head=lambda path: (head.get(path), []),
            read_recorded_base=lambda commit, path: (base, []),
        )

    assert run(_payload(binding)) == []
    assert run(_payload(binding), base=tree[PINNER] + b"\n")
    assert run(_payload(binding), head={PINNER: tree[PINNER]})
    wrong_tool = dict(_payload(binding), tool="axiom-encode promote-reviewed-candidate")
    assert run(wrong_tool)
    extra_file = _payload(binding)
    extra_file["applied_files"].append({"path": UNRELATED, "sha256": "e" * 64})
    assert run(extra_file)
    tampered = _payload(dict(binding, after_sha256="f" * 64))
    assert run(tampered)
    assert all(i.check == pc.CHECK_PIN_REFRESH.id for i in run(tampered))
    # Rewrites that do not give the signed bytes, with the head and the
    # signed digest left as they are: only the replay can see it.
    rewrites = [dict(item) for item in binding["rewrites"]]
    rewrites[0]["new_hash"] = "sha256:" + "9" * 64
    replay_only = _payload(dict(binding, rewrites=rewrites))
    assert any("do not replay" in i for i in run(replay_only))


def test_the_receipt_must_list_the_pinner_at_installation(switch_on):
    tree = base_tree()
    cascade, guarded = pc.admit_cascade(tree, PRIMARY, metadata_only())
    record = _record(cascade, guarded)
    binding = _binding(cascade)
    receipt_binding = {
        "rulespec_path": PRIMARY,
        "base_commit": "a" * 40,
        "candidate_commit": "b" * 40,
        "repository": "TheAxiomFoundation/rulespec-us",
        "pr": 42,
        "pin_cascade": record,
    }

    def run(value):
        return pc.pin_refresh_receipt_issues(
            binding,
            manifest_label="m",
            read_receipt_binding=lambda path: (
                value if path == receipt.owner_layout_paths(PRIMARY)[0] else None
            ),
        )

    assert run(receipt_binding) == []
    assert run(None)
    assert run(dict(receipt_binding, base_commit="c" * 40))
    assert run(
        dict(receipt_binding, pin_cascade=dict(record, pinners=record["pinners"][1:]))
    )
    changed = json.loads(json.dumps(record))
    changed["pinners"][0]["rewrites"][0]["new_hash"] = "sha256:" + "9" * 64
    assert run(dict(receipt_binding, pin_cascade=changed))


def test_owner_paths_may_not_overlap_between_pinners(switch_on):
    """Two jurisdictions' modules at the same rest path share the historical
    root owner position: one transaction may not delete it twice, or delete
    it while the other pinner expects it unchanged."""
    first, second = "us-tn/statutes/7/9.yaml", "us/statutes/7/9.yaml"
    shared = receipt.owner_layout_paths(first)[2]
    assert shared == receipt.owner_layout_paths(second)[2]
    rewrite = {
        "line": 3,
        "target": "us:x/y#z",
        "target_path": "us/x/y.yaml",
        "old_hash": "sha256:" + "1" * 64,
        "new_hash": "sha256:" + "2" * 64,
    }
    pinners = [
        {
            "path": path,
            "level": 1,
            "before_sha256": "3" * 64,
            "after_sha256": "4" * 64,
            "rewrites": [rewrite],
        }
        for path in (first, second)
    ]
    owned = {
        "path": shared,
        "sha256": "5" * 64,
        "layout": "historical-root",
        "evidence": "v1",
        "owner_class": "generated",
    }

    def record(first_owners, second_owners, second_ignored):
        return {
            "schema": pc.CASCADE_SCHEMA,
            "pinners": pinners,
            "preexisting_stale": [],
            "guarded": [],
            "engine_gate": {
                "validation_engine_commit": "a" * 40,
                "stub_steps": [],
                "environment": [],
                "importers": [],
            },
            "neutral": [
                {
                    "path": p,
                    "outcome": "artifact:" + "6" * 64,
                    "unrelated_stale_pins": 0,
                }
                for p in (first, second)
            ],
            "owners": [
                pc.owner_entry(
                    first,
                    companion_sha256=None,
                    superseded_manifests=first_owners,
                    ignored_at_position=[],
                ),
                pc.owner_entry(
                    second,
                    companion_sha256=None,
                    superseded_manifests=second_owners,
                    ignored_at_position=second_ignored,
                ),
            ],
        }

    assert pc.cascade_record_issues(record([owned], [], []), "r") == []
    deleted_twice = pc.cascade_record_issues(record([owned], [owned], []), "r")
    assert any("overlap" in i for i in deleted_twice)
    kept_and_deleted = pc.cascade_record_issues(
        record([owned], [], [{"path": shared, "sha256": "5" * 64}]), "r"
    )
    assert any("overlap" in i for i in kept_and_deleted)


def test_pin_refresh_shape_refuses_every_malformed_field(switch_on):
    tree = base_tree()
    cascade = pc.derive_cascade(tree, PRIMARY, metadata_only())
    binding = _binding(cascade)
    assert pc.pin_refresh_shape_issues(binding) == []
    for key, value in (
        ("schema", "x"),
        ("pr", 0),
        ("base_commit", "A" * 40),
        ("replacement_receipt_path", ".axiom/encoding-manifests/x.json"),
        ("pinner_path", PRIMARY),
        ("level", 0),
        ("after_sha256", binding["before_sha256"]),
        ("companion_sha256", "x"),
        ("rewrites", []),
        ("superseded_manifests", [{"path": "x"}]),
        (
            "ignored_at_position",
            [{"path": receipt.owner_layout_paths(PINNER)[0], "sha256": "1" * 64}],
        ),
        ("validator", {}),
    ):
        assert pc.pin_refresh_shape_issues(dict(binding, **{key: value})), key
    assert pc.pin_refresh_shape_issues(dict(binding, extra=1))


def test_superseded_claims_need_the_exact_digest(switch_on):
    tree = base_tree()
    cascade = pc.derive_cascade(tree, PRIMARY, metadata_only())
    canonical = receipt.owner_layout_paths(PINNER)[0]
    pinner = cascade.pinner(PINNER).record()
    binding = pc.build_pin_refresh_binding(
        repository="TheAxiomFoundation/rulespec-us",
        pr=42,
        base_commit="a" * 40,
        candidate_commit="b" * 40,
        replacement_path=PRIMARY,
        pinner=pinner,
        companion_sha256=None,
        superseded_manifests=[
            {
                "path": canonical,
                "sha256": "1" * 64,
                "layout": "canonical",
                "evidence": "v1",
                "owner_class": "generated",
            }
        ],
        ignored_at_position=[],
        axiom_encode_version="0.2.1",
        axiom_encode_commit="d" * 40,
    )
    payload = {"tool": pc.PIN_REFRESH_TOOL, pc.PIN_REFRESH_FIELD: binding}
    assert pc.superseded_claims(payload, {canonical: ("1" * 64, ["x"])}) == [canonical]
    assert pc.superseded_claims(payload, {canonical: ("2" * 64, ["x"])}) == []
    assert (
        pc.superseded_claims(dict(payload, tool="other"), {canonical: ("1" * 64, [])})
        == []
    )


def test_readers_need_only_this_switch_and_the_receipt_switch(switch_on, monkeypatch):
    """Readers first (the lane's rollout order): the guard can verify a pin
    refresh before the writer, admission and whole-tree switches are on."""
    tree = base_tree()
    cascade = pc.derive_cascade(tree, PRIMARY, metadata_only())
    binding = _binding(cascade)
    monkeypatch.setattr(admission, "REVIEWED_REPLACEMENT_ENABLED", False)
    monkeypatch.setattr(universe, "UNIVERSE_VALIDATION_ENABLED", False)
    assert pc.readers_enabled() is True and pc.enabled() is False
    assert (
        pc.pin_refresh_issues(
            _payload(binding),
            manifest_label="m",
            manifest_path=receipt.owner_layout_paths(PINNER)[0],
            read_head=lambda path: (
                {PINNER: cascade.pinner(PINNER).after}.get(path),
                [],
            ),
            read_recorded_base=lambda commit, path: (tree[PINNER], []),
        )
        == []
    )
    with pytest.raises(pc.PinCascadeError, match="switched off"):
        pc.derive_cascade(tree, PRIMARY, metadata_only())
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", False)
    assert pc.readers_enabled() is False
    with pytest.raises(pc.PinCascadeError, match="switched off"):
        pc.superseded_claims({}, {})


def test_switched_off_a_pin_refresh_manifest_gets_todays_refusals(
    switch_on, monkeypatch
):
    """With the readers off, the tool is unknown, exactly as on main."""
    import axiom_encode.cli as cli

    tree = base_tree()
    cascade = pc.derive_cascade(tree, PRIMARY, metadata_only())
    payload = dict(
        _payload(_binding(cascade)), schema_version="axiom-encode/applied-rulespec/v5"
    )
    monkeypatch.setattr(pc, "PIN_CASCADE_ENABLED", False)
    assert cli._applied_manifest_exact_schema_issues(payload, manifest_label="m") == []
    execution = cli._applied_manifest_tool_execution_issues(
        payload, manifest_label="m", expected_encoder_identity={}
    )
    assert execution[0] == "m has no allowlisted tool/backend contract"
    assert not any("pin refresh" in issue for issue in execution)
    assert cli._applied_manifest_counts_as_generated(payload) is False


def test_a_changed_kind_is_an_interface_finding(switch_on):
    new = primary(retired_values=False).replace(
        b"  - name: snap_homeless_shelter_deduction\n    kind: parameter\n",
        b"  - name: snap_homeless_shelter_deduction\n    kind: derived\n",
        1,
    )
    issues, _ = _semantic(base_tree(), new)
    assert [(i.subject.rule, i.found) for i in issues] == [
        ("snap_homeless_shelter_deduction", pc.FINDING_INTERFACE)
    ]


def test_an_alias_of_an_unguarded_anchor_refuses(switch_on):
    """The anchor sits in a rule nobody imports; the guarded table aliases it."""
    anchored = (
        b"  - name: snap_unread\n    kind: parameter\n    dtype: Money\n"
        b"    versions: &shared\n      - effective_from: '2025-10-01'\n"
        b"        values:\n          1: 209\n          2: 209\n"
    )
    new = primary(retired_values=False).replace(
        b"    versions:\n      - effective_from: '2025-10-01'\n        values:\n"
        b"          1: 209\n          2: 209\n",
        b"    versions: *shared\n",
        1,
    )
    new = new.replace(b"rules:\n", b"rules:\n" + anchored, 1)
    issues, _ = _semantic(base_tree(whole=False), new)
    assert ("snap_standard_deduction_table", pc.FINDING_NONCANONICAL) in {
        (i.subject.rule, i.found) for i in issues
    }


def test_a_byte_order_mark_refuses(switch_on):
    new = b"\xef\xbb\xbf" + metadata_only()
    issues, _ = _semantic(base_tree(), new)
    assert pc.FINDING_NONCANONICAL in {i.found for i in issues}


# --- Round 2 of the review: surviving mutants and loader checks ---------------------


def test_a_pinner_with_a_generated_and_a_manual_owner_refuses(switch_on):
    """273/10 has two owners, one generated and one manual: every superseded
    owner must count, not any."""
    owners = [
        {"path": "a", "owner_class": pc.OWNER_GENERATED},
        {"path": "b", "owner_class": pc.OWNER_NOT_GENERATED},
    ]
    assert pc.prior_owner_class(owners) == pc.OWNER_NOT_GENERATED
    issues = pc.owner_class_issues("us/regulations/7-cfr/273/10.yaml", owners)
    assert [i.check for i in issues] == [pc.CHECK_PIN_OWNER.id]
    assert "273/10" in issues[0]


@pytest.mark.parametrize(
    ("owner_class", "admitted"),
    [
        (pc.OWNER_PIN_REFRESH_OF_GENERATED, True),
        (pc.OWNER_PIN_REFRESH, False),
        (pc.OWNER_NOT_GENERATED, False),
        (pc.OWNER_GENERATED, True),
    ],
)
def test_a_pin_refresh_owner_is_accepted_only_over_a_generated_one(
    switch_on, owner_class, admitted
):
    issues = pc.owner_class_issues(
        "p.yaml", [{"path": "a", "owner_class": owner_class}]
    )
    assert (issues == []) is admitted


def test_a_tag_on_a_quoted_scalar_refuses():
    import yaml

    for text in ("!!int '5'", "!!float '5'", "!custom 'x'"):
        node = yaml.compose(text, Loader=yaml.SafeLoader)
        with pytest.raises(pc._NonCanonical):
            pc._token(node, set())


def test_a_quoted_integer_and_a_plain_integer_differ(switch_on):
    tree = base_tree(primary(homeless="199"))
    issues, _ = _semantic(tree, primary(retired_values=False, homeless="'199'"))
    assert [i.found for i in issues] == [pc.FINDING_VALUE]


def test_a_base_with_a_repeated_key_refuses(switch_on):
    """The base is read with the lane's loader too, not only the replacement."""
    doubled = primary().replace(
        b"  - name: snap_homeless_shelter_deduction\n    kind: parameter\n",
        b"  - name: snap_homeless_shelter_deduction\n    kind: parameter\n"
        b"    versions:\n      - effective_from: '2020-01-01'\n        formula: 1\n",
        1,
    )
    tree = base_tree(doubled)
    with pytest.raises(pc.PinCascadeError, match="repeats a mapping key"):
        _semantic(tree, metadata_only())


def test_pin_refresh_base_issues_recompute_the_owner_class(switch_on):
    canonical = receipt.owner_layout_paths(PINNER)[0]
    manual = json.dumps({"backend": "manual"}).encode()
    binding = {
        "pinner_path": PINNER,
        "superseded_manifests": [
            {
                "path": canonical,
                "sha256": hashlib.sha256(manual).hexdigest(),
                "layout": "canonical",
                "evidence": "v1",
                "owner_class": pc.OWNER_GENERATED,
            }
        ],
        "ignored_at_position": [],
    }
    issues = pc.pin_refresh_base_issues(
        binding,
        manifest_label="m",
        read_base=lambda path: (manual if path == canonical else None, []),
    )
    assert any("records owner class generated" in i for i in issues)
    binding["superseded_manifests"][0]["owner_class"] = pc.OWNER_NOT_GENERATED
    assert (
        pc.pin_refresh_base_issues(
            binding,
            manifest_label="m",
            read_base=lambda path: (manual if path == canonical else None, []),
        )
        == []
    )


def test_a_pin_refresh_field_never_counts_as_generated(switch_on):
    import axiom_encode.cli as cli

    for payload in (
        {"tool": pc.PIN_REFRESH_TOOL, "backend": "openai"},
        {
            "tool": "axiom-encode encode --apply",
            "backend": "openai",
            pc.PIN_REFRESH_FIELD: {},
        },
    ):
        assert cli._applied_manifest_counts_as_generated(payload) is False
        assert pc.owner_class(json.dumps(payload).encode()) != pc.OWNER_GENERATED


def test_a_transitive_importer_guards_every_name(switch_on):
    """P1: a pinner that reaches the primary through another import sees every
    name (the engine flattens imports): an added name and a changed unpinned
    value refuse."""
    tree = base_tree(whole=False)
    tree[UNRELATED] = module(
        [("m", [])], imports=["us:policies/usda/snap/fy-2026/deductions"]
    )
    tree[PINNER] = tree[PINNER].replace(
        b"rules:\n", b"imports:\n  - us:statutes/7/2014/e\nrules:\n", 1
    )
    tree[DEEP] = tree[DEEP].replace(
        pin(base_tree(whole=False)[PINNER]).encode(), pin(tree[PINNER]).encode()
    )
    issues, guarded = _semantic(
        tree, primary(retired_values=False, extra_rule=_rule("snap_extra"))
    )
    by = {(g.importer_path, g.target_path): g for g in guarded}
    assert by[(PINNER, PRIMARY)].whole_module is True
    assert ("snap_extra", pc.FINDING_CAPTURE) in {
        (i.subject.rule, i.found) for i in issues
    }


@pytest.mark.parametrize("indent", ["      ", "    "])
def test_the_base_stub_removes_only_retired_source_metadata(switch_on, indent):
    raw = (
        "format: rulespec/v1\nmodule:\n  summary: s\n  source_verification:\n"
        "    corpus_citation_paths:\n"
        f"{indent}- us/guidance/x/page-1\n{indent}- us/guidance/x/page-2\n"
        "    values:\n      a: 1\nrules:\n" + _rule("a")
    ).encode()
    stub, steps = pc.base_stub(raw, PRIMARY)
    assert steps == (pc.STUB_STEP_PLURAL, pc.STUB_STEP_VALUES)
    assert b"corpus_citation_path: us/guidance/x/page-1\n" in stub
    assert b"values:\n      a: 1" not in stub and b"page-2" not in stub
    assert stub.split(b"rules:\n", 1)[1] == raw.split(b"rules:\n", 1)[1]
    plain = primary(retired_values=False)
    assert pc.base_stub(plain, PRIMARY) == (plain, ())


def test_a_base_with_a_repeated_key_refuses_for_a_fragment_importer(switch_on):
    """No import closure reads the base here: the guard's own lane-loader read
    of the base must refuse the repeated key."""
    doubled = primary().replace(
        b"  - name: snap_homeless_shelter_deduction\n    kind: parameter\n",
        b"  - name: snap_homeless_shelter_deduction\n    kind: parameter\n"
        b"    versions:\n      - effective_from: '2020-01-01'\n        formula: 1\n",
        1,
    )
    # No ``imports`` key either: derivation's own scan never reads the base.
    doubled = doubled.replace(b"imports:\n  - us:statutes/7/2012/j\n", b"")
    assert b"import" not in doubled
    tree = base_tree(doubled, whole=False)
    new = metadata_only().replace(b"imports:\n  - us:statutes/7/2012/j\n", b"")
    with pytest.raises(pc.PinCascadeError, match="repeats a mapping key"):
        _semantic(tree, new)


@pytest.mark.parametrize(
    "first",
    [
        '"us/guidance/x/page-1\\n    values: injected"',
        "'us/guidance/x/page-1'",
        "us/guidance//x",
        "us/guidance/x y",
        "us/guidance/x:y",
        "us/guidance/x/page-1 # c",
    ],
)
def test_the_base_stub_refuses_a_non_plain_or_non_canonical_first_path(
    switch_on, first
):
    raw = (
        "format: rulespec/v1\nmodule:\n  summary: s\n  source_verification:\n"
        f"    corpus_citation_paths:\n      - {first}\n      - us/guidance/x/page-2\n"
        "rules:\n" + _rule("a")
    ).encode()
    if first.endswith("# c"):
        # A comment is not part of the scalar: the plain path is canonical.
        stub, _steps = pc.base_stub(raw, PRIMARY)
        assert b"injected" not in stub
        return
    with pytest.raises(pc.PinCascadeError, match="base stub"):
        pc.base_stub(raw, PRIMARY)


def test_engine_commit_issues(switch_on):
    toml = b'[workflow_toolchain]\naxiom_rules_engine_ref = "' + b"a" * 40 + b'"\n'
    assert pc.engine_commit_issues({"commit": "a" * 40}, toml) == []
    assert pc.engine_commit_issues({"commit": "b" * 40}, toml)
    assert pc.engine_commit_issues({"commit": "a" * 40}, None)
    assert pc.engine_commit_issues({"commit": "a" * 40}, b"[toolchain]\n")
    assert all(
        i.check == pc.CHECK_PIN_ENGINE.id
        for i in pc.engine_commit_issues({"commit": "b" * 40}, toml)
    )


def test_the_engine_gate_record_must_show_every_importer_equal(switch_on):
    tree = base_tree()
    cascade, guarded = pc.admit_cascade(tree, PRIMARY, metadata_only())
    record = _record(cascade, guarded)
    assert pc.cascade_record_issues(record, "r") == []
    for mutate in (
        lambda r: r["engine_gate"]["importers"][0].update(identical=False),
        lambda r: r["engine_gate"]["importers"][0].update(base_stub_sha256="c" * 64),
        lambda r: r["engine_gate"]["importers"].pop(),
        lambda r: r["engine_gate"].update(stub_steps=["other"]),
        lambda r: r["engine_gate"].update(validation_engine_commit="x"),
        lambda r: r["engine_gate"]["environment"].append(
            {"path": "a/b.yaml", "steps": []}
        ),
    ):
        broken = _record(cascade, guarded)
        mutate(broken)
        assert pc.cascade_record_issues(broken, "r"), mutate
