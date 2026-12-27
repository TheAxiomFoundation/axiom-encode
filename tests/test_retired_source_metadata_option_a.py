"""Plan schema v3: the decided plural-citation shape and the values proof."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode.retired_source_metadata import (
    PLAN_SCHEMA,
    PLAN_SCHEMA_V2,
    PLAN_SCHEMA_V3,
    PLURAL_HISTORY_RATIONALE,
    PLURAL_HISTORY_STATUS,
    RECEIPT_SCHEMA_V3,
    RETIRED_LAYOUT_FINDINGS,
    RetiredSourceMetadataError,
    bind_primaries_to_corpus,
    build_migration,
    finding_changes,
    finding_identity,
    load_plan_bytes,
    require_corpus_binding,
    require_no_new_finding,
    require_no_new_numeric_finding,
    require_values_match_parameters,
    rewrite_source_metadata,
    rule_cited_paths,
    verify_migration_replay,
)

BASE = "a" * 40
TREE = "b" * 40
PRIMARY = "us/statutes/26/example.yaml"
FIRST = "us/regulation/7/273/7"
SECOND = "us/statute/7/2015/d/2"
THIRD = "us/guidance/usda/fns/example-memo/page-1"

RULES = """rules:
  - name: example_rate
    kind: parameter
    dtype: Rate
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            source:
              corpus_citation_path: us/regulation/7/273/7
    versions:
      - effective_from: '2025-01-01'
        formula: '0.20'
  - name: example_table
    kind: parameter
    dtype: Money
    indexed_by: household_size
    versions:
      - effective_from: '2025-01-01'
        values:
          1: 100
          2: 200
  - name: example_output
    kind: derived
    dtype: Money
    versions:
      - effective_from: '2025-01-01'
        formula: example_table * example_rate
"""


# The smallest module whose rules bind the first listed unit.
CITES_FIRST = (
    "rules:\n  - name: cited_rule\n    kind: derived\n    metadata:\n"
    "      proof:\n        atoms:\n          - source:\n"
    f"              corpus_citation_path: {FIRST}\n"
)


def _module(block: str, *, rules: str = CITES_FIRST) -> bytes:
    return (
        "format: rulespec/v1\nmodule:\n  summary: Keep this exact string.\n"
        "  source_verification:\n" + block + rules
    ).encode()


def _plural(*paths: str, indent: str = "      ") -> str:
    return "    corpus_citation_paths:\n" + "".join(
        f"{indent}- {path}\n" for path in paths
    )


UPSTREAM = (
    "    upstream_source_check:\n"
    "      status: checked_higher_authority\n"
    "      checked_paths:\n"
    f"      - {SECOND}\n"
    "      rationale: The statute controls the rule.\n"
)


def _verification(raw: bytes) -> dict:
    return yaml.safe_load(raw)["module"]["source_verification"]


@pytest.mark.parametrize("schema", [PLAN_SCHEMA, PLAN_SCHEMA_V2])
def test_earlier_plan_schemas_still_refuse_a_list_without_one_ancestor(schema):
    with pytest.raises(RetiredSourceMetadataError, match="exactly one ancestor"):
        rewrite_source_metadata(_module(_plural(FIRST, SECOND)), plan_schema=schema)


@pytest.mark.parametrize("indent", ["      ", "    "])
def test_first_listed_path_becomes_primary_and_a_record_keeps_every_path(indent):
    before = _module(_plural(FIRST, SECOND, indent=indent))
    rewrite = rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    assert _verification(rewrite.after) == {
        "corpus_citation_path": FIRST,
        "upstream_source_check": {
            "status": PLURAL_HISTORY_STATUS,
            "checked_paths": [FIRST, SECOND],
            "rationale": PLURAL_HISTORY_RATIONALE,
        },
    }
    assert rewrite.corpus_citation_path == FIRST
    assert rewrite.removed_corpus_citation_paths == (FIRST, SECOND)
    assert rewrite.added_checked_paths == (FIRST, SECOND)
    assert rewrite.created_upstream_source_check is True


def test_only_the_named_block_changes_byte_for_byte():
    """Every byte outside source_verification's edited lines is identical."""

    before = _module(_plural(FIRST, SECOND, indent="    ") + UPSTREAM, rules=RULES)
    after = rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3).after
    old, new = before.decode().splitlines(), after.decode().splitlines()
    removed = [line for line in old if line not in new]
    added = [line for line in new if line not in old]
    assert removed == [
        "    corpus_citation_paths:",
        f"    - {FIRST}",
        f"    - {SECOND}",
    ]
    assert added == [f"    corpus_citation_path: {FIRST}", f"      - {FIRST}"]
    assert before[before.index(b"rules:") :] == after[after.index(b"rules:") :]


def test_missing_paths_are_appended_to_an_existing_record_in_listed_order():
    before = _module(_plural(FIRST, SECOND, THIRD, indent="    ") + UPSTREAM)
    rewrite = rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    verification = _verification(rewrite.after)
    assert verification["corpus_citation_path"] == FIRST
    assert verification["upstream_source_check"] == {
        "status": "checked_higher_authority",
        "checked_paths": [SECOND, FIRST, THIRD],
        "rationale": "The statute controls the rule.",
    }
    assert rewrite.added_checked_paths == (FIRST, THIRD)
    assert rewrite.created_upstream_source_check is False


def test_a_record_that_already_keeps_every_path_is_left_unchanged():
    upstream = UPSTREAM.replace(
        f"      - {SECOND}\n", f"      - {SECOND}\n      - {FIRST}\n"
    )
    before = _module(_plural(FIRST, SECOND) + upstream)
    rewrite = rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    assert rewrite.added_checked_paths == ()
    assert upstream.encode() in rewrite.after


@pytest.mark.parametrize("schema", [PLAN_SCHEMA, PLAN_SCHEMA_V2])
def test_earlier_schemas_keep_the_single_ancestor_rule(schema):
    before = _module(_plural(FIRST + "/a", FIRST))
    rewrite = rewrite_source_metadata(before, plan_schema=schema)
    assert _verification(rewrite.after) == {"corpus_citation_path": FIRST}
    assert rewrite.added_checked_paths is None


# The two shapes on rulespec-us main that have one ancestor of every path:
# us/statutes/26/57.yaml and us/statutes/26/63/c/6.yaml.
SECTION_57 = ("us/statute/26/57/a", "us/statute/26/57/a/5/A", "us/statute/26/57/a/5/C")
SECTION_63 = (
    "us/statute/26/63/c/6",
    "us/statute/26/63/c/6/A",
    "us/statute/26/63/c/6/B",
    "us/statute/26/63/c/6/C",
    "us/statute/26/63/c/6/D",
)


@pytest.mark.parametrize("paths", [SECTION_57, SECTION_63])
@pytest.mark.parametrize("cited", [0, -1])
def test_a_single_ancestor_list_keeps_every_child_path(paths, cited):
    """v3 loses no listed path, also when one path is the ancestor of all."""

    rules = CITES_FIRST.replace(FIRST, paths[cited])
    before = _module(_plural(*paths, indent="    "), rules=rules)
    rewrite = rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    assert _verification(rewrite.after) == {
        "corpus_citation_path": paths[0],
        "upstream_source_check": {
            "status": PLURAL_HISTORY_STATUS,
            "checked_paths": list(paths),
            "rationale": PLURAL_HISTORY_RATIONALE,
        },
    }
    assert rewrite.added_checked_paths == paths


def test_a_single_ancestor_that_is_not_listed_first_is_the_primary():
    before = _module(_plural(FIRST + "/a", FIRST, FIRST + "/b"))
    rewrite = rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    verification = _verification(rewrite.after)
    assert verification["corpus_citation_path"] == FIRST
    assert verification["upstream_source_check"]["checked_paths"] == [
        FIRST + "/a",
        FIRST,
        FIRST + "/b",
    ]


def test_a_single_ancestor_list_appends_children_to_an_existing_record():
    upstream = UPSTREAM.replace(SECOND, FIRST)
    before = _module(_plural(FIRST, FIRST + "/a") + upstream)
    rewrite = rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    assert _verification(rewrite.after)["upstream_source_check"]["checked_paths"] == [
        FIRST,
        FIRST + "/a",
    ]
    assert rewrite.added_checked_paths == (FIRST + "/a",)


def test_singular_and_plural_together_need_the_singular_to_be_first():
    block = f"    corpus_citation_path: {FIRST}\n" + _plural(FIRST, SECOND)
    rewrite = rewrite_source_metadata(_module(block), plan_schema=PLAN_SCHEMA_V3)
    assert _verification(rewrite.after)["corpus_citation_path"] == FIRST
    assert _verification(rewrite.after)["upstream_source_check"]["checked_paths"] == [
        FIRST,
        SECOND,
    ]
    other = f"    corpus_citation_path: {SECOND}\n" + _plural(FIRST, SECOND)
    with pytest.raises(RetiredSourceMetadataError, match="not the first listed"):
        rewrite_source_metadata(_module(other), plan_schema=PLAN_SCHEMA_V3)


@pytest.mark.parametrize(
    ("block", "message"),
    [
        (_plural(FIRST, FIRST), "distinct canonical paths"),
        (_plural("US/Regulation/7/273/7", SECOND), "canonical corpus citation"),
        (_plural(FIRST, SECOND) + "    source_sha256: " + "0" * 64 + "\n", "ambiguous"),
        (
            _plural(FIRST, SECOND)
            + "    upstream_source_check:\n      status: x\n      checked_paths:\n"
            f"      - {SECOND}\n",
            "exact three-field record",
        ),
        (
            _plural(FIRST, SECOND) + "    upstream_source_check:\n      status: x\n"
            f"      checked_paths: [{SECOND}]\n      rationale: y\n",
            "canonical block YAML",
        ),
        (
            _plural(FIRST, SECOND)
            + "    upstream_source_check:\n      status: x\n      checked_paths:\n"
            f"      - {SECOND} # note\n      rationale: y\n",
            "canonical block YAML",
        ),
        ("    corpus_citation_paths: [" + FIRST + ", " + SECOND + "]\n", "block YAML"),
    ],
)
def test_known_bad_plural_shapes_stay_refused(block, message):
    with pytest.raises(RetiredSourceMetadataError, match=message):
        rewrite_source_metadata(_module(block), plan_schema=PLAN_SCHEMA_V3)


def _values(table: str, rate: str = "0.2") -> str:
    return (
        f"    corpus_citation_path: {FIRST}\n    values:\n"
        f"      example_rate: {rate}\n      example_table:\n" + table
    )


def test_values_that_restate_the_parameter_rules_are_removed():
    before = _module(_values("        1: 100\n        2: 200\n"), rules=RULES)
    rewrite = rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    assert _verification(rewrite.after) == {"corpus_citation_path": FIRST}
    assert (
        before[before.index(b"rules:") :]
        == rewrite.after[rewrite.after.index(b"rules:") :]
    )


@pytest.mark.parametrize(
    ("table", "rate", "message"),
    [
        ("        1: 100\n        2: 201\n", "0.2", "differs from the latest version"),
        ("        1: 100\n", "0.2", "differs from the latest version"),
        ("        1: 100\n        2: 200\n", "0.25", "differs from the latest version"),
    ],
)
def test_a_removed_number_without_a_matching_parameter_is_refused(table, rate, message):
    before = _module(_values(table, rate), rules=RULES)
    with pytest.raises(RetiredSourceMetadataError, match=message):
        rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    # The earlier schemas keep their recorded behaviour: they only record it.
    assert rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA).removed_values


def test_a_removed_entry_must_name_a_parameter_rule_not_a_derived_one():
    block = (
        f"    corpus_citation_path: {FIRST}\n    values:\n      example_output: 20\n"
    )
    with pytest.raises(RetiredSourceMetadataError, match="exactly one parameter rule"):
        rewrite_source_metadata(_module(block, rules=RULES), plan_schema=PLAN_SCHEMA_V3)


def test_a_rewrite_can_never_change_a_formula():
    """The structural proof refuses any difference outside the named blocks."""

    from axiom_encode import retired_source_metadata as module

    before = _module(_plural(FIRST, SECOND), rules=RULES)
    original = module._yaml
    calls = {"count": 0}

    def tampered(raw: bytes):
        calls["count"] += 1
        if calls["count"] == 2:
            raw = raw.replace(b"example_table * example_rate", b"example_table")
        return original(raw)

    module._yaml = tampered
    try:
        with pytest.raises(RetiredSourceMetadataError, match="unrelated RuleSpec"):
            rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    finally:
        module._yaml = original


def test_v3_receipt_records_the_decision_and_replays_exactly():
    before = _module(_plural(FIRST, SECOND, indent="    ") + UPSTREAM, rules=RULES)
    plan = load_plan_bytes(
        json.dumps(
            {
                "schema_version": PLAN_SCHEMA_V3,
                "base_commit": BASE,
                "modules": [PRIMARY],
            }
        ).encode()
    )
    migration = build_migration(plan, base_tree=TREE, base_files={PRIMARY: before})
    assert migration.receipt["schema_version"] == RECEIPT_SCHEMA_V3
    (primary,) = migration.receipt["primaries"]
    assert primary["corpus_citation_path"] == FIRST
    assert primary["removed_corpus_citation_paths"] == [FIRST, SECOND]
    assert primary["added_checked_paths"] == [FIRST]
    assert primary["created_upstream_source_check"] is False
    replay = verify_migration_replay(
        migration.receipt_bytes, base_files={PRIMARY: before}
    )
    assert replay.receipt_bytes == migration.receipt_bytes
    forged = json.loads(migration.receipt_bytes)
    forged["primaries"][0]["corpus_citation_path"] = SECOND
    with pytest.raises(RetiredSourceMetadataError):
        verify_migration_replay(
            (json.dumps(forged, sort_keys=True, separators=(",", ":")) + "\n").encode(),
            base_files={PRIMARY: before},
        )
    relabelled = json.loads(migration.receipt_bytes)
    relabelled["schema_version"] = relabelled["schema_version"].replace("/v3", "/v2")
    del relabelled["corpus_binding"]
    with pytest.raises(RetiredSourceMetadataError, match="does not match its plan"):
        verify_migration_replay(
            (
                json.dumps(relabelled, sort_keys=True, separators=(",", ":")) + "\n"
            ).encode(),
            base_files={PRIMARY: before},
        )


def _v3_migration(before: bytes):
    plan = load_plan_bytes(
        json.dumps(
            {
                "schema_version": PLAN_SCHEMA_V3,
                "base_commit": BASE,
                "modules": [PRIMARY],
            }
        ).encode()
    )
    return build_migration(plan, base_tree=TREE, base_files={PRIMARY: before})


def _resolved(citation: str, *, row: str | None = None, sliced: bool = False):
    return SimpleNamespace(
        citation_path=row or citation,
        row=SimpleNamespace(citation_path=row or citation, record_id="record-1"),
        slice_required=sliced,
        stored_body_sha256="c" * 64,
    )


RELEASE = {
    "release_name": "test-release",
    "release_content_sha256": "d" * 64,
    "release_selector_sha256": "e" * 64,
}


def _bound(before: bytes, resolve=_resolved):
    unbound = _v3_migration(before)
    binding = bind_primaries_to_corpus(unbound, resolve, **RELEASE)
    return (
        build_migration(
            unbound.plan,
            base_tree=TREE,
            base_files={PRIMARY: before},
            corpus_binding=binding,
        ),
        binding,
    )


def test_the_receipt_records_the_release_and_the_exact_row_of_the_primary():
    before = _module(_plural(FIRST, SECOND))
    migration, binding = _bound(before)
    assert migration.receipt["corpus_binding"] == {
        **RELEASE,
        "primaries": [
            {
                "path": PRIMARY,
                "corpus_citation_path": FIRST,
                "resolved_corpus_citation_path": FIRST,
                "record_id": "record-1",
                "source_sha256": "c" * 64,
            }
        ],
    }
    require_corpus_binding(migration)
    replay = verify_migration_replay(
        migration.receipt_bytes, base_files={PRIMARY: before}
    )
    assert replay.receipt_bytes == migration.receipt_bytes
    assert _v3_migration(before).receipt["corpus_binding"] is None
    assert _v3_migration(before).receipt_relative != migration.receipt_relative


def test_a_signed_v3_receipt_without_a_corpus_binding_is_refused():
    with pytest.raises(RetiredSourceMetadataError, match="no corpus release binding"):
        require_corpus_binding(_v3_migration(_module(_plural(FIRST, SECOND))))


def test_a_first_path_that_does_not_resolve_in_the_release_is_refused():
    def missing(citation: str):
        raise LookupError(f"no provision row for {citation}")

    with pytest.raises(RetiredSourceMetadataError, match="does not resolve"):
        _bound(_module(_plural(FIRST, SECOND)), missing)


@pytest.mark.parametrize(
    "resolve",
    [
        lambda citation: _resolved(citation, row=citation.rsplit("/", 1)[0]),
        lambda citation: _resolved(citation, sliced=True),
        lambda citation: SimpleNamespace(
            citation_path=citation.rsplit("/", 1)[0],
            row=SimpleNamespace(citation_path=citation, record_id="r"),
            slice_required=False,
            stored_body_sha256="c" * 64,
        ),
        lambda citation: SimpleNamespace(
            citation_path=citation,
            row=SimpleNamespace(
                citation_path=citation.rsplit("/", 1)[0], record_id="r"
            ),
            slice_required=False,
            stored_body_sha256="c" * 64,
        ),
    ],
    ids=["parent-row", "sliced-parent", "resolved-as-parent", "row-of-parent"],
)
def test_a_primary_that_only_a_parent_row_contains_is_refused(resolve):
    """The resolver's parent-row fallback does not bind a promoted primary."""

    with pytest.raises(RetiredSourceMetadataError, match="no exact row of its own"):
        _bound(_module(_plural(FIRST, SECOND)), resolve)


def test_an_unchanged_singular_citation_is_not_bound_by_the_migration():
    before = _module(_values("        1: 100\n        2: 200\n"), rules=RULES)

    def missing(citation: str):
        raise LookupError(citation)

    migration, binding = _bound(before, missing)
    assert binding["primaries"] == []
    require_corpus_binding(migration)


def _reserialized(receipt: dict) -> bytes:
    receipt = dict(receipt)
    receipt.pop("identity_sha256", None)
    from axiom_encode.retired_source_metadata import (
        canonical_json_bytes,
        receipt_identity_sha256,
    )

    receipt["identity_sha256"] = receipt_identity_sha256(receipt)
    return canonical_json_bytes(receipt) + b"\n"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda binding: binding["primaries"][0].update(
                resolved_corpus_citation_path="us/regulation/7/273"
            ),
            "not bound to its own exact corpus row",
        ),
        (lambda binding: binding["primaries"].clear(), "exactly the promoted"),
        (
            lambda binding: binding["primaries"][0].update(corpus_citation_path=SECOND),
            "not bound to its own|exactly the promoted",
        ),
        (lambda binding: binding.update(extra="x"), "exact schema"),
        (lambda binding: binding.update(release_content_sha256="D" * 64), "exact"),
        (lambda binding: binding["primaries"][0].pop("record_id"), "exact schema"),
        (
            lambda binding: binding["primaries"][0].update(source_sha256="short"),
            "exact schema",
        ),
    ],
)
def test_a_receipt_with_a_changed_corpus_binding_does_not_replay(change, message):
    before = _module(_plural(FIRST, SECOND))
    migration, _ = _bound(before)
    forged = json.loads(migration.receipt_bytes)
    change(forged["corpus_binding"])
    with pytest.raises(RetiredSourceMetadataError, match=message):
        verify_migration_replay(_reserialized(forged), base_files={PRIMARY: before})


def test_a_v3_receipt_must_carry_the_corpus_binding_field():
    before = _module(_plural(FIRST, SECOND))
    forged = json.loads(_v3_migration(before).receipt_bytes)
    del forged["corpus_binding"]
    with pytest.raises(RetiredSourceMetadataError, match="unsupported exact schema"):
        verify_migration_replay(_reserialized(forged), base_files={PRIMARY: before})


def test_an_earlier_plan_schema_takes_no_corpus_binding():
    before = _module(_plural(FIRST, FIRST + "/a"))
    plan = load_plan_bytes(
        json.dumps(
            {
                "schema_version": PLAN_SCHEMA_V2,
                "base_commit": BASE,
                "modules": [PRIMARY],
            }
        ).encode()
    )
    assert (
        "corpus_binding"
        not in build_migration(
            plan, base_tree=TREE, base_files={PRIMARY: before}
        ).receipt
    )
    with pytest.raises(
        RetiredSourceMetadataError, match="needs migration plan schema v3"
    ):
        build_migration(
            plan,
            base_tree=TREE,
            base_files={PRIMARY: before},
            corpus_binding={**RELEASE, "primaries": []},
        )


# ---- the primary must be a unit that the module's own rules cite ----


def test_the_rules_of_a_module_name_the_units_they_cite():
    payload = yaml.safe_load(_module(_plural(FIRST, SECOND), rules=RULES))
    assert rule_cited_paths(payload) == (FIRST,)
    payload["module"]["source_verification"]["corpus_citation_path"] = SECOND
    assert rule_cited_paths(payload) == (FIRST,)


def test_only_a_proof_atom_source_makes_a_unit_a_cited_unit():
    """A ``corpus_citation_path`` key in a note is no proof binding.

    The kept case of confirm round 2: the list names the statute first and the
    regulation second, the one proof atom cites the regulation, and a rule's
    ``notes`` name the statute. The statute must not become the primary.
    """

    rules = (
        "rules:\n  - name: cited_rule\n    kind: derived\n"
        f"    notes:\n      corpus_citation_path: {SECOND}\n"
        "    metadata:\n      proof:\n        atoms:\n          - source:\n"
        f"              corpus_citation_path: {FIRST}\n"
    )
    before = _module(_plural(SECOND, FIRST), rules=rules)
    assert rule_cited_paths(yaml.safe_load(before)) == (FIRST,)
    with pytest.raises(RetiredSourceMetadataError, match="needs a reviewed decision"):
        rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    # With the regulation listed first the same module is admitted, and the
    # receipt names the one unit that a proof atom cites.
    admitted = _module(_plural(FIRST, SECOND), rules=rules)
    rewrite = rewrite_source_metadata(admitted, plan_schema=PLAN_SCHEMA_V3)
    assert rewrite.corpus_citation_path == FIRST
    assert rewrite.rule_cited_paths == (FIRST,)


@pytest.mark.parametrize(
    "place",
    [
        "    source:\n      corpus_citation_path: PATH\n",
        "    metadata:\n      corpus_citation_path: PATH\n",
        "    metadata:\n      proof:\n        corpus_citation_path: PATH\n",
        "    metadata:\n      proof:\n        atoms:\n"
        "          - corpus_citation_path: PATH\n",
        "    metadata:\n      proof:\n        atoms:\n          - import:\n"
        "              corpus_citation_path: PATH\n",
    ],
    ids=["rule-source", "metadata", "proof", "atom", "atom-import"],
)
def test_a_citation_key_outside_an_atom_source_is_not_counted(place):
    rules = "rules:\n  - name: other\n    kind: derived\n" + place.replace(
        "PATH", SECOND
    )
    assert rule_cited_paths(yaml.safe_load(_module(_plural(FIRST), rules=rules))) == ()


def test_a_rule_level_proof_counts_when_the_rule_has_no_metadata_proof():
    rules = (
        "rules:\n  - name: other\n    kind: derived\n    proof:\n      atoms:\n"
        f"        - source:\n            corpus_citation_path: {SECOND}\n"
    )
    assert rule_cited_paths(yaml.safe_load(_module(_plural(FIRST), rules=rules))) == (
        SECOND,
    )


@pytest.mark.parametrize(
    "rules",
    ["rules: []\n", CITES_FIRST.replace(FIRST, SECOND)],
    ids=["rules-cite-no-unit", "rules-cite-only-the-second-unit"],
)
def test_a_list_that_spans_units_needs_rules_that_cite_the_first_path(rules):
    before = _module(_plural(FIRST, SECOND), rules=rules)
    with pytest.raises(RetiredSourceMetadataError, match="needs a reviewed decision"):
        rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    mixed = _module(
        f"    corpus_citation_path: {FIRST}\n" + _plural(FIRST, SECOND), rules=rules
    )
    with pytest.raises(RetiredSourceMetadataError, match="needs a reviewed decision"):
        rewrite_source_metadata(mixed, plan_schema=PLAN_SCHEMA_V3)


def test_rules_that_cite_several_listed_units_keep_the_first_as_primary():
    rules = CITES_FIRST + CITES_FIRST.replace(FIRST, SECOND).replace("rules:\n", "")
    before = _module(_plural(FIRST, SECOND), rules=rules)
    rewrite = rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    assert rewrite.corpus_citation_path == FIRST
    assert rewrite.rule_cited_paths == (FIRST, SECOND)
    (record,) = _v3_migration(before).receipt["primaries"]
    assert record["rule_cited_paths"] == [FIRST, SECOND]


def test_a_singular_citation_beside_a_list_with_one_ancestor_stays_the_primary():
    """The module's own singular field wins over the ancestor of the list."""

    child = FIRST + "/a"
    block = f"    corpus_citation_path: {child}\n" + _plural(child, FIRST)
    before = _module(block, rules=CITES_FIRST.replace(FIRST, child))
    rewrite = rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    assert rewrite.corpus_citation_path == child
    assert _verification(rewrite.after)["upstream_source_check"]["checked_paths"] == [
        child,
        FIRST,
    ]


# ---- the values proof compares the latest version only ----

TWO_VERSIONS = RULES.replace(
    "      - effective_from: '2025-01-01'\n        formula: '0.20'\n",
    "      - effective_from: '2025-01-01'\n        formula: '0.20'\n"
    "      - effective_from: '2024-01-01'\n        formula: '0.15'\n",
)


def _rate_only(rate: str) -> str:
    return (
        f"    corpus_citation_path: {FIRST}\n    values:\n      example_rate: {rate}\n"
    )


def test_a_removed_value_must_restate_the_latest_version_not_an_earlier_one():
    assert TWO_VERSIONS != RULES
    latest = _module(_rate_only("0.2"), rules=TWO_VERSIONS)
    rewrite = rewrite_source_metadata(latest, plan_schema=PLAN_SCHEMA_V3)
    assert rewrite.removed_values_versions == {"example_rate": "2025-01-01"}
    (record,) = _v3_migration(latest).receipt["primaries"]
    assert record["removed_values_versions"] == {"example_rate": "2025-01-01"}
    earlier = _module(_rate_only("0.15"), rules=TWO_VERSIONS)
    with pytest.raises(
        RetiredSourceMetadataError, match=r"latest version \(2025-01-01\)"
    ):
        rewrite_source_metadata(earlier, plan_schema=PLAN_SCHEMA_V3)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            "      - effective_from: '2024-01-01'\n        formula: '0.15'\n",
            "      - effective_from: '2025-01-01'\n        formula: '0.15'\n",
            "exactly one latest version",
        ),
        (
            "      - effective_from: '2024-01-01'\n        formula: '0.15'\n",
            "      - formula: '0.15'\n",
            "without an ISO effective_from",
        ),
        (
            "      - effective_from: '2024-01-01'\n        formula: '0.15'\n",
            "      - effective_from: 'latest'\n        formula: '0.15'\n",
            "without an ISO effective_from",
        ),
    ],
)
def test_a_parameter_without_one_dated_latest_version_is_refused(old, new, message):
    assert old in TWO_VERSIONS
    before = _module(_rate_only("0.2"), rules=TWO_VERSIONS.replace(old, new))
    with pytest.raises(RetiredSourceMetadataError, match=message):
        rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)


def test_a_parameter_without_versions_is_refused():
    rules = "rules:\n  - name: example_rate\n    kind: parameter\n"
    with pytest.raises(RetiredSourceMetadataError, match="exactly one latest version"):
        rewrite_source_metadata(
            _module(_rate_only("0.2"), rules=rules), plan_schema=PLAN_SCHEMA_V3
        )


def test_two_parameter_rules_with_the_removed_name_are_refused():
    """Mutation: "exactly one" weakened to "at least one"."""

    duplicate = (
        RULES + "  - name: example_rate\n    kind: parameter\n    versions:\n"
        "      - effective_from: '2026-01-01'\n        formula: '0.30'\n"
    )
    before = _module(_rate_only("0.2"), rules=duplicate)
    with pytest.raises(RetiredSourceMetadataError, match="exactly one parameter rule"):
        rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)


@pytest.mark.parametrize(
    ("formula", "removed"),
    [
        ("'０.２'", "0.2"),  # full-width digits
        ("'٠.٢'", "0.2"),  # Arabic-Indic digits
        ("null", "null"),
        ("~", "~"),
    ],
)
def test_only_an_ascii_number_restates_a_removed_number(formula, removed):
    rules = RULES.replace("formula: '0.20'", f"formula: {formula}")
    assert rules != RULES
    before = _module(_rate_only(removed), rules=rules)
    with pytest.raises(RetiredSourceMetadataError, match="differs from the latest"):
        rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)


def test_the_values_proof_returns_the_matched_dates():
    payload = yaml.safe_load(_module(_rate_only("0.2"), rules=TWO_VERSIONS))
    assert require_values_match_parameters(payload, {"example_rate": 0.2}) == {
        "example_rate": "2025-01-01"
    }


def test_a_comment_inside_a_removed_values_block_is_refused():
    block = _values("        1: 100\n        # checked by hand\n        2: 200\n")
    with pytest.raises(RetiredSourceMetadataError, match="contains a comment"):
        rewrite_source_metadata(_module(block, rules=RULES), plan_schema=PLAN_SCHEMA_V3)
    # The earlier schemas record the block text and prove nothing about it.
    assert "# checked by hand" in (
        rewrite_source_metadata(
            _module(block, rules=RULES), plan_schema=PLAN_SCHEMA
        ).removed_values_yaml
    )


# ---- checked_paths: no comment anywhere in the list ----


@pytest.mark.parametrize(
    "items",
    [
        f"      - {SECOND} # first item\n      - {THIRD}\n",
        f"      - {SECOND}\n      # between items\n      - {THIRD}\n",
        f"      - {SECOND}\n\n      - {THIRD}\n",
        f"      - {SECOND}\n      - {THIRD} # last item\n",
    ],
    ids=["first-item", "own-line", "blank-line", "last-item"],
)
def test_a_comment_or_gap_in_checked_paths_is_refused(items):
    block = (
        _plural(FIRST, SECOND, THIRD)
        + "    upstream_source_check:\n      status: x\n      checked_paths:\n"
        + items
        + "      rationale: y\n"
    )
    with pytest.raises(RetiredSourceMetadataError, match="canonical block YAML"):
        rewrite_source_metadata(_module(block), plan_schema=PLAN_SCHEMA_V3)


# ---- one test for each mutation that survived the first review ----


@pytest.mark.parametrize("field", ["status", "rationale"])
@pytest.mark.parametrize("value", ["[a, b]", "{a: b}", "1", "true", "~"])
def test_status_and_rationale_of_an_existing_record_must_be_strings(field, value):
    upstream = (
        "    upstream_source_check:\n      status: x\n      checked_paths:\n"
        f"      - {SECOND}\n      rationale: y\n"
    ).replace(f"{field}: {'x' if field == 'status' else 'y'}", f"{field}: {value}")
    before = _module(_plural(FIRST, SECOND) + upstream)
    with pytest.raises(RetiredSourceMetadataError, match="exact three-field record"):
        rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)


def test_the_written_record_uses_the_decided_status_and_rationale_text():
    assert PLURAL_HISTORY_STATUS == "plural_citation_history"
    assert PLURAL_HISTORY_RATIONALE == (
        "The removed plural corpus_citation_paths field listed these paths and "
        "the first listed path is the primary citation"
    )
    after = rewrite_source_metadata(
        _module(_plural(FIRST, SECOND)), plan_schema=PLAN_SCHEMA_V3
    ).after.decode()
    assert (
        "    upstream_source_check:\n"
        "      status: plural_citation_history\n"
        "      checked_paths:\n"
        f"        - {FIRST}\n        - {SECOND}\n"
        f"      rationale: {PLURAL_HISTORY_RATIONALE}\n"
    ) in after


def test_overlapping_edits_are_refused_before_any_byte_changes(monkeypatch):
    from axiom_encode import retired_source_metadata as module

    before = _module(_plural(FIRST, SECOND, THIRD) + UPSTREAM)
    start = before.decode().index("    corpus_citation_paths:") + 4
    monkeypatch.setattr(
        module, "_checked_paths_insertion", lambda *_: (start, start + 8, "")
    )
    with pytest.raises(RetiredSourceMetadataError, match="migration edits overlap"):
        rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)


def test_the_second_proof_holds_without_the_first(monkeypatch):
    """The node proof shares no parsed object with the constructor proof.

    The constructor proof is switched off and one edit is widened to delete the
    next line of the module. The node proof alone must refuse the result.
    """

    from axiom_encode import retired_source_metadata as module

    before = (
        "format: rulespec/v1\nmodule:\n  source_verification:\n"
        + _plural(FIRST, SECOND, THIRD)
        + UPSTREAM
        + "  summary: Keep this exact string.\n"
        + CITES_FIRST
    ).encode()
    assert rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3).after
    line = "  summary: Keep this exact string.\n"
    start = before.decode().index(line)
    monkeypatch.setattr(
        module, "_checked_paths_insertion", lambda *_: (start, start + len(line), "")
    )
    with pytest.raises(RetiredSourceMetadataError, match="unrelated RuleSpec"):
        rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    monkeypatch.setattr(module, "_typed_structure", lambda value: None)
    with pytest.raises(RetiredSourceMetadataError, match="outside source_verification"):
        rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)


def test_the_second_proof_sees_a_changed_scalar_that_loads_to_the_same_value(
    monkeypatch,
):
    """``0.20`` and ``0.2`` construct the same number; the node proof differs."""

    from axiom_encode import retired_source_metadata as module

    assert module._shape_outside_source_verification(
        b"module:\n  a: 0.20\n"
    ) != module._shape_outside_source_verification(b"module:\n  a: 0.2\n")
    assert module._shape_outside_source_verification(
        b"module:\n  source_verification:\n    a: 1\n  b: 2\n"
    ) == module._shape_outside_source_verification(
        b"module:\n  b: 2\n  source_verification: {}\n"
    )


def test_a_removed_boolean_restates_only_the_same_boolean():
    """Mutation: the boolean guard of the value comparison removed."""

    rules = RULES.replace("formula: '0.20'", "value: true")
    assert rules != RULES
    before = _module(_rate_only("true"), rules=rules)
    assert rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3).removed_values
    for removed in ("false", "1", "'true'"):
        with pytest.raises(RetiredSourceMetadataError, match="differs from the latest"):
            rewrite_source_metadata(
                _module(_rate_only(removed), rules=rules), plan_schema=PLAN_SCHEMA_V3
            )


# ---- one primary citation must not make a number ungrounded ----

TABLE_ON_SECOND_UNIT = f"""rules:
  - name: first_amount
    kind: parameter
    dtype: Money
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            source:
              corpus_citation_path: {FIRST}
    versions:
      - effective_from: '2025-01-01'
        formula: '1305'
  - name: second_table
    kind: parameter
    dtype: Money
    indexed_by: household_size
    metadata:
      proof:
        atoms:
          - path: versions[0].values
            kind: parameter_table
            source:
              corpus_citation_path: {SECOND}
              value_key: second_table
              table:
                header: Gross Monthly Income Limit
                row_key: household_size
                column_key: all_states
    versions:
      - effective_from: '2025-10-01'
        values:
          1: 2152
          2: 2909
"""
UNIT_TEXT = {
    FIRST: "The net monthly income limit is $1,305 for one person.",
    SECOND: "Gross Monthly Income Limit: 1 person $2,152; 2 persons $2,909.",
}


def _grounding(rules: str, texts=UNIT_TEXT):
    before = _module(_plural(FIRST, SECOND), rules=rules)
    migration = _v3_migration(before)
    require_no_new_numeric_finding(
        migration, base_files={PRIMARY: before}, source_text=texts.get
    )


def test_a_table_atom_on_a_second_unit_is_grounded_by_the_unit_it_cites():
    """The real shape of the FY 2026 income eligibility standards module.

    Owner decision of 2026-12-17: the number is checked against the unit that
    its own rule cites. Before that decision this module was refused.
    """

    _grounding(TABLE_ON_SECOND_UNIT)


def test_a_table_atom_that_cites_the_first_unit_for_the_second_is_refused():
    """The table is on the second unit; its rule cites the first one."""

    rules = TABLE_ON_SECOND_UNIT.replace(
        f"              corpus_citation_path: {SECOND}\n"
        "              value_key: second_table\n",
        f"              corpus_citation_path: {FIRST}\n"
        "              value_key: second_table\n",
    )
    assert rules != TABLE_ON_SECOND_UNIT
    with pytest.raises(RetiredSourceMetadataError) as refusal:
        _grounding(rules)
    message = str(refusal.value)
    assert PRIMARY in message and "2 numeric finding(s) appear" in message
    assert "2152" in message and "needs a reviewed decision" in message


def test_a_citation_only_atom_on_a_second_unit_keeps_its_grounding():
    """Without table cells the atom falls back to the text of its own unit."""

    rules = TABLE_ON_SECOND_UNIT.replace(
        "              value_key: second_table\n"
        "              table:\n"
        "                header: Gross Monthly Income Limit\n"
        "                row_key: household_size\n"
        "                column_key: all_states\n",
        "",
    )
    assert rules != TABLE_ON_SECOND_UNIT
    _grounding(rules)


def test_a_finding_that_the_base_has_too_is_not_a_new_finding():
    """A number that no listed unit states is ungrounded before and after."""

    texts = {FIRST: UNIT_TEXT[FIRST], SECOND: "No amount is stated here."}
    rules = TABLE_ON_SECOND_UNIT.replace(
        "              value_key: second_table\n"
        "              table:\n"
        "                header: Gross Monthly Income Limit\n"
        "                row_key: household_size\n"
        "                column_key: all_states\n",
        "",
    )
    _grounding(rules, texts)
    # A unit that the release does not hold grounds nothing before or after.
    _grounding(TABLE_ON_SECOND_UNIT, {FIRST: UNIT_TEXT[FIRST], SECOND: None})


def test_a_module_without_a_promoted_primary_is_not_checked():
    before = _module(_values("        1: 100\n        2: 200\n"), rules=RULES)

    def never(citation):
        raise AssertionError(citation)

    require_no_new_numeric_finding(
        _v3_migration(before), base_files={PRIMARY: before}, source_text=never
    )


# ---- no changed module may gain or lose a validator finding unseen ----

IMPORTER = "us/statutes/26/importer.yaml"
PLURAL_FINDING, LOCATOR_FINDING = RETIRED_LAYOUT_FINDINGS


def _untyped(message: str, mode: str = "blocking") -> dict:
    return {
        "mode": mode,
        "check": None,
        "subject": {},
        "expected": None,
        "message": message,
    }


def _typed(check: str, *, rule: str, expected: str, message: str, **subject) -> dict:
    return {
        "mode": "blocking",
        "check": check,
        "subject": {"rule": rule, **subject},
        "expected": expected,
        "message": message,
    }


LIMITATION = _untyped(
    "Source limitation not applied: `credit_amount` is a final amount-style output."
)
KEPT = _typed(
    "proof:source/unresolved",
    rule="cited_rule",
    expected="a unit of the release",
    message="Rule `cited_rule` cites a unit that the release does not hold.",
)
RETIRED = [_untyped(PLURAL_FINDING), _untyped(LOCATOR_FINDING)]


def _with_importer():
    """A plural module and one importer whose pin the cascade rewrites."""

    import hashlib

    before = _module(_plural(FIRST, SECOND))
    importer = (
        "format: rulespec/v1\nimports:\n  - us:statutes/26/example#amount\n"
        "rules:\n  - name: result\n    metadata:\n      proof:\n        atoms:\n"
        "          - kind: import\n            import:\n"
        "              target: us:statutes/26/example#amount\n"
        f"              hash: sha256:{hashlib.sha256(before).hexdigest()}\n"
    ).encode()
    plan = load_plan_bytes(
        json.dumps(
            {
                "schema_version": PLAN_SCHEMA_V3,
                "base_commit": BASE,
                "modules": [PRIMARY],
            }
        ).encode()
    )
    migration = build_migration(
        plan, base_tree=TREE, base_files={PRIMARY: before, IMPORTER: importer}
    )
    assert sorted(item.path.as_posix() for item in migration.files) == [
        PRIMARY,
        IMPORTER,
    ]
    return migration


def _compare(table: dict, migration=None):
    """Run the check with the findings of ``table[(path, side)]``."""

    calls = []

    def findings(path, side):
        calls.append((path, side))
        return table.get((path, side), [])

    report = require_no_new_finding(migration or _with_importer(), findings=findings)
    return report, calls


def test_every_changed_file_is_compared_on_both_trees():
    report, calls = _compare(
        {(PRIMARY, "before"): [KEPT, *RETIRED], (PRIMARY, "after"): [KEPT]}
    )
    assert calls == [
        (PRIMARY, "before"),
        (PRIMARY, "after"),
        (IMPORTER, "before"),
        (IMPORTER, "after"),
    ]
    assert [
        (item["path"], item["findings_before"], item["findings_after"])
        for item in report
    ] == [
        (PRIMARY, 3, 1),
        (IMPORTER, 0, 0),
    ]
    # The two findings of the retired layout go, and the report names both.
    assert [
        (item["message"], item["reason"]) for item in report[0]["removed_findings"]
    ] == [(PLURAL_FINDING, "retired-layout"), (LOCATOR_FINDING, "retired-layout")]
    assert report[1]["removed_findings"] == []


def test_a_gained_source_text_finding_that_is_not_numeric_refuses_the_plan():
    """The known-bad case: a check reads the primary's text and now speaks."""

    with pytest.raises(RetiredSourceMetadataError) as refusal:
        _compare(
            {
                (PRIMARY, "before"): [KEPT, *RETIRED],
                (PRIMARY, "after"): [KEPT, LIMITATION],
            }
        )
    message = str(refusal.value)
    assert message.startswith(PRIMARY + ": the migration changes")
    assert "1 gained, 0 gone" in message and "checks: untyped" in message
    assert "Source limitation not applied" in message
    assert "needs a reviewed decision" in message


def test_a_gained_finding_of_an_importer_refuses_the_plan():
    with pytest.raises(RetiredSourceMetadataError, match="^" + IMPORTER + ": "):
        _compare({(IMPORTER, "after"): [LIMITATION]})


@pytest.mark.parametrize("mode", ["advisory", "report"])
def test_a_gained_advisory_or_report_finding_refuses_the_plan(mode):
    gained = {**KEPT, "mode": mode, "subject": {"rule": "another_rule"}}
    with pytest.raises(RetiredSourceMetadataError, match="1 gained"):
        _compare({(PRIMARY, "before"): [KEPT], (PRIMARY, "after"): [KEPT, gained]})


def test_a_second_finding_with_one_identity_is_a_gained_finding():
    with pytest.raises(RetiredSourceMetadataError, match="1 gained"):
        _compare({(PRIMARY, "before"): [KEPT], (PRIMARY, "after"): [KEPT, KEPT]})
    _compare({(PRIMARY, "before"): [KEPT, KEPT], (PRIMARY, "after"): [KEPT, KEPT]})


def test_a_finding_that_goes_and_is_not_of_the_retired_layout_refuses_the_plan():
    """A number that only the primary's text grounds is a changed result."""

    with pytest.raises(RetiredSourceMetadataError) as refusal:
        _compare({(PRIMARY, "before"): [KEPT, LIMITATION], (PRIMARY, "after"): [KEPT]})
    assert "0 gained, 1 gone that the retired layout does not explain" in str(
        refusal.value
    )


@pytest.mark.parametrize("message", RETIRED_LAYOUT_FINDINGS)
def test_a_retired_layout_finding_may_go_only_on_a_primary(message):
    _compare({(PRIMARY, "before"): [_untyped(message)]})
    with pytest.raises(RetiredSourceMetadataError, match="1 gone"):
        _compare({(IMPORTER, "before"): [_untyped(message)]})
    # The exception is the exact untyped text, not a text that contains it.
    with pytest.raises(RetiredSourceMetadataError, match="1 gone"):
        _compare({(PRIMARY, "before"): [_untyped(message + " More.")]})
    with pytest.raises(RetiredSourceMetadataError, match="1 gone"):
        _compare(
            {
                (PRIMARY, "before"): [
                    _typed("some:check", rule="r", expected="e", message=message)
                ]
            }
        )


NO_UNIT = {
    **KEPT,
    "check": "proof:source-evidence/excerpt-required",
    "mode": "report",
    "expected": "verbatim excerpt of the module unit",
    "message": "Rule `cited_rule` quotes no text of `<no unit>`: 1 excerpt(s) "
    "cite another unit.",
}
VALUE_MISSING = _untyped(
    f"Source verification value missing: `{FIRST}` does not contain `rate` = 0.2."
)


def test_a_finding_about_the_missing_unit_may_go_with_the_plural_list():
    """The excerpt of the rule cites the primary, so the finding is answered."""

    report, _ = _compare(
        {(PRIMARY, "before"): [NO_UNIT, KEPT], (PRIMARY, "after"): [KEPT]}
    )
    assert [
        (item["check"], item["reason"]) for item in report[0]["removed_findings"]
    ] == [("report:proof:source-evidence/excerpt-required", "no-module-unit")]
    # The same check in blocking mode is the same finding.
    report, _ = _compare({(PRIMARY, "before"): [{**NO_UNIT, "mode": "blocking"}]})
    assert [item["reason"] for item in report[0]["removed_findings"]] == [
        "no-module-unit"
    ]
    # Another check whose message names the missing unit is not explained,
    # typed or untyped.
    for other in (
        {**NO_UNIT, "check": "proof:source/unresolved"},
        {**NO_UNIT, "check": "proof:source-evidence/excerpt-required-not"},
        _untyped(NO_UNIT["message"]),
        _untyped("The module unit `<no unit>` states no rate."),
    ):
        with pytest.raises(RetiredSourceMetadataError, match="0 gained, 1 gone"):
            _compare({(PRIMARY, "before"): [other]})
    # Not on an importer, and not on a module that keeps its one citation.
    with pytest.raises(RetiredSourceMetadataError, match="1 gone"):
        _compare({(IMPORTER, "before"): [NO_UNIT]})
    values_only = _v3_migration(_module(_rate_only("0.2"), rules=RULES))
    with pytest.raises(RetiredSourceMetadataError, match="1 gone"):
        _compare({(PRIMARY, "before"): [NO_UNIT]}, values_only)


def test_a_values_finding_may_go_only_with_the_values_of_the_module():
    values_only = _v3_migration(_module(_rate_only("0.2"), rules=RULES))
    report, _ = _compare({(PRIMARY, "before"): [VALUE_MISSING]}, values_only)
    assert [item["reason"] for item in report[0]["removed_findings"]] == [
        "removed-values"
    ]
    # A module that removes no ``values`` cannot lose such a finding.
    with pytest.raises(RetiredSourceMetadataError, match="1 gone"):
        _compare({(PRIMARY, "before"): [VALUE_MISSING]})
    # Another finding of the same check family is not explained.
    other = _untyped("Source verification source missing: `x` was not found.")
    with pytest.raises(RetiredSourceMetadataError, match="1 gone"):
        _compare({(PRIMARY, "before"): [other]}, values_only)
    with pytest.raises(RetiredSourceMetadataError, match="1 gone"):
        _compare(
            {(PRIMARY, "before"): [{**VALUE_MISSING, "check": "some:check"}]},
            values_only,
        )
    # The message starts with the finding's name; a message that only quotes
    # it is another finding.
    quoted = _untyped("Review note: " + VALUE_MISSING["message"])
    with pytest.raises(RetiredSourceMetadataError, match="1 gone"):
        _compare({(PRIMARY, "before"): [quoted]}, values_only)


def test_a_failed_run_is_a_refusal_and_never_an_empty_list():
    def findings(path, side):
        if side == "after":
            raise RuntimeError("static CI stage did not run its checks")
        return []

    with pytest.raises(
        RetiredSourceMetadataError, match="cannot compare validator findings"
    ):
        require_no_new_finding(_with_importer(), findings=findings)


def test_a_typed_finding_is_identified_by_check_subject_and_expected():
    base = finding_identity(KEPT)
    assert base[0] == "proof:source/unresolved" and len(base[1]) == 16
    assert finding_identity({**KEPT, "message": "Other words."}) == base
    assert finding_identity({**KEPT, "subject": {"rule": "another"}}) != base
    assert finding_identity({**KEPT, "expected": "another"}) != base
    assert finding_identity({**KEPT, "check": "proof:other"}) != base
    assert finding_identity({**KEPT, "mode": "report"}) == (
        "report:proof:source/unresolved",
        base[1],
    )
    untyped = finding_identity(LIMITATION)
    assert untyped[0] == "untyped"
    assert finding_identity(_untyped("Another message.")) != untyped
    # A citation in the subject is part of the identity when it names a unit.
    cited = {**KEPT, "subject": {"rule": "cited_rule", "citation": FIRST}}
    assert finding_identity(cited) != base
    assert finding_identity(
        {**cited, "subject": {"rule": "cited_rule", "citation": SECOND}}
    ) != finding_identity(cited)
    # Only a citation that is the module's own unit, or no unit, is left out.
    assert finding_identity(cited, module_unit=FIRST) == base
    assert finding_identity(cited, module_unit=SECOND) != base
    for label in ("<no unit>", "the module unit"):
        assert (
            finding_identity(
                {**KEPT, "subject": {"rule": "cited_rule", "citation": label}}
            )
            == base
        )
    # The order of the subject's keys is no part of the identity.
    assert finding_identity(
        {**cited, "subject": {"citation": FIRST, "rule": "cited_rule"}}
    ) == finding_identity(cited)


def test_the_module_unit_is_blinded_in_every_value_of_the_subject():
    """A subject value that names the unit is one value on both sides."""

    def located(unit):
        return {
            **KEPT,
            "subject": {"rule": "cited_rule", "path": f"text of {unit}, line 2"},
        }

    assert finding_identity(located("<no unit>")) == finding_identity(
        located(FIRST), module_unit=FIRST
    )
    assert finding_identity(located("<no unit>")) != finding_identity(
        located(SECOND), module_unit=FIRST
    )
    assert finding_changes(
        [located("the module unit")], [located(FIRST)], module_unit=FIRST
    ) == ([], [])
    # A value that is not text is kept as it is.
    numbered = {**KEPT, "subject": {"rule": "cited_rule", "line": 2}}
    assert finding_identity(numbered) != finding_identity(
        {**KEPT, "subject": {"rule": "cited_rule", "line": 3}}
    )


def test_the_name_of_the_module_unit_is_no_part_of_a_finding():
    """One finding names no unit on the base and the primary after."""

    def excerpt(unit, citation=None):
        return _typed(
            "proof:source-evidence/excerpt-required",
            rule="cited_rule",
            expected=f"verbatim excerpt of {unit}",
            message=f"Rule `cited_rule` quotes no text of `{unit}`.",
            **({"citation": citation} if citation else {}),
        )

    before, after = excerpt("the module unit"), excerpt(FIRST, FIRST)
    assert finding_changes([before], [after], module_unit=FIRST) == ([], [])
    # Without the primary, and with another unit, the two are not one finding.
    gained, removed = finding_changes([before], [after])
    assert len(gained) == len(removed) == 1
    other = excerpt(SECOND, SECOND)
    gained, removed = finding_changes([before], [other], module_unit=FIRST)
    assert [item["check"] for item in gained] == [
        "proof:source-evidence/excerpt-required"
    ]
    assert len(removed) == 1
    # An untyped message that names the missing unit is matched the same way.
    assert finding_changes(
        [_untyped("No text of `<no unit>` is quoted.")],
        [_untyped(f"No text of `{FIRST}` is quoted.")],
        module_unit=FIRST,
    ) == ([], [])
    # The command gives the check the primary of the receipt.
    _compare({(PRIMARY, "before"): [before], (PRIMARY, "after"): [after]})
    with pytest.raises(RetiredSourceMetadataError, match="1 gained, 1 gone"):
        _compare({(IMPORTER, "before"): [before], (IMPORTER, "after"): [after]})
